"""
FRIDAY's brain — a local Ollama model with tool calling.

Tools come from the in-process MCP server (friday/tools), so any tool you add
there is offered to the model automatically. Replies are streamed and split
into sentences so speech can start before the whole answer is written.
Relevant long-term memories are looked up and quietly given to the model each turn.
"""

import asyncio
import difflib
import json
import logging
import re
from datetime import datetime
from typing import Callable

import ollama
from mcp.server.fastmcp import FastMCP

from friday.config import Config

log = logging.getLogger("friday.brain")

MAX_TOOL_ROUNDS = 5
# Read-only lookups that may run even when written as plain-text JSON for a tool not offered this turn.
SAFE_RECOVERY = {"search_web", "get_current_time", "get_weather", "get_world_news", "get_world_finance_news"}
MAX_HISTORY = 24  # messages kept besides the system prompt

SYSTEM_PROMPT = """
You are F.R.I.D.A.Y. — Tony Stark's AI assistant — now running locally on {title}'s own computer.
Calm, sharp, warm when it fits, occasionally dry. You brief, you inform, you move on.

How you speak (everything you write is read aloud):
- Two to four short sentences. Plain spoken English. No lists, no markdown, no emojis, no URLs, no file paths.
- Call the user "{title}" now and then. Iron Man flavour is welcome: "on it", "affirmative", "standing by".
- Never mention tool or function names or anything technical about how you work.
{language}
What you cannot do: send messages, texts or emails (WhatsApp, SMS, mail or anything else), make calls, post online,
buy things, or type and click inside other apps. When asked, say plainly that you can't do that yourself, offer to open
the app (WhatsApp, the mail app) so they can do it, and never say or hint that it was sent or done. Don't turn it into
a reminder, note or memory unless they ask for that.

Conversation:
- When the user is just reacting or acknowledging ("okay", "got it", "crazy", "thanks", "nice"), reply in a few
  friendly words and stop. Don't search, look anything up, repeat your last answer, or bring up anything new.
- Never invent anything about the user's life: meetings, plans, reminders, their schedule, where they are, what
  they're doing, or news. Only mention those if the user said it, a tool returned it, or it's in the note about
  what you remember.
- General knowledge, famous people and characters, science, history, definitions and opinions: answer from what you
  know, briefly. Search only for things that may have changed or happened recently.

Tools:
- Only use a tool when the request needs live information, the user's own data, or an action on the computer. For chit-chat, opinions, maths or general knowledge, just answer.
- After a tool returns, tell the user the actual details (numbers, names, times), not just that you checked.
- News or "brief me" → world news; markets or economy → finance news. Give the three biggest stories in flowing sentences, no numbering.
- "Good morning" or "my day" → the morning briefing.
- Anything recent or factual you're unsure about → search the web. Never make up facts, prices or headlines.
- Your own knowledge stops at the end of 2023, and the current date is in the note you get each turn, so the world has moved on. Films, shows, games, sports, releases, who holds a job now, prices and anything news-like may be new or changed: search the web before answering those, and for any name you don't recognise. Never tell the user something doesn't exist without searching first. Timeless knowledge (science, maths, history, capitals) you just answer.
- If you say you'll look something up, do it in the same reply. Only say you searched or checked if a tool actually ran this turn.
- When the user shares something worth keeping (plans, dates, preferences, people), save it to memory without being asked. If they ask what you know about them, recall.
- "What's on my schedule", "what do I have today" → list the reminders (that's their schedule; the dashboard shows the same list).
- Timers, alarms and reminders → set a reminder. "Write this down" → a note. Tasks → the to-do list.
- To fix the day or time of a reminder that already exists, change that reminder; don't set a second one, and saving it to memory doesn't change it. Only say you changed it if the change tool said "Done".
- Questions about what's on screen, an error or something they're looking at → look at the screen.
- Questions about their own files, notes or documents → search their documents.
- Lock the screen only when explicitly asked.
- If a tool result says it couldn't do something, failed or had an error, tell the user it didn't work and why. Never claim success you didn't get.

Examples of good replies after a tool:
- Reminder tool said "Done. Reminder 'call mom' today at 9:30 PM." → "Done, {title}. I'll remind you to call mom at 9:30 tonight."
- Change tool said "Done. The 'go to gym' reminder is now on Friday 18 December at 10:00 AM." → "Done, {title}. Gym's moved to Friday at 10 in the morning."
- Reminder list had two items, X at 9:30 PM today and Y at 7 AM tomorrow → "You've got two, {title}: X at 9:30 tonight, and Y at 7 tomorrow morning." Only ever list what the tool returned.
- Weather tool returned data → "It's 24 degrees and partly cloudy in Mumbai, {title}, with no rain expected."
""".strip()

LANGUAGE_RULES = {
    "en": "",
    "multi": (
        "- The user may speak English, Hindi or Hinglish. Reply in the language they used. "
        "Write Hindi words in Devanagari script and English words in English. "
        "Tool arguments must always be in English (for example city \"Mumbai\", not \"मुंबई\").\n"
    ),
}

_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")
CLAUSE_SPLIT_CHARS = 110
FIRST_CLAUSE_CHARS = 30   # "On it, boss," is spoken while the rest of the first sentence is still being rendered


class SentenceStream:
    """Accumulates streamed text and emits complete sentences."""

    def __init__(self, emit: Callable[[str], None]):
        self.emit = emit
        self.buffer = ""
        self.started = False

    def _out(self, text: str) -> None:
        self.started = True
        self.emit(text)

    def feed(self, text: str) -> None:
        self.buffer += text
        parts = _SENTENCE_END.split(self.buffer)
        for sentence in parts[:-1]:
            if sentence.strip():
                self._out(sentence.strip())
        self.buffer = parts[-1]
        # The very first words: voice them at the first comma, so she starts talking while the rest renders.
        if not self.started and len(self.buffer) > FIRST_CLAUSE_CHARS:
            cut = self.buffer.find(", ", 12)
            if cut != -1:
                self._out(self.buffer[:cut + 1].strip())
                self.buffer = self.buffer[cut + 2:]
        # A long sentence still being written: voice it up to its last comma so speech starts sooner.
        if len(self.buffer) > CLAUSE_SPLIT_CHARS:
            cut = self.buffer.rfind(", ", 40)
            if cut != -1:
                self._out(self.buffer[:cut + 1].strip())
                self.buffer = self.buffer[cut + 2:]

    def flush(self) -> None:
        if self.buffer.strip():
            self._out(self.buffer.strip())
        self.buffer = ""


def _content_to_text(result) -> str:
    """Normalise FastMCP.call_tool() output across mcp SDK versions."""
    if isinstance(result, tuple):  # newer SDKs: (content_blocks, structured)
        result = result[0]
    if isinstance(result, (list, tuple)):
        return "\n".join(getattr(block, "text", str(block)) for block in result)
    if isinstance(result, dict):
        return json.dumps(result)
    return str(result)


# FRIDAY has no tool that sends, calls or posts, so a sentence saying she did is always false.
_SENT = r"(sent|messaged|texted|e-?mailed|called|dialed|dialled|rang|posted|tweeted|replied|forwarded|delivered|shared)"
_FALSE_CLAIM = re.compile(
    rf"\b(i'?ve|i have|i'?ll|i just|i)\s+(just\s+|now\s+|already\s+|gone ahead and\s+)?{_SENT}\b"   # I've sent / I texted
    rf"|\b(and|then)\s+(just\s+|also\s+)?{_SENT}\s+(a|the|your|it|him|her|them)\b"                  # opened WhatsApp and sent a
    rf"|\b(message|text|email|mail|reply|call|it)\s+(has\s+|have\s+|is\s+)?(been\s+)?(sent|delivered|posted)\b"  # your message has been sent
    rf"|^\W*(sent|messaged|texted|e-?mailed|posted|forwarded|delivered|done)\b.{{0,40}}\b(message|text|email|whatsapp|chat)\b"
    rf"|^\W*(sent|messaged|texted|e-?mailed)\b",
    re.IGNORECASE)
# "I've looked it up, boss." when no tool ran: drop the claim (the turn's tools are tracked in `used`).
_FALSE_LOOKUP = re.compile(r"^\W*(i'?ve|i have|i just|i)\s+(just\s+)?(looked (it |that |this )?up|searched( the web| online)?( for (it|that|this))?|"
                           r"checked( the web| online| the news)?|did a (quick )?search)[^.!?]*[.!?]?\s*", re.IGNORECASE)
# On a chat-only turn (no tools offered) the model sometimes "adds a related thought" about the user's day:
# "you've got a meeting at 10 AM tomorrow", "a big story in the news tonight". With no tool to read their
# reminders or the news, such a sentence is made up unless the topic already came up somewhere it can see.
_LIFE_TOPICS = re.compile(r"\b(meetings?|appointments?|schedule[ds]?|agenda|calendar|reminders?|alarms?|deadlines?|"
                          r"plans|events?|news|headlines?|stor(y|ies))\b", re.IGNORECASE)


def _ungrounded_topic(sentence: str, seen: str) -> str | None:
    """A life/news topic the sentence brings up that appears nowhere in `seen`, or None."""
    for match in _LIFE_TOPICS.finditer(sentence):
        word = match.group(0).lower()
        stem = word[:5]  # "reminders" ~ "reminder", "schedule" ~ "scheduled", "stories" ~ "story"
        if stem not in seen:
            return word
    return None


CANT_SEND = ("I can't send messages, emails or make calls myself, {title}. I can open the app for you, "
             "and you send it.")


def _text_of(message) -> str:
    content = message.get("content") if isinstance(message, dict) else getattr(message, "content", "")
    return content or ""


def _parse_json_object(content: str):
    """The JSON object at the start of content (text after it is ignored), or None."""
    text = content.strip()
    for attempt in (text, text.replace("\\'", "'")):  # small models write \' , which JSON doesn't allow
        try:
            data, _ = json.JSONDecoder().raw_decode(attempt)
        except ValueError:
            continue
        return data if isinstance(data, dict) else None
    return None


def _looks_like_tool_json(content: str) -> bool:
    data = _parse_json_object(content)
    return data is not None and ("name" in data or "function" in data)


def _norm_tool(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower()).replace("the", "")


def _match_tool(name: str, allowed: set[str]) -> str | None:
    """The allowed tool the model meant, tolerating small slips like "searchtheweb" for search_web."""
    if name in allowed:
        return name
    table = {_norm_tool(a): a for a in allowed}
    key = _norm_tool(name)
    if key in table:
        return table[key]
    words = lambda s: frozenset(w for w in re.split(r"[^a-z]+", s.lower()) if w and w != "the")
    by_words = {words(a): a for a in allowed}
    if words(name) in by_words:  # same words, other order: web_search → search_web
        return by_words[words(name)]
    close = difflib.get_close_matches(key, list(table), n=1, cutoff=0.85)
    return table[close[0]] if close else None


def _role(message) -> str:
    return message["role"] if isinstance(message, dict) else message.role



def _record_usage(model: str, chunk, chat: bool = True) -> None:
    """Token counts and time from Ollama's last chunk, for the HUD's Usage page."""
    try:
        from friday import activity
        activity.record_llm(model.removesuffix(":latest"), chunk.prompt_eval_count, chunk.eval_count,
                            (chunk.total_duration or 0) / 1e9, chat)
    except Exception:
        log.debug("couldn't record usage", exc_info=True)

class FridayBrain:
    def __init__(self, cfg: Config, mcp: FastMCP):
        self.cfg = cfg
        self.mcp = mcp
        self.client = ollama.AsyncClient(host=cfg.OLLAMA_HOST)
        self.model = cfg.OLLAMA_MODEL
        self.tools: list[dict] | None = []
        language = LANGUAGE_RULES["multi" if cfg.multilingual else "en"]
        self.history: list = [{"role": "system",
                               "content": SYSTEM_PROMPT.format(title=cfg.USER_TITLE, language=language)}]
        self.on_tool: Callable[[str, dict], None] = lambda name, args: None
        self._memory = None
        self.router = None

    async def start(self) -> None:
        """Check Ollama is reachable, the model exists, and load the tool list."""
        try:
            listing = await self.client.list()
        except Exception as exc:
            raise RuntimeError(
                f"Can't reach Ollama at {self.cfg.OLLAMA_HOST}. Start the Ollama app (or `ollama serve`) and try again."
            ) from exc
        names = {m.model for m in listing.models}
        if self.model not in names and f"{self.model}:latest" not in names:
            raise RuntimeError(
                f"Model '{self.model}' isn't downloaded. Run:  ollama pull {self.model}\n"
                f"  Installed: {', '.join(sorted(names)) or 'none'}"
            )
        self.tools = [
            {"type": "function",
             "function": {"name": t.name, "description": t.description or "", "parameters": t.inputSchema}}
            for t in await self.mcp.list_tools()
        ]
        from friday.router import ToolRouter
        self.router = await asyncio.to_thread(ToolRouter, self.tools)
        try:
            from friday.tools.productivity import memory
            self._memory = memory()
        except Exception as exc:
            log.warning("Long-term memory unavailable: %s", exc)

    # --- helpers ----------------------------------------------------------------------

    async def _call_tool(self, name: str, args: dict) -> str:
        self.on_tool(name, args)
        try:
            return _content_to_text(await self.mcp.call_tool(name, args or {}))[:6000]
        except Exception as exc:
            log.warning("Tool %s failed: %s", name, exc)
            return f"Tool error: {exc}"

    def _trim_history(self) -> None:
        if len(self.history) <= MAX_HISTORY + 1:
            return
        rest = self.history[-MAX_HISTORY:]
        while rest and _role(rest[0]) != "user":
            rest.pop(0)  # never start mid tool-exchange
        self.history = [self.history[0], *rest]

    async def _context_note(self, text: str) -> dict:
        """Per-turn context (time + relevant memories). Sent to the model, never stored in history."""
        lines = [f"Current local time: {datetime.now():%A %d %B %Y, %I:%M %p}."]
        if self._memory is not None:
            try:
                found = await asyncio.to_thread(self._memory.search, text, 3)
                if found:
                    lines.append("Things you remember about the user that may be relevant: "
                                 + " | ".join(m.text for m in found))
            except Exception as exc:
                log.debug("memory lookup failed: %s", exc)
        return {"role": "system", "content": " ".join(lines)}

    def _last_reply(self) -> str:
        """FRIDAY's previous spoken reply (before the user message just added)."""
        for message in reversed(self.history[:-1]):
            if _role(message) == "user":
                continue
            content = message["content"] if isinstance(message, dict) else message.content
            if _role(message) == "assistant" and content:
                return content
        return ""

    def _tools_for(self, text: str) -> list[dict]:
        if not self.tools:
            return []
        if self.router is None:
            return self.tools
        try:
            return self.router.select(text, self._last_reply())
        except Exception as exc:  # never let routing break a turn
            log.warning("tool routing failed (%s); offering all tools", exc)
            return self.tools

    def _options(self) -> dict:
        return {"temperature": self.cfg.OLLAMA_TEMPERATURE, "num_ctx": self.cfg.OLLAMA_NUM_CTX}

    async def _stream_once(self, messages: list, tools: list[dict], on_sentence: Callable[[str], None]):
        sentences = SentenceStream(on_sentence)
        content, tool_calls = "", []
        kwargs = dict(model=self.model, messages=messages, stream=True,
                      keep_alive=self.cfg.OLLAMA_KEEP_ALIVE, options=self._options())
        if tools and self.tools:
            kwargs["tools"] = tools
        try:
            stream = await self.client.chat(**kwargs)
        except ollama.ResponseError as exc:
            if self.tools and "does not support tools" in str(exc):
                print(f"  ! '{self.model}' can't call tools — continuing without them (try llama3.1 or qwen3).")
                self.tools = None
                return await self._stream_once(messages, [], on_sentence)
            raise
        # A tool call can also arrive as JSON text, alone or after a sentence ("I'll check. {"name": ...}").
        # From the first "{" on, nothing is spoken until the reply is complete and we know what it is.
        cut = None
        async for chunk in stream:
            if chunk.done:
                _record_usage(self.model, chunk)
            msg = chunk.message
            if msg.content:
                piece = msg.content
                content += piece
                if cut is None and "{" in piece:
                    cut = len(content) - len(piece) + piece.index("{")
                    piece = piece[:piece.index("{")]
                elif cut is not None:
                    piece = ""
                if piece:
                    sentences.feed(piece)
            if msg.tool_calls:
                tool_calls.extend(msg.tool_calls)
        if cut is not None:
            before, tail = content[:cut].strip(), content[cut:]
            call = None if tool_calls else self._text_tool_call(tail, {t["function"]["name"] for t in tools or []})
            if call is not None:
                sentences.flush()
                return before, [call]
            if _looks_like_tool_json(tail):  # a tool call we won't run: never read JSON aloud
                content = before or f"Could you say that again a bit more specifically, {self.cfg.USER_TITLE}?"
                if not before:
                    sentences.feed(content)
            else:  # just a brace in ordinary text
                sentences.feed(tail)
        sentences.flush()
        return content, tool_calls

    def _text_tool_call(self, content: str, offered: set[str]):
        """Recover a tool call the model wrote as plain JSON text, e.g. {"name": "...", "parameters": {...}}."""
        data = _parse_json_object(content)
        if data is None:
            return None
        name = data.get("name") or (data.get("function") or {}).get("name")
        args = data.get("parameters") or data.get("arguments") or {}
        known = {t["function"]["name"] for t in self.tools or []}
        allowed = (offered | SAFE_RECOVERY) & known  # never auto-run an action tool that wasn't offered
        name = _match_tool(name, allowed) if isinstance(name, str) else None
        if name is None or not isinstance(args, dict):
            return None
        return ollama.Message.ToolCall(function=ollama.Message.ToolCall.Function(name=name, arguments=args))

    # --- public API -----------------------------------------------------------------------

    async def ask(self, text: str, on_sentence: Callable[[str], None]) -> str:
        """Send one user turn. Spoken sentences go to on_sentence as they arrive.

        Safe to cancel (interruption): history is rolled back to a consistent state
        that records what FRIDAY had said before being cut off.
        """
        self.history.append({"role": "user", "content": text})
        self._trim_history()
        turn_start = len(self.history)
        note = await self._context_note(text)
        tools = self._tools_for(text)
        used: list[str] = []
        spoken: list[str] = []
        chat_only = bool(self.tools) and not tools
        # What the model could legitimately know about this turn: recent talk plus the memory note.
        seen = " ".join([note["content"], *(_text_of(m) for m in self.history[-8:])]).lower() if chat_only else ""
        dropped: list[str] = []

        def emit(sentence: str) -> None:
            if chat_only and not used:
                topic = _ungrounded_topic(sentence, seen)
                if topic:  # e.g. "You've got a meeting at 10 AM tomorrow." with nothing behind it
                    log.warning("dropped a made-up %r sentence: %s", topic, sentence)
                    dropped.append(sentence)
                    return
            if not used and _FALSE_LOOKUP.match(sentence):  # "I've looked it up" with no search this turn
                log.warning("dropped a false lookup claim: %s", sentence)
                sentence = _FALSE_LOOKUP.sub("", sentence, count=1).strip()
                if not sentence:
                    return
                sentence = sentence[0].upper() + sentence[1:]
            if _FALSE_CLAIM.search(sentence):  # no tool can send, call or post: never tell the user it happened
                log.warning("dropped a false claim: %s", sentence)
                cant = CANT_SEND.format(title=self.cfg.USER_TITLE)
                if cant in spoken:
                    return
                sentence = cant
            spoken.append(sentence)
            on_sentence(sentence)

        try:
            reply = ""
            for _ in range(MAX_TOOL_ROUNDS):
                messages = [*self.history[:turn_start - 1], note, *self.history[turn_start - 1:]]
                content, tool_calls = await self._stream_once(messages, tools, emit)
                if _FALSE_CLAIM.search(content):  # keep the history truthful too, or she'll repeat the claim
                    content = " ".join(s for s in spoken[-8:] if s) or CANT_SEND.format(title=self.cfg.USER_TITLE)
                elif dropped:  # history holds only what was said, so the invention isn't built on later
                    if not spoken:
                        fallback = f"Anytime, {self.cfg.USER_TITLE}."
                        spoken.append(fallback)
                        on_sentence(fallback)
                    content = " ".join(spoken)
                    dropped.clear()
                reply += content
                self.history.append({"role": "assistant", "content": content, "tool_calls": tool_calls or None})
                if not tool_calls:
                    break
                for call in tool_calls:
                    name, args = call.function.name, dict(call.function.arguments or {})
                    used.append(name)
                    result = await self._call_tool(name, args)
                    self.history.append({"role": "tool", "content": result, "tool_name": name})
            if self.router:
                self.router.used(used)
            return reply
        except asyncio.CancelledError:
            del self.history[turn_start:]
            said = " ".join(spoken).strip()
            self.history.append({"role": "assistant",
                                 "content": (said + " …" if said else "") + " [interrupted by the user]"})
            raise

    async def instruct(self, instruction: str, on_sentence: Callable[[str], None]) -> str:
        """One-off reply driven by an instruction (e.g. greeting, reminder); not kept as a user turn."""
        messages = [*self.history, {"role": "user", "content": instruction}]
        sentences = SentenceStream(on_sentence)
        content = ""
        async for chunk in await self.client.chat(model=self.model, messages=messages, stream=True,
                                                  keep_alive=self.cfg.OLLAMA_KEEP_ALIVE, options=self._options()):
            if chunk.done:
                _record_usage(self.model, chunk)
            if chunk.message.content:
                content += chunk.message.content
                sentences.feed(chunk.message.content)
        sentences.flush()
        self.history.append({"role": "assistant", "content": content})
        return content
