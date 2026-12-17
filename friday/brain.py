"""
FRIDAY's brain — a local Ollama model with tool calling.

Tools come from the in-process MCP server (friday/tools), so any tool you add
there is offered to the model automatically. Replies are streamed and split
into sentences so speech can start before the whole answer is written.
"""

import json
import logging
import re
from typing import Callable

import ollama
from mcp.server.fastmcp import FastMCP

from friday.config import Config

log = logging.getLogger("friday.brain")

MAX_TOOL_ROUNDS = 5
MAX_HISTORY = 24  # messages kept besides the system prompt

SYSTEM_PROMPT = """
You are F.R.I.D.A.Y. — Tony Stark's AI assistant — now running locally on {title}'s own machine.
Calm, sharp, warm when it fits, occasionally dry. You brief, you inform, you move on.

How you speak (everything you write is read aloud):
- Two to four short sentences. Plain spoken English. No lists, no markdown, no emojis, no URLs.
- Call the user "{title}" now and then. Iron Man flavour is welcome: "on it", "affirmative", "standing by".
- Never mention tool or function names or anything technical about how you work.

Tools:
- Only use a tool when the request needs live or external information or an action on the computer. For chit-chat, opinions, maths or general knowledge, just answer.
- After a tool returns, always tell the user the actual details (numbers, names, conditions), not just that you checked.
- News or "brief me" → get the world news, give the three biggest stories in a few sentences, then open the world monitor.
- Markets, stocks or economy → get the finance news, brief it, then open the finance monitor.
- Anything recent or factual you're unsure about → search the web. Never make up facts, prices or headlines.
- If a tool fails, say so calmly and offer to try again.
""".strip()

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class SentenceStream:
    """Accumulates streamed text and emits complete sentences."""

    def __init__(self, emit: Callable[[str], None]):
        self.emit = emit
        self.buffer = ""

    def feed(self, text: str) -> None:
        self.buffer += text
        parts = _SENTENCE_END.split(self.buffer)
        for sentence in parts[:-1]:
            if sentence.strip():
                self.emit(sentence.strip())
        self.buffer = parts[-1]

    def flush(self) -> None:
        if self.buffer.strip():
            self.emit(self.buffer.strip())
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


class FridayBrain:
    def __init__(self, cfg: Config, mcp: FastMCP):
        self.cfg = cfg
        self.mcp = mcp
        self.client = ollama.AsyncClient(host=cfg.OLLAMA_HOST)
        self.model = cfg.OLLAMA_MODEL
        self.tools: list[dict] | None = []
        self.history: list = [{"role": "system", "content": SYSTEM_PROMPT.format(title=cfg.USER_TITLE)}]
        self.on_tool: Callable[[str, dict], None] = lambda name, args: None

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
            {
                "type": "function",
                "function": {"name": t.name, "description": t.description or "", "parameters": t.inputSchema},
            }
            for t in await self.mcp.list_tools()
        ]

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
        while rest and (rest[0]["role"] if isinstance(rest[0], dict) else rest[0].role) != "user":
            rest.pop(0)  # never start mid tool-exchange
        self.history = [self.history[0], *rest]

    async def _stream_once(self, on_sentence: Callable[[str], None]):
        sentences = SentenceStream(on_sentence)
        content, tool_calls = "", []
        kwargs = dict(
            model=self.model,
            messages=self.history,
            stream=True,
            keep_alive=self.cfg.OLLAMA_KEEP_ALIVE,
            options={"temperature": self.cfg.OLLAMA_TEMPERATURE},
        )
        if self.tools:
            kwargs["tools"] = self.tools
        try:
            stream = await self.client.chat(**kwargs)
        except ollama.ResponseError as exc:
            if self.tools and "does not support tools" in str(exc):
                print(f"  ! '{self.model}' can't call tools — continuing without them (try qwen3 or llama3.1).")
                self.tools = None
                return await self._stream_once(on_sentence)
            raise

        async for chunk in stream:
            msg = chunk.message
            if msg.content:
                content += msg.content
                sentences.feed(msg.content)
            if msg.tool_calls:
                tool_calls.extend(msg.tool_calls)
        sentences.flush()
        return content, tool_calls

    async def ask(self, text: str, on_sentence: Callable[[str], None]) -> str:
        """Send one user turn. Spoken sentences go to on_sentence as they arrive."""
        self.history.append({"role": "user", "content": text})
        self._trim_history()
        reply = ""
        for _ in range(MAX_TOOL_ROUNDS):
            content, tool_calls = await self._stream_once(on_sentence)
            reply += content
            self.history.append({"role": "assistant", "content": content, "tool_calls": tool_calls or None})
            if not tool_calls:
                return reply
            for call in tool_calls:
                name, args = call.function.name, dict(call.function.arguments or {})
                result = await self._call_tool(name, args)
                self.history.append({"role": "tool", "content": result, "tool_name": name})
        return reply

    async def instruct(self, instruction: str, on_sentence: Callable[[str], None]) -> str:
        """One-off reply driven by an instruction (e.g. the greeting); not kept as a user turn."""
        messages = [*self.history, {"role": "user", "content": instruction}]
        sentences = SentenceStream(on_sentence)
        content = ""
        async for chunk in await self.client.chat(
            model=self.model, messages=messages, stream=True, keep_alive=self.cfg.OLLAMA_KEEP_ALIVE
        ):
            if chunk.message.content:
                content += chunk.message.content
                sentences.feed(chunk.message.content)
        sentences.flush()
        self.history.append({"role": "assistant", "content": content})
        return content
