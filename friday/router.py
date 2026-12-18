"""
Tool routing — offer the model only the tools a message actually needs.

Sending all ~28 tool definitions every turn costs ~2,500 prompt tokens, which on
a laptop GPU means 15-30 s before FRIDAY starts talking, and tempts small models
into needless tool calls. Instead, each tool group has example requests; the
user's message is embedded (nomic-embed-text, ~20 ms) and matched against them.
Plain conversation gets no tools at all.
"""

import logging
import re

import numpy as np

from friday.storage import EmbeddingUnavailable, embed

log = logging.getLogger("friday.router")

# group -> (tool names, example requests)
GROUPS: dict[str, tuple[list[str], list[str]]] = {
    "news": (["get_world_news", "get_world_finance_news", "open_world_monitor"], [
        "what's happening in the world", "brief me on the news", "any news today", "catch me up on world events",
        "what did I miss", "how are the markets doing", "stock market update", "finance news", "economy news",
        "open the world monitor", "show me the finance monitor"]),
    "web": (["search_web", "fetch_url", "open_website"], [
        "search the web for the latest iphone", "look up who won the match yesterday", "google this for me",
        "find information about quantum computing news", "what is the price of bitcoin today",
        "who is the current prime minister of japan", "open youtube", "open github.com", "go to wikipedia",
        "read this article url", "search for the latest SpaceX launch",
        "is there a post-credits scene in the new marvel movie", "when does the next season come out",
        "what's the release date of the new game", "how did the film do at the box office", "who won the election",
        "is the new avengers movie out yet", "what's the latest on that company"]),
    "weather": (["get_weather"], [
        "what's the weather like", "will it rain today", "temperature in Delhi", "how hot is it outside",
        "weather forecast for tomorrow in Mumbai", "do I need an umbrella"]),
    "system": (["get_current_time", "get_system_status"], [
        "what time is it", "what's the date today", "what day is it", "run a diagnostic", "system status",
        "how much battery do I have", "how is my computer doing", "check cpu and memory usage", "how much ram is used"]),
    "pc": (["open_app", "volume_control", "media_control", "lock_screen", "take_screenshot"], [
        "open spotify", "launch vs code", "open calculator", "start chrome", "open file explorer", "open settings",
        "turn the volume up", "set volume to 50", "mute the sound", "unmute", "what's the volume",
        "play music", "pause the music", "next song", "previous track", "skip this song",
        "lock my computer", "lock the screen", "take a screenshot", "capture my screen"]),
    "reminders": (["set_reminder", "list_reminders", "change_reminder", "cancel_reminder"], [
        "remind me to call mom in 10 minutes", "set a timer for 5 minutes", "set an alarm for 7 am",
        "wake me up at 6", "what reminders do I have", "cancel the alarm", "cancel my timer",
        "remind me tomorrow at 9 to submit the form", "how long is left on my timer",
        "move my gym reminder to Friday", "edit my schedule, it's on Friday not Saturday",
        "change the alarm to 7:30", "reschedule that reminder to 6 pm",
        "what's on my schedule", "what do I have today", "anything planned for tomorrow"]),
    "notes": (["add_note", "read_notes"], [
        "take a note", "write this down", "note that the meeting moved to Monday", "read my notes",
        "what did I note earlier", "jot this down", "save this idea"]),
    "todo": (["add_todo", "list_todos", "complete_todo"], [
        "add buy milk to my to-do list", "what's on my to-do list", "mark groceries as done",
        "I finished the assignment, check it off", "add a task", "what tasks do I have", "my todo list"]),
    "remember": (["remember"], [
        "my sister's name is Priya", "my birthday is on 12 June", "I'm allergic to peanuts", "I prefer tea over coffee",
        "my exam is next Friday", "I work as a software engineer", "my best friend is called Rahul",
        "I live in Pune", "remember that I parked on level 3", "I have a dentist appointment on Monday",
        "my favourite colour is blue", "I'm learning to play guitar"]),
    "memory": (["recall", "forget"], [
        "what do you know about me", "do you remember my sister's name", "when is my exam",
        "what's my favourite food", "forget what I told you about my job", "what did I tell you about my birthday",
        "who is my best friend"]),
    "vision": (["look_at_screen"], [
        "what's on my screen", "look at my screen", "read this error", "what am I looking at",
        "can you see this chart", "explain what's on my screen", "what does this error message mean"]),
    "documents": (["search_my_documents"], [
        "search my documents", "what does my syllabus say", "find it in my files", "check my notes pdf",
        "what's the wifi password in my documents", "according to my files", "look in my documents for the contract"]),
    "briefing": (["morning_briefing"], [
        "good morning", "brief me on my day", "daily briefing", "what's my day look like", "morning report"]),
}
ALWAYS: list[str] = []        # tools offered on every turn (none: small models misuse them)

# A question that matched no group may still be about something that changed after the model was trained
# (a new film, a match, a launch): offer web search when it has a sign of being about now. Timeless questions
# ("who is Tony Stark", "why is the sky blue") get no tools, or llama3.1 searches them anyway and takes 8 s longer.
QUESTION = re.compile(r"^(who|what|when|where|which|why|how|is|are|was|were|does|do|did|has|have|can|will|could|should)\b|\?\s*$"
                      r"|^(tell me|give me|any|i want to know|i wonder|explain|find out)\b")
RECENT = re.compile(r"\b(new|newest|latest|recent(ly)?|current(ly)?|now|today|tonight|yesterday|this (week|month|year|season)|"
                    r"last (week|month|night|year)|upcoming|yet|still|anymore|so far|any news|update|controversy|scandal|rumou?rs?|"
                    r"announced?|leaked?|trending|viral|won|winner|score|result|ranking|stock|share price|"
                    r"20(2[4-9]|3\d))\b")
# Reactions and acknowledgements ("okay I got it", "crazy", "thanks") are conversation, not requests: no tools.
_ACK_WORDS = set("""ok okay okey k alright alrighty right got it i see understood understand thanks thank you ty thx cool nice great
awesome wow whoa crazy insane wild damn dang lol lmao haha hahaha hehe hmm hm mm interesting good fine perfect sure yeah yes yep
yup no nope nah oh ohh really true fair enough makes sense gotcha noted sweet amazing that's thats it's its is was so very
pretty super too boss friday buddy man bro dude just well then hey and that this one nice wonderful brilliant exactly
correct indeed lovely sounds good love bye see you later night morning""".split())
AFFIRM = re.compile(r"^(yes|yeah|yep|yup|sure|ok(ay)?|alright|go ahead|do it|please)\b")
def is_reaction(lowered: str) -> bool:
    """A short message made only of acknowledgement words: 'okay I got it', 'crazy', 'thanks boss'."""
    words = re.findall(r"[a-z']+", lowered)
    return 0 < len(words) <= 8 and all(w in _ACK_WORDS for w in words)


# Words that point back at what was just discussed, so the tools used last turn are still the right ones.
REFERS_BACK = re.compile(r"\b(it|that|this|those|them|again|another|more|one|instead|also|too|cancel|change|move|stop|"
                         r"delete|remove|undo|same|last|previous|next)\b")
SMALL_TALK = re.compile(r"\b(how are you|how's it going|who are you|what can you do|what's up|are you there|how do you feel|"
                        r"what do you think|tell me a joke|can you hear me)\b")
# Replies to what FRIDAY just said ("yeah, check it", "go ahead", "I mean the thing you searched") are routed with
# her last reply as context; their own few words are too vague to embed (they matched the to-do examples).
FOLLOW_UP = re.compile(r"^(yes|yeah|yep|yup|sure|ok(ay)?|alright|go ahead|go on|do it|do that|please|try( it| again)?|"
                       r"check( it| that)?|i mean|you can|then do|carry on)\b")
MATCH = 0.65                   # include a group when an example is this similar (calibrated on test phrases)
STICKY_TURNS = 2               # keep recently used groups for follow-ups like "cancel it"

# Hindi (Devanagari) and Hinglish (romanized) triggers; the embedding model is English-only.
HINDI_KEYWORDS = {
    "weather": r"मौसम|बारिश|तापमान|ठंड|गर्मी|\b(mausam|baarish|barish|thand|garmi)\b",
    "reminders": r"याद|उठा|अलार्म|टाइमर|रिमाइंड|\b(yaad|uthana|utha dena|alarm|timer)\b",
    "pc": r"खोल|आवाज़|आवाज|गाना|बंद कर|स्क्रीनशॉट|लॉक|\b(kholo|khol do|awaaz|aawaz|gaana|gana|band karo)\b",
    "news": r"समाचार|ख़बर|खबर|न्यूज़|शेयर बाज़ार|\b(khabar|samachar)\b",
    "system": r"समय|कितने बजे|बजे|तारीख|बैटरी|\b(kitne baje|samay|tarikh|battery)\b",
    "notes": r"नोट|लिख ल|लिख दो|\b(likh lo|likh do)\b",
    "todo": r"काम की सूची|टू-?डू|\b(kaam ki list)\b",
    "memory": r"याद है|मेरे बारे में|\b(yaad hai|mere baare)\b",
    "web": r"खोज|सर्च|\b(khojo|search karo)\b",
    "vision": r"स्क्रीन पर|\b(screen par|screen pe)\b",
    "briefing": r"सुप्रभात|गुड मॉर्निंग|\b(suprabhat)\b",
}

# Cheap keyword triggers that must never be missed.
KEYWORDS = {
    "reminders": r"\b(remind|reminders?|timers?|alarms?|wake me|ping me|schedule|reschedule)\b",
    "todo": r"\b(to-?do|todos|task list|my list|done with|finished the|check (it|that) off)\b",
    "notes": r"\b(note|notes|write (this|that) down|jot)\b",
    "pc": r"\b(open|launch|fire up|volume|mute|unmute|lock|screenshot|play|pause|next song|skip|whatsapp|text|message|e-?mail|call)\b",
    "weather": r"\b(weather|rain|temperature|forecast|umbrella|mausam)\b",
    "vision": r"\b(my screen|on screen|on the screen|this error)\b",
    "documents": r"\bmy (documents|files|docs|pdfs?)\b|\bmy [\w ]{0,20}(agreement|contract|syllabus|lease|report|resume|policy|manual|pdf)\b",
    "news": r"\b(news|headlines|markets?|stocks?)\b",
    "web": (r"\b(search|google|look (it |that )?up|latest|post.?credits?|box office|release date|released|come[s]? out|"
            r"trailer|sequel|season \d+|episode|who won|election|ceo of|price of|launch(ed|es)?)\b|https?://|\.(com|org|in|net)\b"),
    "memory": r"\b(remember|forget|do you know (about )?me|recall)\b",
    "remember": r"\b(remember|don't forget|my (name|sister|brother|mom|mother|dad|father|wife|husband|girlfriend|boyfriend|friend|best friend|boss|birthday|exam|favourite|favorite|address|car)|i (like|love|hate|prefer|am allergic|work|study|live)|i'm (allergic|learning|working|studying))\b",
}


class ToolRouter:
    def __init__(self, tools: list[dict]):
        self.tools = {t["function"]["name"]: t for t in tools}
        self.available = True
        self._recent: list[set[str]] = []
        names, texts = [], []
        for group, (_, examples) in GROUPS.items():
            for ex in examples:
                names.append(group)
                texts.append(ex)
        try:
            self._vectors = embed(texts, "query")
            self._groups = names
        except EmbeddingUnavailable as exc:
            log.warning("Tool routing disabled (%s); sending every tool.", exc)
            self.available = False

    def score(self, text: str) -> dict[str, float]:
        q = embed([text], "query")[0]
        sims = self._vectors @ q
        best: dict[str, float] = {}
        for group, s in zip(self._groups, sims):
            best[group] = max(best.get(group, -1.0), float(s))
        return best

    def groups_for(self, text: str) -> set[str]:
        lowered = text.lower()
        chosen = {g for g, pattern in KEYWORDS.items() if re.search(pattern, lowered)}
        chosen |= {g for g, pattern in HINDI_KEYWORDS.items() if re.search(pattern, lowered)}
        if not chosen and re.search(r"[\u0900-\u097F]", text):
            return set(GROUPS)  # Hindi we couldn't classify: offer everything rather than miss a tool
        try:
            scores = self.score(text)
            chosen |= {g for g, s in scores.items() if s >= MATCH}
        except EmbeddingUnavailable:
            return set(GROUPS)
        return chosen

    @staticmethod
    def _keyword_groups(text: str) -> set[str]:
        lowered = text.lower()
        return {g for g, pattern in KEYWORDS.items() if re.search(pattern, lowered)}

    def select(self, text: str, last_reply: str = "") -> list[dict]:
        """Tool definitions to offer for this message (last_reply: what FRIDAY said just before it)."""
        if not self.available:
            return list(self.tools.values())
        lowered = text.lower().strip()
        recent = set().union(*self._recent) if self._recent else set()
        groups: set[str] = set()
        if is_reaction(lowered) and not (AFFIRM.match(lowered) and last_reply.rstrip().endswith("?")):
            return []  # "okay I got it", "crazy": just talk (a yes to her question still goes on below)
        if last_reply and FOLLOW_UP.match(lowered):
            # a reply to FRIDAY: her last words and the tools just used say what it's about, not its own few words
            groups = self._keyword_groups(text) | self._keyword_groups(last_reply) | recent
        if not groups:
            groups = self.groups_for(text)
            if not groups and QUESTION.search(lowered) and RECENT.search(lowered) and not SMALL_TALK.search(lowered):
                groups = {"web"}
            if REFERS_BACK.search(lowered):
                groups |= recent
        grouped = {n for names_, _ in GROUPS.values() for n in names_}
        names = list(ALWAYS) + [n for n in self.tools if n not in grouped]  # new tools without a group: always offer
        for g in groups:
            names.extend(GROUPS[g][0])
        return [self.tools[n] for n in dict.fromkeys(names) if n in self.tools]

    def used(self, tool_names: list[str]) -> None:
        """Remember which groups the last turn used, for follow-up questions."""
        groups = {g for g, (names, _) in GROUPS.items() if set(names) & set(tool_names)}
        self._recent.append(groups)
        self._recent = self._recent[-STICKY_TURNS:]
