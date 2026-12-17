"""
Wake word + interrupt phrase detection on Whisper transcripts.

"Hey FRIDAY, what's the weather?"  -> woke=True, command="what's the weather?"
"FRIDAY."                          -> woke=True, command=""
"What's the time, FRIDAY?"         -> woke=True, command="What's the time"
"Remind me on Friday to call mom"  -> woke=False (a weekday mid-sentence isn't the wake word)
"""

import re

_NAME = r"(?:friday|fri\s?day|fryday|frieday|फ्राइडे|फ़्राइडे|फ्रायडे|फ्राईडे)"
_GREETING = r"(?:(?:hey|hi|hello|ok|okay|yo|oi|hey\s+there|हे|हाय)[\s,.!-]+)?"
_SEP = r"[\s,.!?।:;-]"

WAKE_START = re.compile(rf"^{_SEP}*{_GREETING}{_NAME}(?={_SEP}|$){_SEP}*", re.IGNORECASE)
WAKE_END = re.compile(rf"[\s,]+{_NAME}{_SEP}*$", re.IGNORECASE)

STOP = re.compile(
    r"\b(stop|wait|hold on|hang on|enough|shut up|be quiet|quiet|cancel|pause|never ?mind|ruko|bas|chup)\b"
    r"|रुको|बस|चुप",
    re.IGNORECASE,
)


def parse_wake(text: str) -> tuple[bool, str]:
    """Return (wake word present at start/end, the text without it)."""
    m = WAKE_START.match(text)
    if m:
        return True, text[m.end():].strip()
    m = WAKE_END.search(text)
    if m:
        return True, text[:m.start()].strip(" ,")
    return False, text.strip()


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def is_echo(heard: str, spoken: str) -> bool:
    """True if what the mic heard is mostly FRIDAY's own recent speech."""
    heard_words = _words(heard)
    if not heard_words:
        return True
    spoken_words = set(_words(spoken))
    overlap = sum(1 for w in heard_words if w in spoken_words)
    return overlap / len(heard_words) >= 0.6


def is_interrupt(heard: str, spoken: str) -> tuple[bool, str]:
    """Decide whether speech heard while FRIDAY talks should cut her off.

    Returns (interrupt, follow_up_command). A bare "stop" has no follow-up;
    "FRIDAY, what's the time instead" interrupts and carries a new command.
    """
    woke, rest = parse_wake(heard)
    if woke:
        # Her own name rarely appears in her speech, so this is the user.
        follow_up = "" if (not rest or STOP.fullmatch(rest.strip(" .!?,"))) else rest
        return True, follow_up
    if STOP.search(heard) and not is_echo(heard, spoken):
        return True, ""
    return False, ""
