"""
Reminders, timers and alarms — persisted to data/reminders.json so they
survive restarts. The agent polls due() once a second and announces them.
"""

import re
import time
import uuid
from datetime import datetime, timedelta

from friday.storage import JsonStore

_store = JsonStore("reminders.json", [])


def parse_clock_time(text: str, now: datetime | None = None) -> datetime:
    """'18:30', '6:30 pm', '6pm', '07:05' -> the next datetime at that clock time."""
    now = now or datetime.now()
    m = re.fullmatch(r"\s*(\d{1,2})(?:[:.](\d{2}))?\s*([ap]\.?m\.?)?\s*", text.lower())
    if not m:
        raise ValueError(f"I couldn't understand the time '{text}'. Use something like 18:30 or 6:30 pm.")
    hour, minute, ampm = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if ampm:
        if not 1 <= hour <= 12:
            raise ValueError(f"'{text}' isn't a valid 12-hour time.")
        hour = hour % 12 + (12 if ampm.startswith("p") else 0)
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"'{text}' isn't a valid time.")

    def next_at(h: int) -> datetime:
        target = now.replace(hour=h, minute=minute, second=0, microsecond=0)
        return target + timedelta(days=1) if target <= now else target

    if not ampm and 1 <= hour <= 12:  # "at 10" / "7:30" without am/pm: whichever comes next
        return min(next_at(hour % 12), next_at(hour % 12 + 12))
    return next_at(hour)


_UNITS = {"s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1,
          "m": 60, "min": 60, "mins": 60, "minute": 60, "minutes": 60,
          "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600,
          "d": 86400, "day": 86400, "days": 86400}
_WORD_NUMS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
              "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
              "forty-five": 45, "sixty": 60, "ninety": 90, "couple": 2, "few": 3}


def parse_duration(text: str) -> float:
    """'6 seconds', '2 hours', '1h30m', '1 hour 30 minutes', 'half an hour', 'ninety seconds' -> seconds."""
    t = text.lower().strip()
    t = re.sub(r"\bhalf an? hour\b", "30 minutes", t)
    t = re.sub(r"\bquarter of an hour\b|\ba quarter hour\b", "15 minutes", t)
    t = re.sub(r"\b(\w+) and a half (hours?|minutes?)", lambda m: f"{m.group(1)} {m.group(2)} 30 {'minutes' if m.group(2).startswith('h') else 'seconds'}", t)
    t = re.sub(r"\b(couple|few) of\b", r"\1", t)
    for word, n in _WORD_NUMS.items():
        t = re.sub(rf"\b{word}\b", str(n), t)
    total, found = 0.0, False
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)\s*([a-z]+)", t):
        if unit in _UNITS:
            total += float(num) * _UNITS[unit]
            found = True
    if not found:
        bare = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", t)
        if bare:  # a bare number means minutes
            return float(bare.group(1)) * 60
        raise ValueError(f"I couldn't understand the duration '{text}'. Say something like '10 minutes' or '2 hours'.")
    return total


def parse_when(text: str, now: datetime | None = None) -> tuple[datetime, bool]:
    """Any way a user says when: '5 seconds', 'in 2 hours', '7 am', 'at 18:30', 'tomorrow at 6:30 pm'.

    Returns (due time, is_clock_time).
    """
    now = now or datetime.now()
    t = re.sub(r"\s+", " ", text.lower().strip().rstrip("."))
    tomorrow = "tomorrow" in t
    period = re.search(r"\b(morning|afternoon|evening|tonight|night)\b", t)
    clock_hint = bool(re.search(r"\bat\b|o'?clock|\d:\d|\b\d{1,2}\s*[ap]\.?m\b|tomorrow|tonight|morning|evening", t))
    t = re.sub(r"\b(tomorrow|today|tonight|this|in the|morning|afternoon|evening|night)\b", " ", t)
    t = re.sub(r"\b(at|in|after|from now)\b|o'?clock", " ", t).strip()
    t = re.sub(r"\s+", " ", t)
    if period and clock_hint and not re.search(r"[ap]\.?m\b", t):
        t += " am" if period.group(1) == "morning" else " pm"
    if not clock_hint:
        try:
            return now + timedelta(seconds=parse_duration(t)), False
        except ValueError:
            pass
    if tomorrow:  # the first matching time on tomorrow's date
        start = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return parse_clock_time(t, start - timedelta(seconds=1)), True
    return parse_clock_time(t, now), True


def _describe(ts: float) -> str:
    when = datetime.fromtimestamp(ts)
    days = (when.date() - datetime.now().date()).days
    day = {0: "today", 1: "tomorrow"}.get(days, when.strftime("%A %d %B"))
    return f"{day} at {when.strftime('%I:%M %p').lstrip('0')}"


def add(message: str, due: datetime, kind: str = "reminder") -> dict:
    item = {"id": uuid.uuid4().hex[:6], "message": message.strip() or kind, "due": due.timestamp(),
            "kind": kind, "created": time.time()}
    with _store.lock:
        items = _store.load()
        items.append(item)
        _store.save(items)
    return item


def pending() -> list[dict]:
    with _store.lock:
        return sorted(_store.load(), key=lambda r: r["due"])


def cancel(query: str) -> dict | None:
    """Cancel by id, by position (1 = soonest), or by words in the message."""
    query = query.strip().lower()
    with _store.lock:
        items = sorted(_store.load(), key=lambda r: r["due"])
        target = None
        if query.isdigit() and 1 <= int(query) <= len(items):
            target = items[int(query) - 1]
        else:
            for r in items:
                if r["id"] == query or (query and query in r["message"].lower()):
                    target = r
                    break
        if target:
            items.remove(target)
            _store.save(items)
        return target


def due(now: float | None = None) -> list[dict]:
    """Remove and return every reminder whose time has come."""
    now = now or time.time()
    with _store.lock:
        items = _store.load()
        ready = [r for r in items if r["due"] <= now]
        if ready:
            _store.save([r for r in items if r["due"] > now])
    return ready


def describe(item: dict) -> str:
    return f"{item['kind']} '{item['message']}' {_describe(item['due'])}"
