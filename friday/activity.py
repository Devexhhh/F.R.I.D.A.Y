"""
FRIDAY's journal and usage counters, for the HUD's Schedules and Usage pages.

  data/activity.jsonl   what you said, what she answered, the tools she used and the reminders that went off
                        (one JSON object per line, last 14 days)
  data/usage.json       per day: tokens in/out and time per model, replies, tools, time to first words

Only counts and short texts are kept; everything stays in the data folder.
"""

import json
import threading
import time
from datetime import date, datetime, timedelta

from friday.storage import JsonStore, data_path

KEEP_DAYS = 14
USAGE_DAYS = 60
_lock = threading.Lock()
_reply = {"text": "", "ts": 0.0}  # FRIDAY's sentences for one reply, joined into one journal line
_usage = JsonStore("usage.json", {"days": {}})


def _journal_path():
    return data_path("activity.jsonl")


def _append(entry: dict) -> None:
    with _journal_path().open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _short(value, limit: int = 160) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _flush_reply() -> None:
    if _reply["text"]:
        _append({"ts": _reply["ts"], "who": "friday", "text": _short(_reply["text"], 400)})
        _reply.update(text="", ts=0.0)


def record_event(event: dict) -> None:
    """The event bus's sink: keep the conversation, tool and reminder events."""
    kind = event.get("type")
    with _lock:
        try:
            if kind == "friday":
                if not _reply["text"]:
                    _reply["ts"] = event["ts"]
                _reply["text"] = (_reply["text"] + " " + event.get("text", "")).strip()
                return
            if kind == "state":  # a finished reply: write it out once she goes idle
                if event.get("state") not in ("speaking", "thinking", "transcribing"):
                    _flush_reply()
                return
            _flush_reply()
            if kind == "user":
                _append({"ts": event["ts"], "who": "you", "text": _short(event.get("text", ""), 300)})
            elif kind == "tool":
                args = event.get("args") or {}
                detail = ", ".join(f"{v}" for v in args.values() if v not in ("", None)) if isinstance(args, dict) else args
                _append({"ts": event["ts"], "who": "tool", "text": event.get("name", ""), "detail": _short(detail, 120)})
            elif kind == "reminder":
                _append({"ts": event["ts"], "who": "reminder", "text": _short(event.get("text", "")),
                         "detail": event.get("kind", "reminder")})
            elif kind == "info" and event.get("text") == "interrupted":
                _append({"ts": event["ts"], "who": "info", "text": "interrupted"})
        except OSError:
            pass  # the journal is a nice-to-have; never break the assistant over it


def journal(since: float = 0.0, limit: int = 400) -> list[dict]:
    """Journal entries newer than `since`, oldest first."""
    with _lock:
        _flush_reply()
        try:
            lines = _journal_path().read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
    out = []
    for line in lines[-5000:]:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("ts", 0) >= since:
            out.append(entry)
    return out[-limit:]


def prune() -> None:
    """Drop journal lines older than KEEP_DAYS (run at start-up)."""
    cutoff = time.time() - KEEP_DAYS * 86400
    with _lock:
        path = _journal_path()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return
        keep = []
        for line in lines:
            try:
                if json.loads(line).get("ts", 0) >= cutoff:
                    keep.append(line)
            except ValueError:
                pass
        if len(keep) != len(lines):
            tmp = path.with_suffix(".tmp")
            tmp.write_text("".join(f"{line}\n" for line in keep), encoding="utf-8")
            tmp.replace(path)


# --- usage --------------------------------------------------------------------------------------

def _day(data: dict, when: float | None = None) -> dict:
    key = datetime.fromtimestamp(when or time.time()).date().isoformat()
    day = data["days"].setdefault(key, {"models": {}, "replies": 0, "tools": 0, "interrupts": 0,
                                        "first_word_sum": 0.0, "reply_sum": 0.0, "timed": 0})
    cutoff = (date.today() - timedelta(days=USAGE_DAYS)).isoformat()
    for old in [k for k in data["days"] if k < cutoff]:
        del data["days"][old]
    return day


def record_llm(model: str, prompt_tokens: int | None, output_tokens: int | None, seconds: float | None,
               chat: bool = True) -> None:
    """One model call (a reply round, a greeting, a look at the screen). `chat`: the conversation model."""
    with _usage.lock:
        data = _usage.load()
        m = _day(data)["models"].setdefault(model, {"calls": 0, "in": 0, "out": 0, "secs": 0.0})
        m["calls"] += 1
        m["in"] += int(prompt_tokens or 0)
        m["out"] += int(output_tokens or 0)
        m["secs"] = round(m["secs"] + float(seconds or 0), 3)
        if chat:  # how full the conversation's context window was
            data["last_prompt_tokens"] = int(prompt_tokens or 0)
        _usage.save(data)


def record_turn(first_word: float | None, total: float, interrupted: bool) -> None:
    """One answered request: how long until she started talking, and until she finished."""
    with _usage.lock:
        data = _usage.load()
        day = _day(data)
        day["replies"] += 1
        day["interrupts"] += int(interrupted)
        if first_word is not None:
            day["timed"] += 1
            day["first_word_sum"] = round(day["first_word_sum"] + first_word, 3)
            day["reply_sum"] = round(day["reply_sum"] + total, 3)
        _usage.save(data)


def record_tool() -> None:
    with _usage.lock:
        data = _usage.load()
        _day(data)["tools"] += 1
        _usage.save(data)


def usage() -> dict:
    with _usage.lock:
        return _usage.load()
