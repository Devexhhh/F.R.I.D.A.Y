"""
Productivity tools — long-term memory, reminders/timers/alarms, notes, to-do list.
"""

import asyncio
import time
import uuid
from datetime import datetime, timedelta

from friday import reminders
from friday.memory import MemoryStore
from friday.storage import JsonStore, data_path

_memory: MemoryStore | None = None
_todos = JsonStore("todos.json", [])
_STOP = {"the", "and", "for", "item", "task", "todo", "that", "this", "one", "with", "from", "off", "done"}


def memory() -> MemoryStore:
    global _memory
    if _memory is None:
        _memory = MemoryStore()
    return _memory


def open_todos() -> list[dict]:
    with _todos.lock:
        return [t for t in _todos.load() if not t["done"]]


def add_todo_text(text: str) -> dict:
    item = {"id": uuid.uuid4().hex[:6], "text": text.strip(), "done": False, "created": time.time()}
    with _todos.lock:
        todos = _todos.load()
        todos.append(item)
        _todos.save(todos)
    return item


def all_todos() -> list[dict]:
    with _todos.lock:
        return _todos.load()


def complete_todo_id(todo_id: str) -> dict | None:
    """Check off one to-do by its id (used by the HUD's Done button)."""
    with _todos.lock:
        todos = _todos.load()
        target = next((t for t in todos if t["id"] == todo_id and not t["done"]), None)
        if target:
            target["done"], target["completed"] = True, time.time()
            _todos.save(todos)
        return target


def register(mcp):

    # --- Memory -------------------------------------------------------------------

    @mcp.tool()
    async def remember(fact: str) -> str:
        """Save a fact about the user to long-term memory (preferences, plans, people, dates). Write it as a full sentence, e.g. 'The user's exam is on 19 December'."""
        return await asyncio.to_thread(memory().add, fact)

    @mcp.tool()
    async def recall(query: str = "") -> str:
        """Search long-term memory for things the user told you before. Use an empty query to list everything you remember."""
        if not query.strip() or query.strip().lower() in ("everything", "all", "me", "about me"):
            found = (await asyncio.to_thread(memory().all))[-20:]
        else:
            found = await asyncio.to_thread(memory().search, query, 5)
        if not found:
            return "Nothing in memory about that."
        return "\n".join(f"- {m.text} (saved {datetime.fromtimestamp(m.created):%d %b %Y})" for m in found)

    @mcp.tool()
    async def forget(fact: str) -> str:
        """Delete a memory when the user asks you to forget something."""
        return await asyncio.to_thread(memory().forget, fact)

    # --- Reminders / timers / alarms ------------------------------------------------

    @mcp.tool()
    def set_reminder(when: str = "", message: str = "") -> str:
        """Set a timer, reminder or alarm. `when` is copied from the user's words: '5 seconds', 'in 2 hours', 'half an hour', '7 am', 'tomorrow at 6:30 pm'. `message` is what to remind about; leave empty for a plain timer or alarm."""
        if not str(when).strip():
            return "Couldn't set it: no time was given. Ask the user when."
        try:
            due, clock = reminders.parse_when(str(when))
        except ValueError as exc:
            return f"Couldn't set it: {exc}"
        kind = "reminder" if message.strip() else ("alarm" if clock else "timer")
        item = reminders.add(message, due, kind)
        text = reminders.describe(item)
        return f"Done. {text[0].upper()}{text[1:]}."

    @mcp.tool()
    def list_reminders() -> str:
        """List upcoming reminders, timers and alarms."""
        items = reminders.pending()
        if not items:
            return "No reminders set."
        return "\n".join(f"{i}. {reminders.describe(r)}" for i, r in enumerate(items, 1))

    @mcp.tool()
    def change_reminder(which: str = "", when: str = "") -> str:
        """Move a reminder, timer or alarm that already exists to a new day or time: edit, change, reschedule, "it's Friday, not Saturday".
        Use this, never set_reminder, to correct one. Example: which='gym', when='Friday at 10 am'.
        `which` names the reminder (a word from it like 'gym', or its old day like 'Saturday'); `when` is the new time."""
        item = reminders.find(str(which))
        if not item:
            items = reminders.pending()
            if not items:
                return "There are no reminders to change. Offer to set one."
            listing = "; ".join(f"{i}. {reminders.describe(r)}" for i, r in enumerate(items, 1))
            return f"No reminder matches '{which}'. These are all the reminders: {listing}. Ask the user which one, or call again with its number."
        if not str(when).strip():
            return "Couldn't change it: no new time was given. Ask the user when."
        old = datetime.fromtimestamp(item["due"])
        try:
            due, _ = reminders.parse_when(str(when), default_time=(old.hour, old.minute))
        except ValueError as exc:
            return f"Couldn't change it: {exc}"
        if abs(due.timestamp() - item["due"]) < 60:
            return f"Nothing to change: the {reminders.describe(item)} is already at that time. Tell the user it's already set."
        moved = reminders.reschedule(item["id"], due)
        when = datetime.fromtimestamp(moved["due"])
        return (f"Done. The '{moved['message']}' {moved['kind']} is now on {when:%A %d %B} at "
                f"{when.strftime('%I:%M %p').lstrip('0')}. Before, it was on {old:%A}.")

    @mcp.tool()
    def cancel_reminder(which: str) -> str:
        """Cancel a reminder, timer or alarm. `which` is its number from the list, or words from its message."""
        item = reminders.cancel(which)
        return f"Cancelled {reminders.describe(item)}." if item else f"No reminder matches '{which}'."

    # --- Notes ---------------------------------------------------------------------

    @mcp.tool()
    def add_note(text: str) -> str:
        """Write down a note for the user (ideas, things to look up, anything they dictate)."""
        path = data_path("notes.md")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"- [{datetime.now():%Y-%m-%d %H:%M}] {text.strip()}\n")
        return "Noted."

    @mcp.tool()
    def read_notes(count: int = 5) -> str:
        """Read back the user's most recent notes."""
        path = data_path("notes.md")
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        lines = [line for line in lines if line.strip()]
        return "\n".join(lines[-max(1, count):]) if lines else "No notes yet."

    # --- To-do list ----------------------------------------------------------------

    @mcp.tool()
    def add_todo(item: str) -> str:
        """Add an item to the user's to-do list."""
        add_todo_text(item)
        return f"Added to your list: {item.strip()}"

    @mcp.tool()
    def list_todos() -> str:
        """Read the user's open to-do items."""
        items = open_todos()
        return "\n".join(f"{i}. {t['text']}" for i, t in enumerate(items, 1)) if items else "Your to-do list is empty."

    @mcp.tool()
    def complete_todo(item: str) -> str:
        """Mark a to-do item as done. `item` is its number from the list, or words from it."""
        query = item.strip().lower()
        with _todos.lock:
            todos = _todos.load()
            pending = [t for t in todos if not t["done"]]
            target = None
            if query.isdigit() and 1 <= int(query) <= len(pending):
                target = pending[int(query) - 1]
            else:
                words = {w for w in query.split() if len(w) > 2 and w not in _STOP}
                if words:
                    target = next((t for t in pending if query in t["text"].lower()), None) or next(
                        (t for t in pending if words & set(t["text"].lower().split())), None)
            if not target:
                return f"Nothing on your list matches '{item}'."
            target["done"], target["completed"] = True, time.time()
            _todos.save(todos)
        return f"Checked off: {target['text']}"
