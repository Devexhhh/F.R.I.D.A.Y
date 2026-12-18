"""
A tiny thread-safe event bus. The agent, mic thread and TTS thread publish
events ("state", "user", "friday", "tool", ...) and the HUD streams them to the browser.
"""

import asyncio
import threading
import time
from collections import deque
from typing import Any

REPLAY_TYPES = {"user", "friday", "tool", "reminder", "info"}
SINK_TYPES = REPLAY_TYPES | {"state"}


class EventBus:
    def __init__(self, history: int = 60):
        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribers: set[asyncio.Queue] = set()
        self._history: deque[dict] = deque(maxlen=history)
        self._lock = threading.Lock()
        self.state = "booting"
        self.sink = None  # set by the agent: writes the journal (friday.activity.record_event)

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def publish(self, type_: str, **data: Any) -> None:
        """Safe to call from any thread."""
        event = {"type": type_, "ts": time.time(), **data}
        with self._lock:
            if type_ == "state":
                self.state = data.get("state", self.state)
            if type_ in REPLAY_TYPES:
                self._history.append(event)
        sink = self.sink
        if sink and type_ in SINK_TYPES:
            try:
                sink(event)
            except Exception:
                pass  # the journal must never break the assistant
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        for q in list(self._subscribers):
            try:
                loop.call_soon_threadsafe(_offer, q, event)
            except RuntimeError:
                pass  # loop shutting down

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        with self._lock:
            for event in self._history:
                q.put_nowait(event)
            q.put_nowait({"type": "state", "state": self.state, "ts": time.time()})
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)


def _offer(q: asyncio.Queue, event: dict) -> None:
    try:
        q.put_nowait(event)
    except asyncio.QueueFull:
        pass  # a stalled browser tab shouldn't back up the assistant


bus = EventBus()
