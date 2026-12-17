"""
Long-term memory: facts FRIDAY should remember about you, stored in SQLite
with embeddings so they can be recalled by meaning, not exact words.
Falls back to keyword matching if the embedding model is missing.
"""

import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass

import numpy as np

from friday.storage import EmbeddingUnavailable, data_path, embed

DUPLICATE_SIMILARITY = 0.93
RELEVANT_SIMILARITY = 0.60   # measured: related facts score >= 0.67, unrelated <= 0.55
STOPWORDS = {"the", "and", "for", "what", "who", "when", "where", "how", "you", "your", "user", "user's",
             "about", "with", "that", "this", "from", "have", "are", "was", "is", "my", "me", "do"}


@dataclass
class Memory:
    id: int
    text: str
    created: float
    score: float = 0.0


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[\w']+", text.lower()) if len(w) > 2 and w not in STOPWORDS}


class MemoryStore:
    def __init__(self, filename: str = "memory.db"):
        self.path = data_path(filename)
        with closing(self._connect()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS memories ("
                " id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL,"
                " created REAL NOT NULL, embedding BLOB)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def _rows(self) -> list[tuple]:
        with closing(self._connect()) as db:
            return db.execute("SELECT id, text, created, embedding FROM memories ORDER BY created").fetchall()

    def all(self) -> list[Memory]:
        return [Memory(r[0], r[1], r[2]) for r in self._rows()]

    def add(self, text: str) -> str:
        text = text.strip()
        if not text:
            return "Nothing to remember."
        try:
            vector = embed([text], "document")[0]
        except EmbeddingUnavailable:
            vector = None
        if vector is not None:
            for match in self._semantic(vector, k=1):
                if match.score >= DUPLICATE_SIMILARITY:
                    with closing(self._connect()) as db, db:
                        db.execute("UPDATE memories SET text=?, created=?, embedding=? WHERE id=?",
                                   (text, time.time(), vector.tobytes(), match.id))
                    return f"Updated an existing memory: {text}"
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO memories (text, created, embedding) VALUES (?, ?, ?)",
                       (text, time.time(), None if vector is None else vector.tobytes()))
        return f"Remembered: {text}"

    def _semantic(self, query_vec: np.ndarray, k: int) -> list[Memory]:
        rows = [r for r in self._rows() if r[3] is not None]
        if not rows:
            return []
        matrix = np.stack([np.frombuffer(r[3], dtype=np.float32) for r in rows])
        if matrix.shape[1] != query_vec.shape[0]:
            return []  # embedding model changed; keyword search still works
        scores = matrix @ query_vec
        order = np.argsort(-scores)[:k]
        return [Memory(rows[i][0], rows[i][1], rows[i][2], float(scores[i])) for i in order]

    def search(self, query: str, k: int = 5, min_score: float = RELEVANT_SIMILARITY) -> list[Memory]:
        try:
            return [m for m in self._semantic(embed([query], "query")[0], k) if m.score >= min_score]
        except EmbeddingUnavailable:
            pass
        # Keyword fallback when the embedding model isn't available
        q = _words(query)
        scored = []
        for m in self.all():
            overlap = len(q & _words(m.text))
            if overlap:
                scored.append(Memory(m.id, m.text, m.created, overlap / max(len(q), 1)))
        return sorted(scored, key=lambda m: -m.score)[:k]

    def forget(self, query: str) -> str:
        matches = self.search(query, k=1)
        if not matches:
            return f"I don't have a memory matching: {query}"
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM memories WHERE id=?", (matches[0].id,))
        return f"Forgotten: {matches[0].text}"
