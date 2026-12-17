"""
"Chat with your files": indexes .txt / .md / .pdf / .docx (and common code/text
files) from config.DOCS_DIR into a local SQLite vector index, then finds the
passages most relevant to a question. Re-indexes only files that changed.
"""

import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import numpy as np

from friday.config import config
from friday.storage import data_path, embed

TEXT_EXT = {".txt", ".md", ".markdown", ".csv", ".json", ".py", ".js", ".ts", ".html", ".css", ".log", ".rst", ".ini", ".yaml", ".yml"}
DOC_EXT = TEXT_EXT | {".pdf", ".docx"}
MAX_FILE_BYTES = 25 * 1024 * 1024
CHUNK_CHARS, OVERLAP = 900, 150

_index_lock = threading.Lock()


def _read(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    if ext == ".docx":
        import docx
        return "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
    return path.read_text(encoding="utf-8", errors="ignore")


def _chunks(text: str) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + CHUNK_CHARS)
        if end < len(text):  # try to break at a sentence boundary
            cut = text.rfind(". ", start + CHUNK_CHARS // 2, end)
            end = cut + 1 if cut != -1 else end
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - OVERLAP, start + 1)
    return out


class DocumentIndex:
    def __init__(self, folder: Path | None = None, filename: str = "documents.db"):
        self.folder = folder or config.DOCS_DIR
        self.path = data_path(filename)
        with closing(self._connect()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, mtime REAL, size INTEGER)")
            db.execute("CREATE TABLE IF NOT EXISTS chunks (path TEXT, idx INTEGER, text TEXT, embedding BLOB)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def _files(self) -> list[Path]:
        self.folder.mkdir(parents=True, exist_ok=True)
        return [p for p in self.folder.rglob("*")
                if p.is_file() and p.suffix.lower() in DOC_EXT and p.stat().st_size <= MAX_FILE_BYTES]

    def refresh(self) -> dict:
        """Bring the index up to date. Returns counts of what changed."""
        with _index_lock, closing(self._connect()) as db:
            known = {row[0]: (row[1], row[2]) for row in db.execute("SELECT path, mtime, size FROM files")}
            current = {str(p): p for p in self._files()}
            stats = {"added": 0, "updated": 0, "removed": 0, "files": len(current), "errors": []}

            for gone in set(known) - set(current):
                db.execute("DELETE FROM chunks WHERE path=?", (gone,))
                db.execute("DELETE FROM files WHERE path=?", (gone,))
                stats["removed"] += 1

            for key, p in current.items():
                st = p.stat()
                if key in known and known[key] == (st.st_mtime, st.st_size):
                    continue
                try:
                    pieces = _chunks(_read(p))
                    vectors = embed(pieces, "document") if pieces else []
                except Exception as exc:
                    stats["errors"].append(f"{p.name}: {exc}")
                    continue
                db.execute("DELETE FROM chunks WHERE path=?", (key,))
                db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?)",
                               [(key, i, t, v.tobytes()) for i, (t, v) in enumerate(zip(pieces, vectors))])
                db.execute("INSERT OR REPLACE INTO files VALUES (?, ?, ?)", (key, st.st_mtime, st.st_size))
                stats["updated" if key in known else "added"] += 1
            db.commit()
        return stats

    def search(self, query: str, k: int = 4) -> list[dict]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT path, idx, text, embedding FROM chunks").fetchall()
        if not rows:
            return []
        q = embed([query], "query")[0]
        matrix = np.stack([np.frombuffer(r[3], dtype=np.float32) for r in rows])
        if matrix.shape[1] != q.shape[0]:
            raise RuntimeError("The document index was built with a different embedding model. Delete data/documents.db.")
        scores = matrix @ q
        order = [i for i in np.argsort(-scores)[:k] if scores[i] >= scores.max() - 0.08]  # only near-best passages
        return [{"file": Path(rows[i][0]).name, "path": rows[i][0], "text": rows[i][2], "score": float(scores[i])}
                for i in order]
