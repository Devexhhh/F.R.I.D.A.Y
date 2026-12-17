"""
Small persistence helpers: a thread-safe JSON file and the shared embedding call.
All of FRIDAY's own data lives in config.DATA_DIR (default: ./data).
"""

import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import ollama

from friday.config import config


def data_path(name: str) -> Path:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    return config.DATA_DIR / name


class JsonStore:
    """A JSON document on disk, read/written atomically under a lock."""

    _locks: dict[Path, threading.Lock] = {}

    def __init__(self, filename: str, default: Any):
        self.path = data_path(filename)
        self.default = default
        self.lock = JsonStore._locks.setdefault(self.path, threading.Lock())

    def load(self) -> Any:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return json.loads(json.dumps(self.default))  # fresh copy

    def save(self, value: Any) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)


# --- Embeddings (Ollama, e.g. nomic-embed-text) -------------------------------

_PREFIX = {"query": "search_query: ", "document": "search_document: "}


class EmbeddingUnavailable(RuntimeError):
    pass


def embed(texts: list[str], kind: str = "document") -> np.ndarray:
    """Return L2-normalised embeddings, shape (len(texts), dim)."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    prefix = _PREFIX[kind] if "nomic" in config.EMBED_MODEL else ""
    try:
        client = ollama.Client(host=config.OLLAMA_HOST)
        vectors = []
        for i in range(0, len(texts), 32):
            batch = [prefix + t for t in texts[i:i + 32]]
            vectors.extend(client.embed(model=config.EMBED_MODEL, input=batch).embeddings)
    except Exception as exc:
        raise EmbeddingUnavailable(
            f"Embedding model '{config.EMBED_MODEL}' unavailable ({exc}). Run: ollama pull {config.EMBED_MODEL}"
        ) from exc
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-9)
