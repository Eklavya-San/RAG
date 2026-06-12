"""
Lightweight in-memory document processing status tracker.
Keys are filenames; values are status dicts.
On server restart, status resets (acceptable for current single-tenant setup).
"""
import threading
from typing import Literal

_status_store: dict[str, dict] = {}
_lock = threading.Lock()

Status = Literal["pending", "processing", "done", "failed"]


def set_status(filename: str, status: Status, detail: str = "", chunk_count: int = 0):
    with _lock:
        _status_store[filename] = {
            "filename": filename,
            "status": status,
            "detail": detail,
            "chunk_count": chunk_count,
        }


def get_status(filename: str) -> dict | None:
    with _lock:
        return _status_store.get(filename)


def get_all_statuses() -> list[dict]:
    with _lock:
        return list(_status_store.values())
