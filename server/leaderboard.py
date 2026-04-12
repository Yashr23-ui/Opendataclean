"""server/leaderboard.py
Persistent leaderboard backed by a JSON file at LEADERBOARD_PATH.
Falls back to in-memory storage if the path is not writable (e.g. local dev).
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone

LEADERBOARD_PATH = os.getenv("LEADERBOARD_PATH", "/data/leaderboard.json")

_lock      = threading.Lock()
_in_memory: list[dict] = []   # fallback when filesystem is unavailable


# ── Internal persistence ──────────────────────────────────────────────────────

def _load() -> list[dict]:
    try:
        if os.path.exists(LEADERBOARD_PATH):
            with open(LEADERBOARD_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return list(_in_memory)


def _save(entries: list[dict]) -> None:
    global _in_memory
    _in_memory = list(entries)
    try:
        dirpath = os.path.dirname(LEADERBOARD_PATH)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        with open(LEADERBOARD_PATH, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, default=str)
    except Exception:
        pass   # silently use in-memory


# ── Public API ────────────────────────────────────────────────────────────────

def submit(entry: dict) -> dict:
    """Persist a leaderboard entry.  Adds a UTC timestamp if not present."""
    entry = dict(entry)   # don't mutate caller's dict
    entry.setdefault(
        "timestamp",
        datetime.now(tz=timezone.utc).isoformat(),
    )
    with _lock:
        entries = _load()
        entries.append(entry)
        _save(entries)
    return entry


def get_all() -> list[dict]:
    """Return every entry across all tasks."""
    with _lock:
        return _load()


def get_top(task: str | None = None, n: int = 10) -> list[dict]:
    """Return top-N entries, optionally filtered by task, sorted by score desc."""
    entries = get_all()
    if task:
        entries = [e for e in entries if e.get("task") == task]
    entries.sort(key=lambda e: e.get("score", 0.0), reverse=True)
    return entries[:n]


def get_by_agent(agent_name: str) -> list[dict]:
    """Return all entries submitted by a specific agent."""
    return [e for e in get_all() if e.get("agent_name") == agent_name]


def summary() -> dict:
    """Return top-3 per task as a single summary dict."""
    entries = get_all()
    out: dict[str, list] = {}
    for task in ("easy", "medium", "hard"):
        task_entries = sorted(
            [e for e in entries if e.get("task") == task],
            key=lambda e: e.get("score", 0.0),
            reverse=True,
        )
        out[task] = task_entries[:3]
    return out
