"""SQLite persistence (stdlib sqlite3): projects for the dashboard and flow state.

Seeds five demo projects on first run so the agent dashboard matches the
approved design out of the box.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "solquote.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    address TEXT NOT NULL,
    monthly_bill REAL,
    status TEXT NOT NULL DEFAULT 'draft_roof',
    roof_model TEXT,
    summary TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""

SEED_PROJECTS = [
    {
        "address": "77 Basalt Way, Bend OR", "status": "quoted",
        "summary": {"panels": "22", "value": "$26,400", "imagery": "green",
                    "imagery_text": "High res", "ai": "green", "ai_text": "All confirmed",
                    "attention": False, "updated": "1 h ago", "thumb": 20},
    },
    {
        "address": "310 Camas St, Vancouver WA", "status": "draft_roof",
        "summary": {"panels": "—", "value": "—", "imagery": "amber",
                    "imagery_text": "Low res 2021", "ai": "amber", "ai_text": "3 unconfirmed",
                    "attention": True, "updated": "3 h ago", "thumb": 6},
    },
    {
        "address": "95 Juniper Loop, Salem OR", "status": "survey_booked",
        "summary": {"panels": "18", "value": "$21,700", "imagery": "green",
                    "imagery_text": "High res", "ai": "green", "ai_text": "All confirmed",
                    "attention": False, "updated": "yesterday", "thumb": 17},
    },
    {
        "address": "2203 NE Failing St, Portland OR", "status": "blocked",
        "summary": {"panels": "—", "value": "—", "imagery": "red",
                    "imagery_text": "No imagery", "ai": "red", "ai_text": "Blocked",
                    "attention": True, "updated": "2 days ago", "thumb": 0},
    },
    {
        "address": "18 Larch Ct, Hillsboro OR", "status": "quoted",
        "summary": {"panels": "12", "value": "$14,300", "imagery": "green",
                    "imagery_text": "High res", "ai": "green", "ai_text": "All confirmed",
                    "attention": False, "updated": "3 days ago", "thumb": 11},
    },
]


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)
        try:
            conn.execute("ALTER TABLE projects ADD COLUMN location TEXT")
        except sqlite3.OperationalError:
            pass  # column already exists
        count = conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        if count == 0:
            now = time.time()
            for i, seed in enumerate(SEED_PROJECTS):
                conn.execute(
                    "INSERT INTO projects (id, address, status, summary, created_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (uuid.uuid4().hex[:10], seed["address"], seed["status"],
                     json.dumps(seed["summary"]), now - (i + 1) * 4000, now - (i + 1) * 3600),
                )


def create_project(address: str, monthly_bill: float | None) -> dict:
    now = time.time()
    pid = uuid.uuid4().hex[:10]
    with connect() as conn:
        conn.execute(
            "INSERT INTO projects (id, address, monthly_bill, status, summary, created_at, updated_at)"
            " VALUES (?, ?, ?, 'draft_roof', ?, ?, ?)",
            (pid, address, monthly_bill,
             json.dumps({"panels": "—", "value": "—", "imagery": "amber",
                         "imagery_text": "Pending", "ai": "amber", "ai_text": "Drafting",
                         "attention": True, "updated": "just now", "thumb": 0}),
             now, now),
        )
    return get_project(pid)


def get_project(pid: str) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["roof_model"] = json.loads(d["roof_model"]) if d["roof_model"] else None
    d["summary"] = json.loads(d["summary"]) if d["summary"] else {}
    d["location"] = json.loads(d["location"]) if d.get("location") else None
    return d


def list_projects() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
    out = []
    for row in rows:
        d = dict(row)
        d["roof_model"] = json.loads(d["roof_model"]) if d["roof_model"] else None
        d["summary"] = json.loads(d["summary"]) if d["summary"] else {}
        d["location"] = json.loads(d["location"]) if d.get("location") else None
        out.append(d)
    return out


def update_project(pid: str, **fields) -> dict | None:
    allowed = {"status", "roof_model", "summary", "monthly_bill", "location"}
    sets, values = [], []
    for key, value in fields.items():
        if key not in allowed:
            continue
        if key in {"roof_model", "summary", "location"} and value is not None and not isinstance(value, str):
            value = json.dumps(value)
        sets.append(f"{key} = ?")
        values.append(value)
    if sets:
        sets.append("updated_at = ?")
        values.append(time.time())
        values.append(pid)
        with connect() as conn:
            conn.execute(f"UPDATE projects SET {', '.join(sets)} WHERE id = ?", values)
    return get_project(pid)
