"""Local SQLite WAL storage for NEXTRONIC Cerebral Palsy Eye-Gaze AAC & Biometric Safety Platform."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import config as cfg

DB_PATH = cfg.MEMORY_DB_PATH


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def db_connection() -> Iterator[sqlite3.Connection]:
    conn = connect()
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db() -> None:
    with db_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                ui_lang TEXT NOT NULL DEFAULT 'en',
                interaction_mode TEXT NOT NULL DEFAULT 'gaze'
            );

            CREATE TABLE IF NOT EXISTS communication_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                created_at TEXT NOT NULL,
                category_en TEXT NOT NULL DEFAULT '',
                item_en TEXT NOT NULL,
                item_ar TEXT NOT NULL DEFAULT '',
                spoken_text TEXT NOT NULL,
                ui_lang TEXT NOT NULL DEFAULT 'en',
                trigger_mode TEXT NOT NULL DEFAULT 'gaze',
                urgent INTEGER NOT NULL DEFAULT 0,
                telegram_sent INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_comm_created ON communication_events(created_at);

            CREATE TABLE IF NOT EXISTS calibration_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                rmse_normalized REAL NOT NULL,
                points_count INTEGER NOT NULL DEFAULT 9,
                max_point_error REAL NOT NULL DEFAULT 0,
                per_point_errors_json TEXT NOT NULL DEFAULT '[]',
                notes TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS sensor_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                created_at TEXT NOT NULL,
                state_id INTEGER NOT NULL DEFAULT 0,
                state_name TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 1.0,
                inference_ms REAL NOT NULL DEFAULT 0.1,
                gyro_rms_dps REAL DEFAULT 0,
                dyn_accel_rms_g REAL DEFAULT 0,
                dominant_freq_hz REAL DEFAULT 0,
                has_max INTEGER NOT NULL DEFAULT 1,
                bpm REAL DEFAULT 0,
                spo2 REAL DEFAULT 0,
                source TEXT NOT NULL DEFAULT 'LIVE',
                telegram_sent INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS voice_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                created_at TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                content TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS telegram_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                event_type TEXT NOT NULL,
                message TEXT NOT NULL,
                ok INTEGER NOT NULL DEFAULT 0,
                detail TEXT NOT NULL DEFAULT ''
            );
            """
        )


def start_session(ui_lang: str = "en", interaction_mode: str = "gaze") -> str:
    init_db()
    sid = uuid.uuid4().hex[:12]
    with db_connection() as conn:
        conn.execute(
            "INSERT INTO sessions(session_id, started_at, ui_lang, interaction_mode) VALUES (?, ?, ?, ?)",
            (sid, now_iso(), ui_lang, interaction_mode),
        )
    return sid


def finish_session(session_id: str) -> None:
    with db_connection() as conn:
        conn.execute("UPDATE sessions SET ended_at = ? WHERE session_id = ?", (now_iso(), session_id))


def log_communication(
    session_id: str | None,
    category_en: str,
    item_en: str,
    item_ar: str,
    spoken_text: str,
    ui_lang: str = "en",
    trigger_mode: str = "gaze",
    urgent: bool = False,
    telegram_sent: bool = False,
) -> int:
    with db_connection() as conn:
        cur = conn.execute(
            """INSERT INTO communication_events(
                session_id, created_at, category_en, item_en, item_ar,
                spoken_text, ui_lang, trigger_mode, urgent, telegram_sent
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (session_id, now_iso(), category_en, item_en, item_ar, spoken_text, ui_lang, trigger_mode, int(urgent), int(telegram_sent)),
        )
        return int(cur.lastrowid or 0)


def log_calibration(rmse: float, points_count: int, per_point_errors: list[float], notes: str = "") -> int:
    max_err = max(per_point_errors) if per_point_errors else 0.0
    with db_connection() as conn:
        cur = conn.execute(
            """INSERT INTO calibration_history(created_at, rmse_normalized, points_count, max_point_error, per_point_errors_json, notes)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (now_iso(), round(float(rmse), 5), int(points_count), round(float(max_err), 5), json.dumps([round(float(e), 5) for e in per_point_errors]), notes),
        )
        return int(cur.lastrowid or 0)


def log_sensor_event(session_id: str | None, snap: dict[str, Any], source: str = "LIVE", telegram_sent: bool = False) -> int:
    with db_connection() as conn:
        cur = conn.execute(
            """INSERT INTO sensor_events(
                session_id, created_at, state_id, state_name, confidence, inference_ms,
                gyro_rms_dps, dyn_accel_rms_g, dominant_freq_hz, has_max, bpm, spo2, source, telegram_sent
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id, now_iso(),
                int(snap.get("state_id", 0)), str(snap.get("state_name", "CALM_REST")),
                float(snap.get("confidence", 1.0)), float(snap.get("inference_ms", 0.0)),
                float(snap.get("gyro_rms_dps", 0.0)), float(snap.get("dyn_accel_rms_g", 0.0)),
                float(snap.get("dominant_freq_hz", 0.0)), int(bool(snap.get("has_max_sensor", True))),
                float(snap.get("bpm", 0.0)) if snap.get("has_max_sensor", True) else 0.0,
                float(snap.get("spo2_pct", 0.0)) if snap.get("has_max_sensor", True) else 0.0,
                source, int(telegram_sent),
            ),
        )
        return int(cur.lastrowid or 0)


def log_voice_message(session_id: str | None, role: str, content: str) -> None:
    if not (content or "").strip():
        return
    with db_connection() as conn:
        conn.execute(
            "INSERT INTO voice_messages(session_id, created_at, role, content) VALUES (?, ?, ?, ?)",
            (session_id, now_iso(), role, content.strip()[:2000]),
        )


def log_telegram(event_type: str, message: str, ok: bool, detail: str = "") -> None:
    with db_connection() as conn:
        conn.execute(
            "INSERT INTO telegram_logs(created_at, event_type, message, ok, detail) VALUES (?, ?, ?, ?, ?)",
            (now_iso(), event_type[:40], message[:800], int(ok), detail[:300]),
        )


def get_stats() -> dict[str, int]:
    with db_connection() as conn:
        def cnt(q: str) -> int:
            return int(conn.execute(q).fetchone()["n"])
        return {
            "sessions": cnt("SELECT COUNT(*) AS n FROM sessions"),
            "communications": cnt("SELECT COUNT(*) AS n FROM communication_events"),
            "emergencies": cnt("SELECT COUNT(*) AS n FROM communication_events WHERE urgent = 1"),
            "calibrations": cnt("SELECT COUNT(*) AS n FROM calibration_history"),
            "sensor_events": cnt("SELECT COUNT(*) AS n FROM sensor_events"),
            "voice_messages": cnt("SELECT COUNT(*) AS n FROM voice_messages"),
            "telegram_sent": cnt("SELECT COUNT(*) AS n FROM telegram_logs WHERE ok = 1"),
        }


def get_full_history_state() -> dict[str, Any]:
    init_db()
    with db_connection() as conn:
        comms = [dict(r) for r in conn.execute("SELECT * FROM communication_events ORDER BY id DESC LIMIT 120").fetchall()]
        cals = [dict(r) for r in conn.execute("SELECT * FROM calibration_history ORDER BY id DESC LIMIT 30").fetchall()]
        sens = [dict(r) for r in conn.execute("SELECT * FROM sensor_events ORDER BY id DESC LIMIT 150").fetchall()]
        vmsgs = [dict(r) for r in conn.execute("SELECT * FROM voice_messages ORDER BY id DESC LIMIT 80").fetchall()]
        tlogs = [dict(r) for r in conn.execute("SELECT * FROM telegram_logs ORDER BY id DESC LIMIT 40").fetchall()]
    for c in cals:
        try:
            c["per_point_errors"] = json.loads(c.get("per_point_errors_json") or "[]")
        except Exception:
            c["per_point_errors"] = []
    return {
        "stats": get_stats(),
        "communications": comms,
        "calibrations": cals,
        "sensor_events": sens,
        "voice_messages": list(reversed(vmsgs)),
        "telegram_logs": tlogs,
    }


def build_voice_context(max_chars: int = 3200) -> str:
    st = get_full_history_state()
    lines = [
        "PATIENT COMMUNICATION & SAFETY MEMORY:",
        f"- Total spoken AAC selections: {st['stats']['communications']} (Emergencies: {st['stats']['emergencies']})",
    ]
    if st["communications"]:
        lines.append("Recent patient AAC requests:")
        for c in st["communications"][:8]:
            lines.append(f"  * [{c['created_at'][-8:]}] {c['item_en']} -> \"{c['spoken_text']}\"")
    if st["sensor_events"]:
        lines.append("Recent safety/biometric alerts:")
        for s in st["sensor_events"][:5]:
            lines.append(f"  * [{s['created_at'][-8:]}] {s['state_name']} (Gyro={s['gyro_rms_dps']} dps, BPM={s['bpm']})")
    return "\n".join(lines)[:max_chars]
