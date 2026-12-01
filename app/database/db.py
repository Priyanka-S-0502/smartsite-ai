from __future__ import annotations
import sqlite3
from pathlib import Path
from typing import Any
from datetime import datetime, timezone
from app.config import BASE_DIR


DEFAULT_DB_PATH = BASE_DIR / "smartsite.db"


class DatabaseManager:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.init_db()

    def get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init_db(self) -> None:
        with self.get_connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cameras (
                    camera_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    location TEXT NOT NULL,
                    source_uri TEXT NOT NULL,
                    status TEXT DEFAULT 'ACTIVE',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    track_id INTEGER,
                    incident_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    explanation TEXT,
                    recommended_action TEXT,
                    evidence_image_path TEXT,
                    review_status TEXT DEFAULT 'PENDING',
                    human_verification_result TEXT DEFAULT 'UNREVIEWED'
                );
                CREATE TABLE IF NOT EXISTS detection_records (
                    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    workers_count INTEGER NOT NULL,
                    compliant_count INTEGER NOT NULL,
                    violation_count INTEGER NOT NULL,
                    fps REAL DEFAULT 0.0
                );
                """
            )
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "INSERT OR IGNORE INTO cameras (camera_id, name, location, source_uri, status, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                ("CAM-01", "North Gate & Crane Perimeter", "Sector A", "0", "ACTIVE", now),
            )

    def list_cameras(self) -> list[dict[str, Any]]:
        with self.get_connection() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM cameras ORDER BY camera_id").fetchall()]

    def upsert_camera(self, camera_id: str, name: str, location: str, source_uri: str, status: str = "ACTIVE") -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO cameras (camera_id, name, location, source_uri, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(camera_id) DO UPDATE SET
                    name=excluded.name, location=excluded.location, source_uri=excluded.source_uri, status=excluded.status
                """,
                (camera_id, name, location, source_uri, status, now),
            )
        return {"camera_id": camera_id, "name": name, "location": location, "source_uri": source_uri, "status": status}

    def create_incident(self, camera_id: str, track_id: int | None, incident_type: str, confidence: float, risk_level: str, explanation: str = "", recommended_action: str = "", evidence_image_path: str = "", timestamp: str | None = None) -> int:
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO incidents (camera_id, track_id, incident_type, timestamp, confidence, risk_level, explanation, recommended_action, evidence_image_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (camera_id, track_id, incident_type, ts, confidence, risk_level, explanation, recommended_action, evidence_image_path),
            )
            return int(cur.lastrowid)

    def get_incidents(self, risk_level: str | None = None, review_status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        query = "SELECT * FROM incidents WHERE 1=1"
        params: list[Any] = []
        if risk_level:
            query += " AND risk_level = ?"
            params.append(risk_level)
        if review_status:
            query += " AND review_status = ?"
            params.append(review_status)
        query += " ORDER BY incident_id DESC LIMIT ?"
        params.append(limit)
        with self.get_connection() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def update_incident_review(self, incident_id: int, review_status: str, human_verification_result: str) -> bool:
        with self.get_connection() as conn:
            cur = conn.execute(
                "UPDATE incidents SET review_status = ?, human_verification_result = ? WHERE incident_id = ?",
                (review_status, human_verification_result, incident_id),
            )
            return cur.rowcount > 0

    def log_detection_frame(self, camera_id: str, workers_count: int, compliant_count: int, violation_count: int, fps: float) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            conn.execute(
                "INSERT INTO detection_records (camera_id, timestamp, workers_count, compliant_count, violation_count, fps) VALUES (?, ?, ?, ?, ?, ?)",
                (camera_id, now, workers_count, compliant_count, violation_count, round(fps, 2)),
            )

    def get_analytics_summary(self) -> dict[str, Any]:
        with self.get_connection() as conn:
            total_incidents = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
            ppe_violations = conn.execute("SELECT COUNT(*) FROM incidents WHERE incident_type = 'PPE_VIOLATION'").fetchone()[0]
            high_priority = conn.execute("SELECT COUNT(*) FROM incidents WHERE risk_level IN ('HIGH', 'CRITICAL')").fetchone()[0]
            possible_falls = conn.execute("SELECT COUNT(*) FROM incidents WHERE incident_type = 'POSSIBLE_FALL'").fetchone()[0]
            pending_reviews = conn.execute("SELECT COUNT(*) FROM incidents WHERE review_status = 'PENDING'").fetchone()[0]
            total_workers_logged = conn.execute("SELECT COALESCE(SUM(workers_count), 0) FROM detection_records").fetchone()[0]
            by_type = dict(conn.execute("SELECT incident_type, COUNT(*) FROM incidents GROUP BY incident_type").fetchall())
            by_severity = dict(conn.execute("SELECT risk_level, COUNT(*) FROM incidents GROUP BY risk_level").fetchall())
            by_camera = dict(conn.execute("SELECT camera_id, COUNT(*) FROM incidents GROUP BY camera_id").fetchall())
        return {
            "total_workers_logged": total_workers_logged,
            "total_incidents": total_incidents,
            "ppe_violations": ppe_violations,
            "high_priority_incidents": high_priority,
            "possible_falls": possible_falls,
            "pending_reviews": pending_reviews,
            "by_type": by_type,
            "by_severity": by_severity,
            "by_camera": by_camera,
        }
