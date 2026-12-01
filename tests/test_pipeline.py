from __future__ import annotations
from pathlib import Path
from app.detection.tracker import TrackedWorkerStatus
from app.monitoring.zone_monitor import ZoneMonitor, SafetyZone
from app.monitoring.risk_engine import RiskEngine
from app.database.db import DatabaseManager


def test_zone_intrusion_and_ppe_authorization(tmp_path: Path) -> None:
    zm = ZoneMonitor(config_path=tmp_path / "zones.json")
    zm.add_or_update_zone(
        SafetyZone(
            zone_id="Z1",
            name="Test Crane Zone",
            polygon=[[100, 100], [300, 100], [300, 300], [100, 300]],
            risk_level="HIGH",
            allow_authorized_only=True,
            require_full_ppe=True,
            allowed_track_ids=[99],
        )
    )

    # Worker 1 inside zone WITHOUT PPE -> Unauthorized
    w_unauth = TrackedWorkerStatus(track_id=1, bbox=(150, 100, 250, 250), worker_conf=0.9, compliance_status="NON-COMPLIANT")
    # Worker 2 inside zone WITH full PPE -> Authorized
    w_auth = TrackedWorkerStatus(track_id=2, bbox=(150, 100, 250, 250), worker_conf=0.9, compliance_status="COMPLIANT")
    # Worker 3 outside zone -> No event
    w_out = TrackedWorkerStatus(track_id=3, bbox=(10, 10, 80, 90), worker_conf=0.9, compliance_status="NON-COMPLIANT")

    events = zm.evaluate([w_unauth, w_auth, w_out])
    assert len(events) == 2
    ev_map = {e.track_id: e for e in events}
    assert ev_map[1].is_authorized is False
    assert ev_map[2].is_authorized is True


def test_risk_engine_classifications() -> None:
    re = RiskEngine()
    w = TrackedWorkerStatus(
        track_id=5,
        bbox=(50, 50, 150, 300),
        worker_conf=0.88,
        helmet_status="VIOLATION",
        vest_status="COMPLIANT",
        compliance_status="NON-COMPLIANT",
        evidence_notes=["No helmet"],
    )
    incidents = re.evaluate_frame("CAM-01", [w], [])
    assert len(incidents) == 1
    assert incidents[0].risk_level == "MEDIUM"
    assert incidents[0].incident_type == "PPE_VIOLATION"


def test_database_crud_and_review(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "test_smartsite.db")
    inc_id = db.create_incident(
        camera_id="CAM-01",
        track_id=7,
        incident_type="RESTRICTED_ZONE_ENTRY",
        confidence=0.91,
        risk_level="HIGH",
        explanation="Entered crane swing area",
    )
    assert inc_id >= 1
    updated = db.update_incident_review(inc_id, "VERIFIED", "Confirmed by site supervisor")
    assert updated is True
    rows = db.get_incidents(review_status="VERIFIED")
    assert len(rows) == 1
    assert rows[0]["human_verification_result"] == "Confirmed by site supervisor"
