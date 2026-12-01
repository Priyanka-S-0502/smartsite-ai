from __future__ import annotations
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from app.config import settings
from app.monitoring.risk_engine import AssessedIncident

try:
    import winsound
except ImportError:
    winsound = None


@dataclass
class DispatchedAlert:
    """Record of an alert that passed cooldown deduplication and saved evidence."""
    alert_id: str
    incident: AssessedIncident
    evidence_path: str


class AlertManager:
    """Deduplicates repeated incidents via cooldowns, saves evidence frames, and triggers alerts."""

    def __init__(self, cooldown_seconds: int = settings.ALERT_COOLDOWN_SECONDS, enable_sound: bool = True):
        self.cooldown_seconds = cooldown_seconds
        self.enable_sound = enable_sound
        # Tracks last alert time per (camera_id, track_id, incident_type)
        self._last_alert_time: dict[tuple[str, int | None, str], float] = {}
        self.alert_history: list[DispatchedAlert] = []

    def _play_alert_tone(self, risk_level: str) -> None:
        """Plays a non-blocking subtle system tone on Windows for HIGH/CRITICAL incidents."""
        if not self.enable_sound or winsound is None:
            return
        try:
            if risk_level in ("HIGH", "CRITICAL"):
                winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        except Exception:
            pass

    def _save_evidence_image(self, annotated_frame: np.ndarray, incident: AssessedIncident) -> Path:
        """Saves a timestamped evidence snapshot to the protected evidence/ directory."""
        ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        tid = incident.track_id if incident.track_id is not None else "unknown"
        filename = f"{incident.camera_id}_{incident.incident_type}_W{tid}_{ts_slug}.jpg"
        filepath = settings.EVIDENCE_DIR / filename
        cv2.imwrite(str(filepath), annotated_frame)
        return filepath

    def process_incidents(
        self,
        incidents: list[AssessedIncident],
        annotated_frame: np.ndarray,
    ) -> list[DispatchedAlert]:
        """Filters out cooldown duplicates, saves evidence snapshots, and logs active alerts."""
        now = time.time()
        dispatched: list[DispatchedAlert] = []

        for inc in incidents:
            # Skip LOW informational items from triggering loud/stored alerts unless needed
            if inc.risk_level == "LOW":
                continue

            dedup_key = (inc.camera_id, inc.track_id, inc.incident_type)
            last_time = self._last_alert_time.get(dedup_key, 0.0)

            if (now - last_time) < self.cooldown_seconds:
                continue

            self._last_alert_time[dedup_key] = now
            evidence_file = self._save_evidence_image(annotated_frame, inc)
            self._play_alert_tone(inc.risk_level)

            alert = DispatchedAlert(
                alert_id=f"ALT-{int(now * 1000)}",
                incident=inc,
                evidence_path=str(evidence_file),
            )
            self.alert_history.append(alert)
            dispatched.append(alert)

            print(
                f"[{inc.risk_level}] {inc.incident_type} | Cam: {inc.camera_id} | "
                f"Worker #{inc.track_id} -> {inc.explanation}\n"
                f"   Action: {inc.recommended_action}\n"
                f"   Evidence saved: {evidence_file.name}"
            )

        return dispatched


def run_risk_alert_demo(source: int | str = 0, max_frames: int = 80) -> None:
    """Runs live detection + zone monitoring + risk classification + alert deduplication."""
    from app.detection.tracker import WorkerPPETracker
    from app.monitoring.zone_monitor import ZoneMonitor
    from app.detection.video_stream import VideoStreamHandler

    tracker = WorkerPPETracker()
    zone_monitor = ZoneMonitor()
    risk_engine = RiskEngine()
    alert_manager = AlertManager(cooldown_seconds=10, enable_sound=True)

    stream = VideoStreamHandler(source=source, target_width=800)
    if not stream.open():
        print(f"ERROR: Cannot open video source: {source}")
        return

    print("Phase 8 RiskEngine & AlertManager running (auto-stops after 80 frames or press 'q').")
    frames_run = 0
    try:
        while frames_run < max_frames:
            ret, frame = stream.read_frame()
            if not ret or frame is None:
                break

            workers, _ = tracker.process_frame(frame)
            zone_events = zone_monitor.evaluate(workers)

            output = zone_monitor.draw_zones(frame, zone_events)
            output = tracker.draw_tracked_workers(output, workers)
            output = stream.draw_hud(output, source_label="RISK-ALERT")

            incidents = risk_engine.evaluate_frame("CAM-01", workers, zone_events)
            alert_manager.process_incidents(incidents, output)

            cv2.imshow("SmartSite AI - Phase 8: Risk & Alerts", output)
            frames_run += 1
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        stream.release()
        cv2.destroyAllWindows()
        print(f"\nDemo finished. Total unique alerts dispatched: {len(alert_manager.alert_history)}")


if __name__ == "__main__":
    run_risk_alert_demo(source=0, max_frames=80)
