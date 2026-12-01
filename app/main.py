from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np
from app.config import settings
from app.detection.tracker import WorkerPPETracker, TrackedWorkerStatus
from app.monitoring.zone_monitor import ZoneMonitor, ZoneEvent
from app.monitoring.near_miss import NearMissDetector, NearMissEvent
from app.monitoring.fall_monitor import FallMonitor, FallEvent
from app.monitoring.risk_engine import RiskEngine, AssessedIncident
from app.alerts.notification import AlertManager, DispatchedAlert
from app.database.db import DatabaseManager


@dataclass
class FrameAnalysisResult:
    """Complete output of running SmartSitePipeline on a single video frame."""
    annotated_frame: np.ndarray
    workers: list[TrackedWorkerStatus]
    zone_events: list[ZoneEvent]
    near_miss_events: list[NearMissEvent]
    fall_events: list[FallEvent]
    incidents: list[AssessedIncident]
    dispatched_alerts: list[DispatchedAlert]


class SmartSitePipeline:
    """Unified real-time construction safety monitoring pipeline."""

    def __init__(
        self,
        camera_id: str = "CAM-01",
        conf_threshold: float = settings.DEFAULT_CONFIDENCE_THRESHOLD,
        cooldown_seconds: int = settings.ALERT_COOLDOWN_SECONDS,
        enable_sound: bool = False,
        enable_pose: bool = False,
    ):
        self.camera_id = camera_id
        self.tracker = WorkerPPETracker(conf_threshold=conf_threshold)
        self.zone_monitor = ZoneMonitor()
        self.near_miss_detector = NearMissDetector()
        self.fall_monitor = FallMonitor()
        if enable_pose:
            self.fall_monitor.enable_pose_model()

        self.risk_engine = RiskEngine()
        self.alert_manager = AlertManager(cooldown_seconds=cooldown_seconds, enable_sound=enable_sound)
        self.db = DatabaseManager()
        self._frame_counter = 0

    def process_frame(self, frame: np.ndarray, fps: float = 0.0) -> FrameAnalysisResult:
        """Executes detection, tracking, spatial checks, risk classification, alerting, and DB persistence."""
        self._frame_counter += 1
        frame_h, frame_w = frame.shape[:2]

        # 1. Worker Tracking + PPE Association
        workers, all_detections = self.tracker.process_frame(frame)

        # 2. Restricted-Zone Monitoring
        zone_events = self.zone_monitor.evaluate(workers)

        # 3. Machinery Near-Miss Proximity
        near_miss_events = self.near_miss_detector.evaluate(workers, all_detections, (frame_h, frame_w))

        # 4. Temporal Fall Detection
        fall_events = self.fall_monitor.evaluate(frame, workers)

        # 5. Annotate Visual Overlays
        annotated = self.zone_monitor.draw_zones(frame, zone_events)
        annotated = self.near_miss_detector.draw_near_misses(annotated, workers, all_detections, near_miss_events)
        annotated = self.tracker.draw_tracked_workers(annotated, workers)

        for f_ev in fall_events:
            cv2.putText(
                annotated,
                f"CRITICAL: POSSIBLE FALL (Worker #{f_ev.track_id}, {f_ev.ground_dwell_seconds}s)",
                (15, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 0, 255),
                2,
            )

        # 6. Risk Analysis & Alert Deduplication
        incidents = self.risk_engine.evaluate_frame(
            camera_id=self.camera_id,
            workers=workers,
            zone_events=zone_events,
            near_miss_events=near_miss_events,
            fall_events=fall_events,
        )
        dispatched = self.alert_manager.process_incidents(incidents, annotated)

        # 7. Persist Dispatched Incidents to SQLite
        for alert in dispatched:
            inc = alert.incident
            self.db.create_incident(
                camera_id=inc.camera_id,
                track_id=inc.track_id,
                incident_type=inc.incident_type,
                confidence=inc.confidence,
                risk_level=inc.risk_level,
                explanation=inc.explanation,
                recommended_action=inc.recommended_action,
                evidence_image_path=alert.evidence_path,
                timestamp=inc.timestamp,
            )

        # Log periodic telemetry every 15 frames
        if self._frame_counter % 15 == 0:
            compliant = sum(1 for w in workers if w.compliance_status == "COMPLIANT")
            violations = sum(1 for w in workers if w.compliance_status == "NON-COMPLIANT")
            self.db.log_detection_frame(self.camera_id, len(workers), compliant, violations, fps)

        return FrameAnalysisResult(
            annotated_frame=annotated,
            workers=workers,
            zone_events=zone_events,
            near_miss_events=near_miss_events,
            fall_events=fall_events,
            incidents=incidents,
            dispatched_alerts=dispatched,
        )
