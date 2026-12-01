from __future__ import annotations
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
import cv2
import numpy as np
from app.config import BASE_DIR
from app.detection.tracker import TrackedWorkerStatus, WorkerPPETracker
from app.detection.video_stream import VideoStreamHandler


DEFAULT_ZONES_CONFIG = BASE_DIR / "app" / "monitoring" / "zones_config.json"


@dataclass
class SafetyZone:
    """Represents a configurable polygon safety/restricted zone."""
    zone_id: str
    name: str
    polygon: list[list[int]]               # List of [x, y] pixel coordinates
    risk_level: str = "HIGH"               # LOW | MEDIUM | HIGH | CRITICAL
    allow_authorized_only: bool = True     # If False, nobody is permitted inside
    require_full_ppe: bool = True          # Authorized workers must be PPE COMPLIANT
    allowed_track_ids: list[int] = field(default_factory=list)


@dataclass
class ZoneEvent:
    """Represents a worker's status inside a configured safety zone."""
    zone_id: str
    zone_name: str
    risk_level: str
    track_id: int
    is_authorized: bool
    dwell_seconds: float
    reason: str


class ZoneMonitor:
    """Evaluates worker positions against configured polygon zones and authorization rules."""

    def __init__(self, config_path: Path = DEFAULT_ZONES_CONFIG):
        self.config_path = Path(config_path)
        self.zones: list[SafetyZone] = []
        # Tracks when each (zone_id, track_id) entered: {(zone_id, track_id): entry_timestamp}
        self._entry_times: dict[tuple[str, int], float] = {}

        if self.config_path.exists():
            self.load_zones()
        else:
            self._create_default_demo_zone()

    def _create_default_demo_zone(self) -> None:
        """Creates a default restricted zone polygon on the right half of an 800x600 frame."""
        default_zone = SafetyZone(
            zone_id="ZONE-01",
            name="Restricted Machinery Perimeter",
            polygon=[[420, 120], [780, 120], [780, 560], [420, 560]],
            risk_level="HIGH",
            allow_authorized_only=True,
            require_full_ppe=True,
            allowed_track_ids=[],
        )
        self.zones = [default_zone]
        self.save_zones()

    def save_zones(self) -> None:
        """Persists configured zones to JSON."""
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(z) for z in self.zones]
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def load_zones(self) -> None:
        """Loads configured zones from JSON."""
        with open(self.config_path, "r", encoding="utf-8") as f:
            raw_list = json.load(f)
        self.zones = [SafetyZone(**item) for item in raw_list]

    def add_or_update_zone(self, zone: SafetyZone) -> None:
        """Adds a new zone or replaces an existing zone with the same zone_id."""
        self.zones = [z for z in self.zones if z.zone_id != zone.zone_id]
        self.zones.append(zone)
        self.save_zones()

    def _check_authorization(self, zone: SafetyZone, worker: TrackedWorkerStatus) -> tuple[bool, str]:
        """Determines whether a worker inside a zone is authorized or unauthorized."""
        if worker.track_id in zone.allowed_track_ids:
            return True, f"Worker #{worker.track_id} is explicitly whitelisted for {zone.name}"

        if not zone.allow_authorized_only:
            return False, f"No personnel permitted inside {zone.name}"

        if zone.require_full_ppe:
            if worker.compliance_status == "COMPLIANT":
                return True, f"Authorized entry: Worker #{worker.track_id} has verified full PPE"
            return (
                False,
                f"Unauthorized entry into {zone.name}: Worker #{worker.track_id} PPE status is {worker.compliance_status}",
            )

        return True, f"Authorized entry into {zone.name}"

    def evaluate(self, workers: list[TrackedWorkerStatus]) -> list[ZoneEvent]:
        """Checks all tracked workers against all configured polygon zones."""
        now = time.time()
        active_keys: set[tuple[str, int]] = set()
        events: list[ZoneEvent] = []

        for zone in self.zones:
            if len(zone.polygon) < 3:
                continue
            poly_np = np.array(zone.polygon, dtype=np.int32)

            for worker in workers:
                fx, fy = worker.foot_point
                # pointPolygonTest returns >= 0 if point is inside or on the polygon boundary
                inside = cv2.pointPolygonTest(poly_np, (float(fx), float(fy)), False) >= 0

                if inside:
                    key = (zone.zone_id, worker.track_id)
                    active_keys.add(key)
                    if key not in self._entry_times:
                        self._entry_times[key] = now
                    dwell = round(now - self._entry_times[key], 1)

                    is_auth, reason = self._check_authorization(zone, worker)
                    events.append(
                        ZoneEvent(
                            zone_id=zone.zone_id,
                            zone_name=zone.name,
                            risk_level=zone.risk_level,
                            track_id=worker.track_id,
                            is_authorized=is_auth,
                            dwell_seconds=dwell,
                            reason=reason,
                        )
                    )

        # Clean up entry timers for workers who exited zones
        stale_keys = [k for k in self._entry_times if k not in active_keys]
        for k in stale_keys:
            del self._entry_times[k]

        return events

    def draw_zones(self, frame: np.ndarray, zone_events: list[ZoneEvent]) -> np.ndarray:
        """Renders semi-transparent polygon overlays and intrusion warnings onto the frame."""
        overlay = frame.copy()
        output = frame.copy()

        breached_zone_ids = {e.zone_id for e in zone_events if not e.is_authorized}

        for zone in self.zones:
            if len(zone.polygon) < 3:
                continue
            pts = np.array(zone.polygon, dtype=np.int32)
            is_breached = zone.zone_id in breached_zone_ids
            color = (0, 0, 255) if is_breached else (255, 160, 0)

            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(output, [pts], isClosed=True, color=color, thickness=2)

            label_pos = (zone.polygon[0][0] + 6, max(zone.polygon[0][1] + 22, 22))
            status_txt = "INTRUSION ALERT!" if is_breached else "MONITORED ZONE"
            cv2.putText(
                output,
                f"{zone.name} [{status_txt}]",
                label_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                2,
            )

        # Blend translucent fill (alpha = 0.22)
        cv2.addWeighted(overlay, 0.22, output, 0.78, 0, output)

        # Display active unauthorized zone alerts banner
        y_offset = 65
        for ev in zone_events:
            if not ev.is_authorized:
                cv2.putText(
                    output,
                    f"ALERT: {ev.reason} ({ev.dwell_seconds}s)",
                    (15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (0, 0, 255),
                    2,
                )
                y_offset += 24

        return output


def run_zone_demo(source: int | str = 0) -> None:
    """Live demo combining worker tracking, PPE check, and restricted zone intrusion."""
    tracker = WorkerPPETracker()
    zone_monitor = ZoneMonitor()
    stream = VideoStreamHandler(source=source, target_width=800)

    if not stream.open():
        print(f"ERROR: Could not open video source: {source}")
        return

    print("Phase 7 ZoneMonitor running.")
    print("Move to the RIGHT side of the camera frame to enter 'Restricted Machinery Perimeter'. Press 'q' to quit.")
    try:
        while True:
            ret, frame = stream.read_frame()
            if not ret or frame is None:
                break

            workers, _ = tracker.process_frame(frame)
            zone_events = zone_monitor.evaluate(workers)

            output = zone_monitor.draw_zones(frame, zone_events)
            output = tracker.draw_tracked_workers(output, workers)
            output = stream.draw_hud(output, source_label="ZONE-MON")

            cv2.imshow("SmartSite AI - Phase 7: Restricted Zone Monitoring", output)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        stream.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_zone_demo(source=0)
