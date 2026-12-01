from __future__ import annotations
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from app.config import settings
from app.detection.tracker import TrackedWorkerStatus


@dataclass
class FallEvent:
    """Represents a multi-frame verified possible fall requiring human verification."""
    track_id: int
    ground_dwell_seconds: float
    aspect_ratio: float
    confidence: float
    explanation: str


class FallMonitor:
    """
    Temporal human-pose and posture analyzer for fall detection.
    Never classifies a fall from a single frame: requires both (1) horizontal body orientation
    (via pose keypoints or bounding-box aspect ratio) AND (2) sustained ground-level dwell time.
    """

    def __init__(
        self,
        pose_model_path: Path | str | None = None,
        ground_dwell_threshold_sec: float = 2.5,
        horizontal_aspect_threshold: float = 1.25,
    ):
        self.ground_dwell_threshold_sec = ground_dwell_threshold_sec
        self.horizontal_aspect_threshold = horizontal_aspect_threshold

        # Load lightweight YOLOv8n-pose if available (or download on demand when enabled)
        default_pose = settings.MODELS_PRETRAINED_DIR / "yolov8n-pose.pt"
        target_path = Path(pose_model_path) if pose_model_path else default_pose
        self.pose_model: YOLO | None = None
        if target_path.exists():
            self.pose_model = YOLO(str(target_path))

        # Per-worker temporal history: {track_id: deque of (timestamp, aspect_ratio, center_y)}
        self._history: dict[int, deque[tuple[float, float, float]]] = {}
        # {track_id: timestamp_when_horizontal_posture_started}
        self._horizontal_start: dict[int, float] = {}

    def enable_pose_model(self) -> None:
        """Loads/downloads yolov8n-pose.pt when pose keypoint estimation is toggled on."""
        if self.pose_model is not None:
            return
        default_pose = settings.MODELS_PRETRAINED_DIR / "yolov8n-pose.pt"
        self.pose_model = YOLO("yolov8n-pose.pt")
        downloaded = Path("yolov8n-pose.pt")
        if downloaded.exists() and not default_pose.exists():
            downloaded.replace(default_pose)

    def _check_pose_horizontal(self, frame: np.ndarray) -> list[tuple[tuple[int, int, int, int], float]]:
        """Uses pose keypoints (shoulder-to-hip angle) when pose model is active."""
        if self.pose_model is None:
            return []
        results = self.pose_model.predict(source=frame, conf=0.45, imgsz=416, verbose=False)
        pose_angles: list[tuple[tuple[int, int, int, int], float]] = []
        if not results or results[0].boxes is None or results[0].keypoints is None:
            return pose_angles

        boxes = results[0].boxes.xyxy.cpu().numpy()
        kpts = results[0].keypoints.xy.cpu().numpy()

        for box, kp in zip(boxes, kpts):
            x1, y1, x2, y2 = map(int, box.tolist())
            # COCO Keypoints: 5,6 = shoulders; 11,12 = hips
            if len(kp) >= 13 and kp[5][0] > 0 and kp[11][0] > 0:
                shoulder_mid = (kp[5] + kp[6]) / 2.0
                hip_mid = (kp[11] + kp[12]) / 2.0
                dx = abs(float(shoulder_mid[0] - hip_mid[0]))
                dy = abs(float(shoulder_mid[1] - hip_mid[1]))
                # Angle from vertical: 0 deg = standing upright, ~90 deg = lying flat
                angle_from_vertical = float(np.degrees(np.arctan2(dx, max(dy, 1e-5))))
                pose_angles.append(((x1, y1, x2, y2), angle_from_vertical))
        return pose_angles

    def evaluate(self, frame: np.ndarray, workers: list[TrackedWorkerStatus]) -> list[FallEvent]:
        """Evaluates temporal posture trajectory across frames to detect possible falls."""
        now = time.time()
        active_ids: set[int] = set()
        fall_events: list[FallEvent] = []
        pose_data = self._check_pose_horizontal(frame)

        for w in workers:
            active_ids.add(w.track_id)
            x1, y1, x2, y2 = w.bbox
            box_w = max(1, x2 - x1)
            box_h = max(1, y2 - y1)
            aspect_ratio = box_w / float(box_h)
            center_y = (y1 + y2) / 2.0

            if w.track_id not in self._history:
                self._history[w.track_id] = deque(maxlen=30)
            self._history[w.track_id].append((now, aspect_ratio, center_y))

            # Check if pose angle > 55 deg from vertical OR bounding box width > 1.25 * height
            pose_horizontal = any(
                angle >= 55.0
                for p_box, angle in pose_data
                if abs(p_box[0] - x1) < 40 and abs(p_box[1] - y1) < 40
            )
            is_horizontal = pose_horizontal or (aspect_ratio >= self.horizontal_aspect_threshold)

            if is_horizontal:
                if w.track_id not in self._horizontal_start:
                    self._horizontal_start[w.track_id] = now
                dwell = round(now - self._horizontal_start[w.track_id], 1)

                # Only alert if horizontal posture persists beyond threshold (not a 1-frame crouch)
                if dwell >= self.ground_dwell_threshold_sec:
                    fall_events.append(
                        FallEvent(
                            track_id=w.track_id,
                            ground_dwell_seconds=dwell,
                            aspect_ratio=round(aspect_ratio, 2),
                            confidence=round(w.worker_conf, 3),
                            explanation=(
                                f"Possible fall detected for Worker #{w.track_id}: horizontal orientation "
                                f"(W/H={aspect_ratio:.2f}) sustained for {dwell:.1f}s. Immediate human verification required."
                            ),
                        )
                    )
            else:
                self._horizontal_start.pop(w.track_id, None)

        # Clean up exited tracks
        for tid in [k for k in self._history if k not in active_ids]:
            self._history.pop(tid, None)
            self._horizontal_start.pop(tid, None)

        return fall_events
