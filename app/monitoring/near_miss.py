from __future__ import annotations
import math
import time
from dataclasses import dataclass
import cv2
import numpy as np
from app.detection.worker_detector import Detection
from app.detection.tracker import TrackedWorkerStatus


@dataclass
class NearMissEvent:
    """Represents a potentially hazardous proximity event between a worker and machinery."""
    track_id: int
    machinery_type: str
    pixel_distance: float
    normalized_distance: float   # Distance divided by frame diagonal (0.0 to 1.0)
    duration_seconds: float
    risk_level: str              # HIGH | CRITICAL
    explanation: str


class NearMissDetector:
    """
    Monitors image-space proximity and dwell duration between tracked workers and machinery.

    Engineering Disclaimer:
    2D pixel/image-space distance is NOT equal to real-world physical distance in meters due to
    camera perspective foreshortening. For metric distance enforcement, apply planar homography
    calibration (cv2.getPerspectiveTransform) using known ground-plane reference markers.
    """

    MACHINERY_KEYWORDS = ("machinery", "excavator", "wheel loader", "dump truck", "vehicle", "truck")

    def __init__(
        self,
        normalized_dist_threshold: float = 0.16,
        min_duration_seconds: float = 1.5,
    ):
        self.normalized_dist_threshold = normalized_dist_threshold
        self.min_duration_seconds = min_duration_seconds
        # {(track_id, machine_idx): first_close_timestamp}
        self._proximity_timers: dict[tuple[int, int], float] = {}

    @staticmethod
    def _box_edge_distance(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
        """Computes shortest Euclidean distance in pixels between two axis-aligned boxes (0 if overlapping)."""
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        dx = max(bx1 - ax2, ax1 - bx2, 0)
        dy = max(by1 - ay2, ay1 - by2, 0)
        return math.hypot(dx, dy)

    def evaluate(
        self,
        workers: list[TrackedWorkerStatus],
        all_detections: list[Detection],
        frame_shape: tuple[int, int],
    ) -> list[NearMissEvent]:
        """Evaluates proximity and duration between every tracked worker and detected machinery."""
        frame_h, frame_w = frame_shape
        frame_diag = max(1.0, math.hypot(frame_w, frame_h))
        now = time.time()

        machinery_list = [
            d for d in all_detections
            if any(k in d.class_name.lower() for k in self.MACHINERY_KEYWORDS)
        ]

        active_pairs: set[tuple[int, int]] = set()
        events: list[NearMissEvent] = []

        for w in workers:
            for m_idx, machine in enumerate(machinery_list):
                px_dist = self._box_edge_distance(w.bbox, machine.bbox)
                norm_dist = px_dist / frame_diag

                if norm_dist <= self.normalized_dist_threshold:
                    pair_key = (w.track_id, m_idx)
                    active_pairs.add(pair_key)
                    if pair_key not in self._proximity_timers:
                        self._proximity_timers[pair_key] = now

                    duration = round(now - self._proximity_timers[pair_key], 1)
                    if duration >= self.min_duration_seconds:
                        level = "CRITICAL" if norm_dist <= (self.normalized_dist_threshold * 0.5) else "HIGH"
                        events.append(
                            NearMissEvent(
                                track_id=w.track_id,
                                machinery_type=machine.class_name,
                                pixel_distance=round(px_dist, 1),
                                normalized_distance=round(norm_dist, 3),
                                duration_seconds=duration,
                                risk_level=level,
                                explanation=(
                                    f"Worker #{w.track_id} within {norm_dist:.2f} normalized frame distance "
                                    f"({px_dist:.0f}px) of {machine.class_name} for {duration:.1f}s "
                                    "(image-space estimate; verify physical clearance)."
                                ),
                            )
                        )

        # Remove expired timers
        for key in [k for k in self._proximity_timers if k not in active_pairs]:
            del self._proximity_timers[key]

        return events

    def draw_near_misses(
        self,
        frame: np.ndarray,
        workers: list[TrackedWorkerStatus],
        all_detections: list[Detection],
        events: list[NearMissEvent],
    ) -> np.ndarray:
        """Draws machinery boxes and proximity warning lines for active near-miss events."""
        annotated = frame.copy()
        worker_map = {w.track_id: w for w in workers}
        machinery_list = [
            d for d in all_detections
            if any(k in d.class_name.lower() for k in self.MACHINERY_KEYWORDS)
        ]

        for m in machinery_list:
            x1, y1, x2, y2 = m.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 255), 2)
            cv2.putText(
                annotated,
                f"Machinery: {m.class_name}",
                (x1, max(y1 - 6, 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 0, 255),
                2,
            )

        for ev in events:
            w = worker_map.get(ev.track_id)
            if w and machinery_list:
                w_center = ((w.bbox[0] + w.bbox[2]) // 2, (w.bbox[1] + w.bbox[3]) // 2)
                m_center = machinery_list[0].center
                cv2.line(annotated, w_center, m_center, (0, 0, 255), 3)
                cv2.putText(
                    annotated,
                    f"NEAR-MISS: Worker #{ev.track_id} & {ev.machinery_type} ({ev.duration_seconds}s)",
                    (15, annotated.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                )

        return annotated
