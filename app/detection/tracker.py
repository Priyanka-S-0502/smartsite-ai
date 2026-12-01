from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from app.config import settings
from app.detection.worker_detector import Detection
from app.detection.ppe_detector import PPEDetector
from app.detection.video_stream import VideoStreamHandler


@dataclass
class TrackedWorkerStatus:
    """Complete per-worker safety state for a single frame."""
    track_id: int
    bbox: tuple[int, int, int, int]
    worker_conf: float
    helmet_status: str = "UNCLEAR"       # COMPLIANT | VIOLATION | UNCLEAR
    vest_status: str = "UNCLEAR"         # COMPLIANT | VIOLATION | UNCLEAR
    compliance_status: str = "REVIEW"    # COMPLIANT | NON-COMPLIANT | PARTIAL / UNCLEAR
    evidence_notes: list[str] = field(default_factory=list)

    @property
    def foot_point(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, y2)


def compute_overlap_ratio(inner_box: tuple[int, int, int, int], region_box: tuple[int, int, int, int]) -> float:
    """Returns the fraction of inner_box area that overlaps with region_box."""
    ix1 = max(inner_box[0], region_box[0])
    iy1 = max(inner_box[1], region_box[1])
    ix2 = min(inner_box[2], region_box[2])
    iy2 = min(inner_box[3], region_box[3])

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter_area = inter_w * inter_h

    inner_area = max(1, (inner_box[2] - inner_box[0]) * (inner_box[3] - inner_box[1]))
    return inter_area / inner_area


class WorkerPPETracker:
    """Tracks workers across frames with ByteTrack and associates PPE compliance."""

    PERSON_CLASS_ID = 0

    def __init__(
        self,
        worker_model_path: Path | str | None = None,
        ppe_model_path: Path | str | None = None,
        conf_threshold: float = 0.45,
        imgsz: int = 416,
    ):
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz

        default_worker_weights = settings.MODELS_PRETRAINED_DIR / "yolov8n.pt"
        w_path = Path(worker_model_path) if worker_model_path else default_worker_weights
        self.worker_model = YOLO(str(w_path) if w_path.exists() else "yolov8n.pt")

        self.ppe_detector = PPEDetector(
            model_path=ppe_model_path,
            conf_threshold=0.35,
            imgsz=imgsz,
        )

    def process_frame(self, frame: np.ndarray) -> tuple[list[TrackedWorkerStatus], list[Detection]]:
        """
        1. Tracks workers with persistent IDs via ByteTrack.
        2. Detects PPE & machinery in the frame.
        3. Associates PPE items to each tracked worker using anatomical regions & visibility checks.
        """
        frame_h, frame_w = frame.shape[:2]

        # Step 1: Persistent multi-object tracking (ByteTrack)
        track_results = self.worker_model.track(
            source=frame,
            conf=self.conf_threshold,
            classes=[self.PERSON_CLASS_ID],
            imgsz=self.imgsz,
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False,
        )

        # Step 2: Detect PPE & site objects
        ppe_detections = self.ppe_detector.detect(frame)

        tracked_workers: list[TrackedWorkerStatus] = []
        if not track_results or track_results[0].boxes is None:
            return tracked_workers, ppe_detections

        boxes = track_results[0].boxes
        for idx, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0].item())
            track_id = int(box.id[0].item()) if box.id is not None else (idx + 1)

            status = self._evaluate_worker_ppe(
                track_id=track_id,
                worker_bbox=(x1, y1, x2, y2),
                worker_conf=conf,
                ppe_detections=ppe_detections,
                frame_shape=(frame_h, frame_w),
            )
            tracked_workers.append(status)

        return tracked_workers, ppe_detections

    def _evaluate_worker_ppe(
        self,
        track_id: int,
        worker_bbox: tuple[int, int, int, int],
        worker_conf: float,
        ppe_detections: list[Detection],
        frame_shape: tuple[int, int],
    ) -> TrackedWorkerStatus:
        """Evaluates helmet and vest status only when sufficient visual evidence exists."""
        frame_h, frame_w = frame_shape
        wx1, wy1, wx2, wy2 = worker_bbox
        box_w = wx2 - wx1
        box_h = wy2 - wy1

        # Anatomical sub-regions inside the worker's bounding box
        head_region = (wx1, max(0, wy1 - int(0.10 * box_h)), wx2, wy1 + int(0.38 * box_h))
        torso_region = (wx1, wy1 + int(0.18 * box_h), wx2, wy1 + int(0.78 * box_h))

        # Visibility / occlusion checks
        head_cropped = wy1 <= 8
        torso_cropped = wy2 >= (frame_h - 8)
        sufficient_resolution = box_h >= 110 and box_w >= 40

        helmet_found = False
        no_helmet_found = False
        vest_found = False
        no_vest_found = False
        notes: list[str] = []

        for det in ppe_detections:
            name = det.class_name.lower()
            if name == "hardhat" and compute_overlap_ratio(det.bbox, head_region) >= 0.35:
                helmet_found = True
            elif name == "no-hardhat" and compute_overlap_ratio(det.bbox, head_region) >= 0.35:
                no_helmet_found = True
            elif name == "safety vest" and compute_overlap_ratio(det.bbox, torso_region) >= 0.35:
                vest_found = True
            elif name == "no-safety vest" and compute_overlap_ratio(det.bbox, torso_region) >= 0.35:
                no_vest_found = True

        # Resolve Helmet Status safely
        if helmet_found:
            helmet_status = "COMPLIANT"
        elif no_helmet_found:
            helmet_status = "VIOLATION"
            notes.append("Explicit NO-Hardhat detected on head region")
        elif head_cropped or not sufficient_resolution:
            helmet_status = "UNCLEAR"
            notes.append("Head region cropped or too distant for reliable helmet check")
        else:
            helmet_status = "VIOLATION"
            notes.append("Clear head visibility with no safety helmet detected")

        # Resolve Safety Vest Status safely
        if vest_found:
            vest_status = "COMPLIANT"
        elif no_vest_found:
            vest_status = "VIOLATION"
            notes.append("Explicit NO-Safety Vest detected on torso region")
        elif torso_cropped or not sufficient_resolution:
            vest_status = "UNCLEAR"
            notes.append("Torso cropped or too distant for reliable vest check")
        else:
            vest_status = "VIOLATION"
            notes.append("Clear torso visibility with no reflective vest detected")

        # Overall Worker Compliance
        if helmet_status == "VIOLATION" or vest_status == "VIOLATION":
            overall = "NON-COMPLIANT"
        elif helmet_status == "COMPLIANT" and vest_status == "COMPLIANT":
            overall = "COMPLIANT"
        else:
            overall = "UNCLEAR"

        return TrackedWorkerStatus(
            track_id=track_id,
            bbox=worker_bbox,
            worker_conf=worker_conf,
            helmet_status=helmet_status,
            vest_status=vest_status,
            compliance_status=overall,
            evidence_notes=notes,
        )

    def draw_tracked_workers(self, frame: np.ndarray, workers: list[TrackedWorkerStatus]) -> np.ndarray:
        """Draws worker ID, helmet/vest status badges, and color-coded bounding boxes."""
        annotated = frame.copy()

        for w in workers:
            x1, y1, x2, y2 = w.bbox
            if w.compliance_status == "NON-COMPLIANT":
                color = (0, 0, 255)      # Red
            elif w.compliance_status == "COMPLIANT":
                color = (0, 220, 0)      # Green
            else:
                color = (0, 200, 255)    # Yellow/Amber (Unclear/Occluded)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            header = f"Worker #{w.track_id} [{w.compliance_status}]"
            sub = f"Helmet: {w.helmet_status} | Vest: {w.vest_status}"

            cv2.rectangle(annotated, (x1, max(y1 - 42, 0)), (min(x1 + 310, annotated.shape[1]), y1), color, -1)
            cv2.putText(annotated, header, (x1 + 4, max(y1 - 24, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)
            cv2.putText(annotated, sub, (x1 + 4, max(y1 - 6, 28)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

        return annotated


def run_tracking_demo(source: int | str = 0) -> None:
    """Runs live tracking + PPE association demo. Press 'q' to quit."""
    tracker = WorkerPPETracker()
    stream = VideoStreamHandler(source=source, target_width=800)
    if not stream.open():
        print(f"ERROR: Cannot open video source: {source}")
        return

    print("Phase 6 WorkerPPETracker running. Press 'q' in the video window to exit.")
    try:
        while True:
            ret, frame = stream.read_frame()
            if not ret or frame is None:
                break

            workers, _ = tracker.process_frame(frame)
            output = tracker.draw_tracked_workers(frame, workers)
            output = stream.draw_hud(output, source_label="TRACK+PPE")

            cv2.imshow("SmartSite AI - Phase 6: Tracking & PPE Compliance", output)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        stream.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_tracking_demo(source=0)
