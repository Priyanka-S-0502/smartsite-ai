from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from app.config import settings
from app.detection.video_stream import VideoStreamHandler


@dataclass
class Detection:
    """Structured representation of a single detected object in a frame."""
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels
    confidence: float
    class_id: int
    class_name: str
    track_id: int | None = None

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def foot_point(self) -> tuple[int, int]:
        """Bottom-center point of the bounding box (used for ground/zone checks)."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, y2)


class WorkerDetector:
    """Detects human workers in video frames using a pretrained YOLO model."""

    # In standard COCO pretrained models, class_id 0 is 'person'
    PERSON_CLASS_ID = 0

    def __init__(
        self,
        model_path: Path | str | None = None,
        conf_threshold: float = settings.DEFAULT_CONFIDENCE_THRESHOLD,
        imgsz: int = 640,
    ):
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz

        # Store pretrained weights cleanly inside models/pretrained/
        default_weights = settings.MODELS_PRETRAINED_DIR / "yolov8n.pt"
        target_path = Path(model_path) if model_path else default_weights

        if target_path.exists():
            self.model = YOLO(str(target_path))
        else:
            # Ultralytics automatically downloads yolov8n.pt if not found locally
            self.model = YOLO("yolov8n.pt")
            downloaded = Path("yolov8n.pt")
            if downloaded.exists() and not default_weights.exists():
                downloaded.replace(default_weights)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Runs inference on a single BGR frame and returns detected workers."""
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            classes=[self.PERSON_CLASS_ID],
            imgsz=self.imgsz,
            verbose=False,
        )

        detections: list[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None:
            return detections

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0].item())
            cls_id = int(box.cls[0].item())
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    class_id=cls_id,
                    class_name="Worker",
                )
            )

        return detections

    def draw_detections(self, frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """Draws worker bounding boxes, confidence scores, and count banner."""
        annotated = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            label = f"{det.class_name} {det.confidence:.2f}"
            if det.track_id is not None:
                label = f"ID:{det.track_id} | {label}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 180, 0), 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 8, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 180, 0),
                2,
            )

        # Worker count badge at top-right
        h, w = annotated.shape[:2]
        cv2.rectangle(annotated, (w - 220, 10), (w - 10, 50), (20, 20, 20), -1)
        cv2.putText(
            annotated,
            f"Workers Detected: {len(detections)}",
            (w - 210, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
        return annotated


def run_worker_detection_demo(source: int | str = 0) -> None:
    """Live webcam/video demo for Phase 4 worker detection. Press 'q' to quit."""
    detector = WorkerDetector(conf_threshold=0.50)
    stream = VideoStreamHandler(source=source, target_width=800)

    if not stream.open():
        print(f"ERROR: Could not open video source: {source}")
        return

    print("WorkerDetector running. Stand in front of webcam or play video. Press 'q' to quit.")
    try:
        while True:
            ret, frame = stream.read_frame()
            if not ret or frame is None:
                break

            workers = detector.detect(frame)
            output = detector.draw_detections(frame, workers)
            output = stream.draw_hud(output, source_label="WORKER-DET")

            cv2.imshow("SmartSite AI - Phase 4: Worker Detection", output)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        stream.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_worker_detection_demo(source=0)
