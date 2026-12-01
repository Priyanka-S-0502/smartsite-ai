from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from app.config import settings
from app.detection.worker_detector import Detection


class PPEDetector:
    """Runs inference using the fine-tuned construction PPE YOLOv8 model."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        conf_threshold: float = 0.40,
        imgsz: int = 416,
    ):
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz

        default_trained = settings.MODELS_TRAINED_DIR / "ppe_best.pt"
        target_path = Path(model_path) if model_path else default_trained

        if not target_path.exists():
            raise FileNotFoundError(
                f"Fine-tuned PPE weights not found at {target_path}. Run train_ppe.py first."
            )

        self.model = YOLO(str(target_path))
        self.class_names: dict[int, str] = self.model.names

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detects PPE items, violations, workers, and machinery in a frame."""
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            verbose=False,
        )

        detections: list[Detection] = []
        if not results or results[0].boxes is None:
            return detections

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0].item())
            cls_id = int(box.cls[0].item())
            cls_name = self.class_names.get(cls_id, f"class_{cls_id}")

            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    class_id=cls_id,
                    class_name=cls_name,
                )
            )

        return detections

    def draw_detections(self, frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """Draws color-coded bounding boxes (Red = violation, Green = compliant PPE, Amber = other)."""
        annotated = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            name_upper = det.class_name.upper()

            if "NO-" in name_upper:
                color = (0, 0, 255)      # Red for explicit violations
            elif any(k in name_upper for k in ("HARDHAT", "VEST", "GLOVES", "MASK", "GOGGLES", "BOOTS")):
                color = (0, 220, 0)      # Green for compliant PPE
            else:
                color = (0, 200, 255)    # Amber for Person / Machinery / Vehicles

            label = f"{det.class_name} {det.confidence:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 6, 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                color,
                2,
            )

        return annotated


def run_test_image_check() -> None:
    """Runs PPEDetector on an unseen test image and saves the visual result."""
    detector = PPEDetector(conf_threshold=0.35)
    test_imgs_dir = settings.DATASETS_DIR / "processed" / "test" / "images"

    test_images = [
        p for p in sorted(test_imgs_dir.iterdir())
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not test_images:
        print("No test images found in datasets/processed/test/images.")
        return

    sample_path = test_images[0]
    frame = cv2.imread(str(sample_path))
    detections = detector.detect(frame)

    print(f"Tested on unseen image: {sample_path.name}")
    print(f"Total detections: {len(detections)}")
    for d in detections:
        print(f"  - {d.class_name} (conf={d.confidence:.2f}) bbox={d.bbox}")

    annotated = detector.draw_detections(frame, detections)
    out_path = settings.EVIDENCE_DIR / "phase5_ppe_inference_test.jpg"
    cv2.imwrite(str(out_path), annotated)
    print(f"Saved inference output to: {out_path}")


if __name__ == "__main__":
    run_test_image_check()
