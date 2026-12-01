from __future__ import annotations
from pathlib import Path
from collections import Counter
import yaml
import cv2
from app.config import settings


class DatasetInspector:
    """Validates YOLO datasets, checks class distribution, and visualizes annotations."""

    def __init__(self, dataset_dir: Path):
        self.dataset_dir = Path(dataset_dir)
        self.yaml_path = self.dataset_dir / "data.yaml"
        self.class_names: list[str] = []

        if self.yaml_path.exists():
            with open(self.yaml_path, "r", encoding="utf-8") as f:
                data_cfg = yaml.safe_load(f)
                names = data_cfg.get("names", [])
                if isinstance(names, dict):
                    self.class_names = [names[k] for k in sorted(names.keys())]
                else:
                    self.class_names = list(names)

    def audit_split(self, split_name: str = "train") -> dict:
        """Checks image-label pairing, corrupt annotations, and class counts."""
        images_dir = self.dataset_dir / split_name / "images"
        labels_dir = self.dataset_dir / split_name / "labels"

        if not images_dir.exists():
            return {"status": "missing", "split": split_name}

        image_files = [
            p for p in images_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        missing_labels = 0
        invalid_boxes = 0
        class_counts: Counter = Counter()

        for img_path in image_files:
            label_path = labels_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                missing_labels += 1
                continue

            with open(label_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        invalid_boxes += 1
                        continue
                    cls_id = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                    if any(c < 0.0 or c > 1.0 for c in coords):
                        invalid_boxes += 1
                        continue
                    cls_label = (
                        self.class_names[cls_id]
                        if cls_id < len(self.class_names)
                        else f"class_{cls_id}"
                    )
                    class_counts[cls_label] += 1

        return {
            "status": "ok",
            "split": split_name,
            "total_images": len(image_files),
            "missing_labels": missing_labels,
            "invalid_boxes": invalid_boxes,
            "class_distribution": dict(class_counts),
        }

    def save_annotated_sample(self, split_name: str = "train", output_path: Path | None = None) -> Path | None:
        """Draws ground-truth bounding boxes on the first valid image and saves it."""
        images_dir = self.dataset_dir / split_name / "images"
        labels_dir = self.dataset_dir / split_name / "labels"
        if not images_dir.exists():
            return None

        for img_path in sorted(images_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            label_path = labels_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w, _ = img.shape

            with open(label_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    cls_id = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])

                    x1 = int((xc - bw / 2) * w)
                    y1 = int((yc - bh / 2) * h)
                    x2 = int((xc + bw / 2) * w)
                    y2 = int((yc + bh / 2) * h)

                    label = (
                        self.class_names[cls_id]
                        if cls_id < len(self.class_names)
                        else str(cls_id)
                    )
                    color = (0, 0, 255) if "NO-" in label else (0, 255, 0)
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        img, label, (x1, max(y1 - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                    )

            out_file = output_path or (settings.EVIDENCE_DIR / "sample_ground_truth.jpg")
            cv2.imwrite(str(out_file), img)
            return out_file
        return None


if __name__ == "__main__":
    raw_dir = settings.DATASETS_DIR / "raw"
    inspector = DatasetInspector(raw_dir)
    print("Loaded Classes:", inspector.class_names)
    for split in ["train", "valid", "test"]:
        report = inspector.audit_split(split)
        print(f"\n--- Audit Report ({split}) ---")
        for k, v in report.items():
            print(f"  {k}: {v}")

    saved = inspector.save_annotated_sample("train")
    if saved:
        print(f"\nSaved annotated verification image to: {saved}")
    else:
        print("\nNo dataset images found yet in datasets/raw/. Extract the dataset there first.")
