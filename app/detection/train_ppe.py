from __future__ import annotations
import shutil
import random
from pathlib import Path
import yaml
from ultralytics import YOLO
from app.config import settings


def prepare_cpu_dataset(max_train_images: int = 300, max_val_images: int = 80, seed: int = 42) -> Path:
    """
    Creates a clean, leak-free subset in datasets/processed/ with absolute paths
    in data.yaml so YOLOv8 trains reliably on Windows CPU.
    """
    raw_dir = settings.DATASETS_DIR / "raw"
    proc_dir = settings.DATASETS_DIR / "processed"
    raw_yaml = raw_dir / "data.yaml"

    if not raw_yaml.exists():
        raise FileNotFoundError(f"Could not find {raw_yaml}. Ensure Phase 2 dataset is extracted.")

    with open(raw_yaml, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    random.seed(seed)

    for split, limit in [("train", max_train_images), ("valid", max_val_images), ("test", max_val_images)]:
        src_img_dir = raw_dir / split / "images"
        src_lbl_dir = raw_dir / split / "labels"
        dst_img_dir = proc_dir / split / "images"
        dst_lbl_dir = proc_dir / split / "labels"

        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        if not src_img_dir.exists():
            continue

        all_imgs = sorted([
            p for p in src_img_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            and (src_lbl_dir / f"{p.stem}.txt").exists()
        ])

        selected = random.sample(all_imgs, min(limit, len(all_imgs)))
        for img_path in selected:
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            shutil.copy2(img_path, dst_img_dir / img_path.name)
            shutil.copy2(lbl_path, dst_lbl_dir / lbl_path.name)

    processed_yaml = proc_dir / "data.yaml"
    clean_cfg = {
        "path": str(proc_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": raw_cfg["nc"],
        "names": raw_cfg["names"],
    }
    with open(processed_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(clean_cfg, f, sort_keys=False)

    print(f"Prepared clean dataset config at: {processed_yaml}")
    return processed_yaml


def train_ppe_model(epochs: int = 10, imgsz: int = 416, batch: int = 8) -> Path:
    """Fine-tunes YOLOv8n on the construction PPE dataset and saves best.pt."""
    data_yaml = prepare_cpu_dataset(max_train_images=300, max_val_images=80)

    base_weights = settings.MODELS_PRETRAINED_DIR / "yolov8n.pt"
    model = YOLO(str(base_weights) if base_weights.exists() else "yolov8n.pt")

    print("\nStarting Transfer Learning on CPU... (This will take ~8-15 mins)")
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(settings.MODELS_TRAINED_DIR),
        name="ppe_yolov8n",
        exist_ok=True,
        device="cpu",
        workers=0,      # Prevents Windows multiprocessing spawn overhead
        cache=False,
        patience=5,
        augment=True,   # Enables mosaic, horizontal flip, and HSV lighting augmentation
    )

    best_weights = settings.MODELS_TRAINED_DIR / "ppe_yolov8n" / "weights" / "best.pt"
    final_dest = settings.MODELS_TRAINED_DIR / "ppe_best.pt"
    if best_weights.exists():
        shutil.copy2(best_weights, final_dest)
        print(f"\nSUCCESS: Fine-tuned model saved to {final_dest}")

    # Evaluate on the held-out test split
    print("\nEvaluating fine-tuned model on unseen test set...")
    metrics = model.val(data=str(data_yaml), split="test", imgsz=imgsz, device="cpu", workers=0)
    print(f"Test mAP@50:    {metrics.box.map50:.4f}")
    print(f"Test mAP@50:95: {metrics.box.map:.4f}")
    print(f"Test Precision: {metrics.box.mp:.4f}")
    print(f"Test Recall:    {metrics.box.mr:.4f}")

    return final_dest


if __name__ == "__main__":
    train_ppe_model(epochs=10, imgsz=416, batch=8)
