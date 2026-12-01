import sys
import cv2
import torch
import ultralytics
import fastapi
import streamlit
from app.config import settings, BASE_DIR


def verify_setup() -> None:
    print("=" * 50)
    print(f"Project: {settings.APP_NAME} ({settings.APP_ENV})")
    print(f"Root Directory: {BASE_DIR}")
    print(f"Python Version: {sys.version.split()[0]}")
    print(f"OpenCV Version: {cv2.__version__}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"Ultralytics Version: {ultralytics.__version__}")
    print(f"FastAPI Version: {fastapi.__version__}")
    print(f"Streamlit Version: {streamlit.__version__}")

    device = "CUDA (GPU)" if torch.cuda.is_available() else "CPU"
    print(f"Compute Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    print("=" * 50)
    print("SUCCESS: Environment is ready for Phase 2!")


if __name__ == "__main__":
    verify_setup()
