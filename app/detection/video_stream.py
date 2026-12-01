from __future__ import annotations
import time
from pathlib import Path
from typing import Union
import cv2
import numpy as np


class VideoStreamHandler:
    """Handles video ingestion from webcam, local video files, or RTSP CCTV streams."""

    def __init__(self, source: Union[int, str, Path] = 0, target_width: int = 800):
        # Convert numeric strings like "0" into integer webcam index 0
        if isinstance(source, str) and source.isdigit():
            self.source: Union[int, str] = int(source)
        elif isinstance(source, Path):
            self.source = str(source)
        else:
            self.source = source

        self.target_width = target_width
        self.cap: cv2.VideoCapture | None = None
        self.prev_time: float = 0.0
        self.fps: float = 0.0

    def open(self) -> bool:
        """Opens the video capture stream and verifies it is ready."""
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            return False
        self.prev_time = time.time()
        return True

    def read_frame(self) -> tuple[bool, np.ndarray | None]:
        """Reads a single frame, resizes it proportionally, and updates live FPS."""
        if self.cap is None or not self.cap.isOpened():
            return False, None

        ret, frame = self.cap.read()
        if not ret or frame is None:
            return False, None

        # Resize frame proportionally to target_width for fast CPU processing
        h, w = frame.shape[:2]
        if w > self.target_width:
            scale = self.target_width / float(w)
            new_h = int(h * scale)
            frame = cv2.resize(frame, (self.target_width, new_h), interpolation=cv2.INTER_AREA)

        # Calculate smoothed FPS
        curr_time = time.time()
        elapsed = curr_time - self.prev_time
        if elapsed > 0:
            instant_fps = 1.0 / elapsed
            self.fps = (0.9 * self.fps + 0.1 * instant_fps) if self.fps > 0 else instant_fps
        self.prev_time = curr_time

        return True, frame

    def draw_hud(self, frame: np.ndarray, source_label: str = "LIVE") -> np.ndarray:
        """Overlays system status and real-time FPS onto the frame."""
        annotated = frame.copy()
        cv2.rectangle(annotated, (10, 10), (310, 50), (20, 20, 20), -1)
        cv2.putText(
            annotated,
            f"SmartSite AI | {source_label} | FPS: {self.fps:.1f}",
            (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 180),
            2,
        )
        return annotated

    def release(self) -> None:
        """Releases camera/file hardware resources safely."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def run_stream_preview(source: Union[int, str] = 0, max_frames: int = 300) -> None:
    """Runs a quick live preview window. Press 'q' to quit."""
    stream = VideoStreamHandler(source=source, target_width=800)
    if not stream.open():
        print(f"ERROR: Could not open video source: {source}")
        return

    print(f"Stream opened successfully ({source}). Press 'q' in the video window to exit.")
    frame_count = 0
    try:
        while frame_count < max_frames:
            ret, frame = stream.read_frame()
            if not ret or frame is None:
                print("End of stream or camera disconnected.")
                break

            display_frame = stream.draw_hud(frame, source_label=f"SRC:{source}")
            cv2.imshow("SmartSite AI - Video Feed Test", display_frame)
            frame_count += 1

            # Wait 1ms and exit if user presses 'q'
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("User exited preview.")
                break
    finally:
        stream.release()
        cv2.destroyAllWindows()
        print(f"Stream closed cleanly after {frame_count} frames.")


if __name__ == "__main__":
    # Default test uses webcam index 0; you can also pass a video file path
    run_stream_preview(source=0)
