"""Generate a sample street video file for hackathon simulated-CCTV demonstrations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def generate_sample_video(
    output_path: str | Path = "./data/uploads/demo_street.avi",
    frames: int = 30,
    fps: float = 5.0,
) -> Path:
    """Create a labeled synthetic street scene video (for simulated CCTV testing only)."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(dest),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (640, 480),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {dest}")

    try:
        for idx in range(frames):
            frame = np.full((480, 640, 3), 55, dtype=np.uint8)
            # Road & sidewalk geometry for realistic camera test pattern
            cv2.rectangle(frame, (0, 220), (640, 480), (70, 70, 75), -1)
            cv2.rectangle(frame, (0, 170), (640, 220), (110, 110, 105), -1)
            for dash_x in range(20, 640, 90):
                cv2.rectangle(frame, (dash_x, 340), (dash_x + 45, 352), (210, 210, 210), -1)
            cv2.putText(
                frame,
                f"CityScan AI Simulated Feed | Frame {idx + 1}/{frames}",
                (18, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (235, 235, 235),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
    finally:
        writer.release()

    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a sample simulated street video.")
    parser.add_argument(
        "--output",
        type=str,
        default="./data/uploads/demo_street.avi",
        help="Output path for the generated sample video.",
    )
    parser.add_argument("--frames", type=int, default=30, help="Number of frames to write.")
    parser.add_argument("--fps", type=float, default=5.0, help="Frames per second.")
    args = parser.parse_args()

    out = generate_sample_video(args.output, frames=args.frames, fps=args.fps)
    print(f"Sample simulated street video created at: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
