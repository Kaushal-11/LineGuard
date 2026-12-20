"""Export trained weights to ONNX.

    python -m lineguard.detection.export --weights runs/detection/a0_yolov8s/weights/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    from ultralytics import YOLO

    path = YOLO(str(args.weights)).export(format="onnx", imgsz=args.imgsz, dynamic=True)
    print(f"ONNX model: {path}")


if __name__ == "__main__":
    main()
