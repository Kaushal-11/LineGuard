"""Export trained weights to ONNX.

    python -m lineguard.detection.export --weights runs/detection/a0_yolov8s/weights/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--imgsz", type=int, help="defaults to the training size")
    args = ap.parse_args()

    from ultralytics import YOLO

    from lineguard.detection.utils import train_imgsz

    model = YOLO(str(args.weights))
    imgsz = args.imgsz or train_imgsz(model)
    path = model.export(format="onnx", imgsz=imgsz, dynamic=True)
    print(f"ONNX model: {path}")


if __name__ == "__main__":
    main()
