"""Evaluate a trained model on the val or test split.

    python -m lineguard.detection.evaluate --weights runs/detection/a0_yolov8s/weights/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lineguard.detection.utils import train_imgsz
from lineguard.paths import data_dir, results_dir


def evaluate(
    weights: Path, data_yaml: Path, split: str = "test", imgsz: int | None = None
) -> dict:
    from ultralytics import YOLO

    run = weights.parent.parent.name
    out_dir = results_dir() / "detection" / run
    model = YOLO(str(weights))
    imgsz = imgsz or train_imgsz(model)
    m = model.val(
        data=str(data_yaml), split=split, imgsz=imgsz, project=str(out_dir.parent),
        name=f"{run}_{split}", exist_ok=True, plots=True,
    )
    names = model.names
    per_class = {
        names[int(c)]: {"ap50": float(m.box.ap50[i]), "ap50_95": float(m.box.ap[i])}
        for i, c in enumerate(m.box.ap_class_index)
    }
    metrics = {
        "run": run,
        "split": split,
        "imgsz": imgsz,
        "map50": float(m.box.map50),
        "map50_95": float(m.box.map),
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "per_class": per_class,
        "speed_ms": m.speed,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"metrics_{split}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--data", type=Path, default=data_dir() / "neu_det_yolo" / "data.yaml")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, help="defaults to the training size")
    args = ap.parse_args()
    evaluate(args.weights, args.data, args.split, args.imgsz)


if __name__ == "__main__":
    main()
