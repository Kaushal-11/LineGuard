"""Train YOLO on NEU-DET.

    python -m lineguard.detection.train --config configs/detection/a0_yolov8s.yaml --resume
    python -m lineguard.detection.train --config configs/detection/a0_yolov8s.yaml seed=1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lineguard.config import load_config
from lineguard.paths import data_dir, runs_dir

TRAIN_KEYS = {
    "imgsz", "epochs", "batch", "patience", "mosaic", "close_mosaic", "seed",
    "workers", "cache", "optimizer", "lr0", "cos_lr", "fliplr", "flipud", "degrees",
}


def is_finished(last_pt: Path) -> bool:
    # ultralytics sets epoch to -1 when training is complete
    import torch

    ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
    return ckpt.get("epoch", -1) == -1


def run_name(cfg: dict) -> str:
    return f"{cfg['name']}_s{cfg['seed']}" if cfg.get("seed", 42) != 42 else cfg["name"]


def train(cfg: dict, data_yaml: Path, resume: bool = False) -> Path:
    from ultralytics import YOLO

    project = runs_dir() / "detection"
    name = run_name(cfg)
    run_dir = project / name
    last = run_dir / "weights" / "last.pt"

    if last.exists() and is_finished(last):
        print(f"{name} already finished, skipping")
    elif last.exists() and resume:
        print(f"Resuming {name}")
        YOLO(str(last)).train(resume=True)
    else:
        if run_dir.exists():
            raise FileExistsError(f"{run_dir} already exists (use --resume or delete it)")
        model = YOLO(cfg["model"])
        model.train(
            data=str(data_yaml),
            project=str(project),
            name=name,
            deterministic=True,
            plots=True,
            **{k: v for k, v in cfg.items() if k in TRAIN_KEYS},
        )
    (run_dir / "lineguard_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return run_dir / "weights" / "best.pt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--data", type=Path, default=data_dir() / "neu_det_yolo" / "data.yaml")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("overrides", nargs="*", help="key=value, e.g. seed=1 epochs=5")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    best = train(cfg, args.data, resume=args.resume)
    print(f"Best weights: {best}")


if __name__ == "__main__":
    main()
