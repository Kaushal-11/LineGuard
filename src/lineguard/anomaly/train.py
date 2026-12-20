"""Train and test an anomaly model on MVTec AD, one category at a time.

Categories that already have a result file are skipped, so an interrupted run can be
continued with the same command.

    python -m lineguard.anomaly.train --config configs/anomaly/patchcore.yaml
    python -m lineguard.anomaly.train --config configs/anomaly/patchcore.yaml data_root=/data/mvtec
    python -m lineguard.anomaly.train --config configs/anomaly/patchcore.yaml categories=[bottle]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lineguard.config import load_config
from lineguard.paths import data_dir, results_dir, runs_dir


def build_model(cfg: dict):
    from anomalib.models import Padim, Patchcore

    if cfg["model"] == "patchcore":
        return Patchcore(
            backbone=cfg["backbone"],
            layers=tuple(cfg["layers"]),
            coreset_sampling_ratio=cfg["coreset_sampling_ratio"],
        )
    if cfg["model"] == "padim":
        return Padim(backbone=cfg["backbone"], layers=list(cfg["layers"]))
    raise ValueError(f"Unknown model {cfg['model']!r}")


def run_category(cfg: dict, category: str, out_file: Path) -> dict:
    from anomalib.data import MVTecAD
    from anomalib.engine import Engine
    from lightning.pytorch import seed_everything

    seed_everything(cfg["seed"], workers=True)
    datamodule = MVTecAD(
        root=cfg.get("data_root") or data_dir() / "mvtec_ad",
        category=category,
        train_batch_size=cfg["train_batch_size"],
        eval_batch_size=cfg["eval_batch_size"],
        num_workers=cfg["num_workers"],
    )
    model = build_model(cfg)
    engine = Engine(default_root_dir=runs_dir() / "anomaly" / cfg["name"] / category)
    engine.fit(model=model, datamodule=datamodule)
    [metrics] = engine.test(model=model, datamodule=datamodule)

    result = {"category": category, **{k: float(v) for k, v in metrics.items()}}
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    out_dir = results_dir() / "anomaly" / cfg["name"]
    for category in cfg["categories"]:
        out_file = out_dir / f"{category}.json"
        if out_file.exists():
            print(f"[skip] {category}: already done")
            continue
        print(f"=== {category} ===")
        print(run_category(cfg, category, out_file))


if __name__ == "__main__":
    main()
