"""Evaluate the detector on corrupted test images (lighting, motion blur, noise, jpeg).

    python -m lineguard.detection.robustness --weights runs/detection/a0_yolov8s/weights/best.pt
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import yaml

from lineguard.detection.utils import train_imgsz
from lineguard.paths import data_dir, results_dir

SEVERITIES = (1, 2, 3)


def corrupt(img: np.ndarray, kind: str, severity: int, rng: np.random.Generator) -> np.ndarray:
    import cv2

    if kind == "brightness_up":
        return np.clip(img.astype(np.float32) * (1 + 0.15 * severity), 0, 255).astype(np.uint8)
    if kind == "brightness_down":
        return np.clip(img.astype(np.float32) * (1 - 0.15 * severity), 0, 255).astype(np.uint8)
    if kind == "motion_blur":
        k = 2 * severity + 1
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        return cv2.filter2D(img, -1, kernel)
    if kind == "gaussian_noise":
        noise = rng.normal(0, 8 * severity, img.shape)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if kind == "jpeg":
        quality = {1: 50, 2: 25, 3: 10}[severity]
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    raise ValueError(kind)


CORRUPTIONS = ("brightness_up", "brightness_down", "motion_blur", "gaussian_noise", "jpeg")


def build_corrupted_set(src: Path, dst: Path, kind: str, severity: int, seed: int = 0) -> Path:
    import cv2

    rng = np.random.default_rng(seed)
    img_out, lbl_out = dst / "images" / "test", dst / "labels" / "test"
    img_out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src / "labels" / "test", lbl_out, dirs_exist_ok=True)
    for p in sorted((src / "images" / "test").iterdir()):
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(str(img_out / p.name), corrupt(img, kind, severity, rng))

    names = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))["names"]
    data_yaml = dst / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({"path": str(dst), "train": "images/test", "val": "images/test",
                        "test": "images/test", "names": names}),
        encoding="utf-8",
    )
    return data_yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--data-root", type=Path, default=data_dir() / "neu_det_yolo")
    ap.add_argument("--imgsz", type=int, help="defaults to the training size")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    imgsz = args.imgsz or train_imgsz(model)
    run = args.weights.parent.parent.name
    out_dir = results_dir() / "detection" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = data_dir() / "corrupted"

    rows = []
    for kind in CORRUPTIONS:
        for sev in SEVERITIES:
            dst = tmp / f"{kind}_{sev}"
            data_yaml = build_corrupted_set(args.data_root, dst, kind, sev)
            m = model.val(data=str(data_yaml), split="test", imgsz=imgsz,
                          plots=False, verbose=False)
            rows.append({"corruption": kind, "severity": sev,
                         "map50": round(float(m.box.map50), 4),
                         "map50_95": round(float(m.box.map), 4)})
            print(rows[-1])
            shutil.rmtree(dst)

    with open(out_dir / "robustness.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out_dir / 'robustness.csv'}")


if __name__ == "__main__":
    main()
