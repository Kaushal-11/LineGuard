"""Convert NEU-DET (VOC xml) to YOLO format.

NEU-DET has no official split, so all images are pooled and split 70/15/15 (stratified).
The split lists are saved in data/splits/ and reused on later runs.

    python -m lineguard.data.neu_det --raw data/raw/neu_det --out data/neu_det_yolo
"""

from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml

from lineguard.paths import SPLITS_DIR, data_dir

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled_in_scale",
    "scratches",
]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def normalize_class(name: str) -> str:
    """'Rolled-in Scale' / 'rolled-in_scale' -> 'rolled_in_scale'."""
    return name.strip().lower().replace("-", "_").replace(" ", "_")


@dataclass
class Box:
    cls: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass
class Sample:
    stem: str
    image: Path
    width: int
    height: int
    boxes: list[Box]

    @property
    def main_class(self) -> str:
        # each image has a single defect type, used for stratifying
        counts: dict[str, int] = defaultdict(int)
        for b in self.boxes:
            counts[b.cls] += 1
        return max(counts, key=counts.get)


def parse_voc(xml_path: Path) -> tuple[int, int, list[Box]]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    width = int(float(size.findtext("width")))
    height = int(float(size.findtext("height")))
    boxes = []
    for obj in root.iter("object"):
        cls = normalize_class(obj.findtext("name"))
        if cls not in CLASS_TO_ID:
            raise ValueError(f"Unknown class {cls!r} in {xml_path}")
        bb = obj.find("bndbox")
        boxes.append(
            Box(
                cls=cls,
                xmin=float(bb.findtext("xmin")),
                ymin=float(bb.findtext("ymin")),
                xmax=float(bb.findtext("xmax")),
                ymax=float(bb.findtext("ymax")),
            )
        )
    return width, height, boxes


def to_yolo_line(box: Box, width: int, height: int) -> str:
    # some boxes go past the image border, clip them first
    xmin, xmax = max(0.0, box.xmin), min(float(width), box.xmax)
    ymin, ymax = max(0.0, box.ymin), min(float(height), box.ymax)
    cx = (xmin + xmax) / 2 / width
    cy = (ymin + ymax) / 2 / height
    w = (xmax - xmin) / width
    h = (ymax - ymin) / height
    return f"{CLASS_TO_ID[box.cls]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def collect_samples(raw_dir: Path) -> list[Sample]:
    # match xml and image by file name, the folder layout differs between mirrors
    images: dict[str, Path] = {}
    for p in raw_dir.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS and p.stem not in images:
            images[p.stem] = p

    samples, missing = [], []
    seen: set[str] = set()
    for xml_path in sorted(raw_dir.rglob("*.xml")):
        stem = xml_path.stem
        if stem in seen:
            continue
        if stem not in images:
            missing.append(stem)
            continue
        width, height, boxes = parse_voc(xml_path)
        if not boxes:
            continue
        samples.append(Sample(stem, images[stem], width, height, boxes))
        seen.add(stem)

    if missing:
        print(f"[warn] {len(missing)} annotations without an image, e.g. {missing[:3]}")
    if not samples:
        raise FileNotFoundError(f"No annotated images found under {raw_dir}")
    return samples


def make_split(
    stems_by_class: dict[str, list[str]], ratios=(0.7, 0.15, 0.15), seed: int = 42
) -> dict[str, list[str]]:
    rng = random.Random(seed)
    out: dict[str, list[str]] = {s: [] for s in SPLITS}
    for cls in sorted(stems_by_class):
        stems = sorted(stems_by_class[cls])
        rng.shuffle(stems)
        n = len(stems)
        n_train = round(n * ratios[0])
        n_val = round(n * ratios[1])
        out["train"] += stems[:n_train]
        out["val"] += stems[n_train : n_train + n_val]
        out["test"] += stems[n_train + n_val :]
    return {s: sorted(v) for s, v in out.items()}


def load_or_create_split(
    samples: list[Sample], splits_dir: Path, seed: int = 42
) -> dict[str, list[str]]:
    files = {s: splits_dir / f"neu_det_{s}.txt" for s in SPLITS}
    if all(f.exists() for f in files.values()):
        split = {s: f.read_text(encoding="utf-8").split() for s, f in files.items()}
        print(f"Using committed split from {splits_dir}")
    else:
        by_class: dict[str, list[str]] = defaultdict(list)
        for smp in samples:
            by_class[smp.main_class].append(smp.stem)
        split = make_split(by_class, seed=seed)
        splits_dir.mkdir(parents=True, exist_ok=True)
        for s, f in files.items():
            f.write_text("\n".join(split[s]) + "\n", encoding="utf-8")
        print(f"Created new split in {splits_dir}")

    overlap = set(split["train"]) & set(split["val"]) | set(split["train"]) & set(
        split["test"]
    ) | set(split["val"]) & set(split["test"])
    if overlap:
        raise RuntimeError(f"Split leakage: {len(overlap)} images in more than one split")
    return split


def write_yolo_dataset(
    samples: list[Sample], split: dict[str, list[str]], out_dir: Path
) -> Path:
    by_stem = {s.stem: s for s in samples}
    for s, stems in split.items():
        img_dir, lbl_dir = out_dir / "images" / s, out_dir / "labels" / s
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            smp = by_stem.get(stem)
            if smp is None:
                raise KeyError(f"Split lists {stem!r} but it is not in the raw data")
            shutil.copy2(smp.image, img_dir / f"{stem}{smp.image.suffix.lower()}")
            lines = [to_yolo_line(b, smp.width, smp.height) for b in smp.boxes]
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(out_dir.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": dict(enumerate(CLASSES)),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return data_yaml


def prepare(raw_dir: Path, out_dir: Path, splits_dir: Path = SPLITS_DIR, seed: int = 42) -> Path:
    samples = collect_samples(raw_dir)
    split = load_or_create_split(samples, splits_dir, seed=seed)
    data_yaml = write_yolo_dataset(samples, split, out_dir)
    counts = {s: len(v) for s, v in split.items()}
    print(f"{len(samples)} images -> {counts}. data.yaml: {data_yaml}")
    return data_yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=data_dir() / "raw" / "neu_det")
    ap.add_argument("--out", type=Path, default=data_dir() / "neu_det_yolo")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    prepare(args.raw, args.out, seed=args.seed)


if __name__ == "__main__":
    main()
