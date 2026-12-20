"""Download NEU-DET from Kaggle (needs KAGGLE_USERNAME / KAGGLE_KEY), or unpack a local zip.

    python scripts/download_neu_det.py
    python scripts/download_neu_det.py --zip neu-det.zip
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from lineguard.paths import data_dir

KAGGLE_DATASET = "kaustubhdikshit/neu-surface-defect-database"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=data_dir() / "raw" / "neu_det")
    ap.add_argument("--zip", type=Path)
    args = ap.parse_args()

    if args.out.exists() and any(args.out.rglob("*.xml")):
        print(f"Already present: {args.out}")
        return
    args.out.mkdir(parents=True, exist_ok=True)

    if args.zip:
        with zipfile.ZipFile(args.zip) as zf:
            zf.extractall(args.out)
    else:
        import kagglehub

        src = Path(kagglehub.dataset_download(KAGGLE_DATASET))
        shutil.copytree(src, args.out, dirs_exist_ok=True)

    n_xml = sum(1 for _ in args.out.rglob("*.xml"))
    print(f"NEU-DET in {args.out} ({n_xml} annotation files)")


if __name__ == "__main__":
    main()
