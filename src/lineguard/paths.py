"""Paths can be overridden with env vars (the Colab notebooks point runs/results to Drive)."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"
SPLITS_DIR = REPO_ROOT / "data" / "splits"


def data_dir() -> Path:
    return Path(os.environ.get("LINEGUARD_DATA", REPO_ROOT / "data")).resolve()


def runs_dir() -> Path:
    return Path(os.environ.get("LINEGUARD_RUNS", REPO_ROOT / "runs")).resolve()


def results_dir() -> Path:
    return Path(os.environ.get("LINEGUARD_RESULTS", REPO_ROOT / "results")).resolve()
