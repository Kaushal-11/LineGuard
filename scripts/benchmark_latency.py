"""Measure ONNX inference latency (model forward pass only, no pre/post-processing).

    python scripts/benchmark_latency.py --onnx runs/detection/<run>/weights/best.onnx --batch 1 8

Without --imgsz the training size is read from the run's args.yaml.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import yaml


def imgsz_from_run(onnx_path: Path, default: int = 640) -> int:
    args_file = onnx_path.parent.parent / "args.yaml"
    if args_file.exists():
        return int(yaml.safe_load(args_file.read_text(encoding="utf-8")).get("imgsz", default))
    return default


def bench(session, imgsz: int, batch: int, warmup: int, iters: int) -> dict:
    name = session.get_inputs()[0].name
    x = np.random.rand(batch, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(warmup):
        session.run(None, {name: x})
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        session.run(None, {name: x})
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times)
    return {
        "batch": batch,
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "images_per_s": round(batch * 1000 / float(times.mean()), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--batch", type=int, nargs="+", default=[1])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()

    import onnxruntime as ort

    if args.imgsz is None:
        args.imgsz = imgsz_from_run(Path(args.onnx))

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.gpu else [
        "CPUExecutionProvider"
    ]
    session = ort.InferenceSession(args.onnx, providers=providers)
    print(json.dumps({
        "model": args.onnx,
        "provider": session.get_providers()[0],
        "cpu": platform.processor() or platform.machine(),
        "imgsz": args.imgsz,
        "results": [bench(session, args.imgsz, b, args.warmup, args.iters) for b in args.batch],
    }, indent=2))


if __name__ == "__main__":
    main()
