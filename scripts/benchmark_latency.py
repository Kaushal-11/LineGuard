"""Measure ONNX inference latency (model forward pass only, no pre/post-processing).

    python scripts/benchmark_latency.py --onnx best.onnx --imgsz 640 --batch 1 8
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np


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
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, nargs="+", default=[1])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()

    import onnxruntime as ort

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
