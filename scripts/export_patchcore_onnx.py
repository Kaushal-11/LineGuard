"""Export a trained PatchCore checkpoint to one ONNX file for the browser demo.

Weights and the memory bank are stored as fp16 and cast back to fp32 inside the graph, which
halves the download (231 MB -> 116 MB) while the arithmetic stays fp32. The graph includes
ImageNet normalization and anomalib's score normalization: input is a 256 x 256 RGB image in
[0, 1], outputs are pred_score, pred_label, anomaly_map and pred_mask (0.5 = threshold).

    pip install -e ".[anomaly]" onnxscript
    python scripts/export_patchcore_onnx.py weights/patchcore_bottle.ckpt \
        weights/patchcore_bottle.onnx --check-dir data/mvtec_bottle/images/test/bottle
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

SIZE = 256


def export(ckpt: Path, out: Path) -> None:
    import onnx
    from anomalib.models import Patchcore
    from onnx import TensorProto, helper, numpy_helper

    # strict=False: the checkpoint also holds an evaluator metric buffer the model doesn't need
    model = Patchcore.load_from_checkpoint(
        ckpt, pre_trained=False, map_location="cpu", strict=False
    )
    model.eval()
    with tempfile.TemporaryDirectory() as tmp:
        path = model.to_onnx(tmp, input_size=(SIZE, SIZE))
        graph_model = onnx.load(str(path))

    graph = graph_model.graph
    casts, halves = [], []
    for init in list(graph.initializer):
        if init.data_type != TensorProto.FLOAT or np.prod(init.dims) < 1024:
            continue
        weights = numpy_helper.to_array(init).astype(np.float16)
        half = numpy_helper.from_array(weights, f"{init.name}_fp16")
        halves.append(half)
        casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT))
        graph.initializer.remove(init)
    graph.initializer.extend(halves)
    for node in reversed(casts):
        graph.node.insert(0, node)
    onnx.checker.check_model(graph_model)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(graph_model, out)
    print(f"{out}: {out.stat().st_size / 1e6:.0f} MB, {len(halves)} tensors stored as fp16")


def check(onnx_path: Path, test_dir: Path) -> None:
    """Score MVTec test images (one folder per defect type, good/ for normal ones)."""
    import onnxruntime as ort
    from PIL import Image
    from sklearn.metrics import roc_auc_score

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    labels, scores = [], []
    for f in sorted(test_dir.glob("*/*.png")):
        img = Image.open(f).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        x = (np.asarray(img, dtype=np.float32) / 255).transpose(2, 0, 1)[None]
        scores.append(float(session.run(["pred_score"], {"input": x})[0][0]))
        labels.append(f.parent.name != "good")
    labels, scores = np.array(labels), np.array(scores)
    acc = ((scores > 0.5) == labels).mean()
    print(f"{len(labels)} images, image AUROC {roc_auc_score(labels, scores):.3f}, "
          f"accuracy at 0.5 {acc:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--check-dir", type=Path, help="MVTec test folder of the same category")
    args = ap.parse_args()
    export(args.ckpt, args.out)
    if args.check_dir:
        check(args.out, args.check_dir)


if __name__ == "__main__":
    main()
