"""Gradio demo for the defect detector.

    pip install -e ".[demo]"
    LINEGUARD_DET_WEIGHTS=weights/best.pt python app/demo.py
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np

from lineguard.rag.report import Detection, detection_to_query

WEIGHTS = os.environ.get("LINEGUARD_DET_WEIGHTS", "weights/best.pt")
EXAMPLES_DIR = Path(__file__).parent / "examples"


@lru_cache(maxsize=1)
def load_model():
    from ultralytics import YOLO

    if not Path(WEIGHTS).exists():
        raise gr.Error(f"Weights not found at {WEIGHTS}. Set LINEGUARD_DET_WEIGHTS.")
    return YOLO(WEIGHTS)


def inspect(image: np.ndarray, conf: float):
    if image is None:
        raise gr.Error("Upload an image first")
    model = load_model()
    result = model.predict(image, conf=conf, verbose=False)[0]

    h, w = result.orig_shape
    rows, queries = [], []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        det = Detection(
            cls=model.names[int(box.cls)],
            confidence=float(box.conf),
            x1=x1 / w, y1=y1 / h, x2=x2 / w, y2=y2 / h,
        )
        rows.append([det.cls, round(det.confidence, 3), [round(v) for v in (x1, y1, x2, y2)]])
        queries.append(f"- **{det.cls}** ({det.confidence:.2f}): {detection_to_query(det)}")

    annotated = result.plot()[:, :, ::-1]  # BGR -> RGB
    summary = "\n".join(queries) if queries else "No defects found at this threshold."
    return annotated, rows, summary


def build() -> gr.Blocks:
    with gr.Blocks(title="LineGuard") as ui:
        gr.Markdown("# LineGuard\nSteel surface defect detection (NEU-DET classes).")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="numpy", label="Input image")
                conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold")
                btn = gr.Button("Inspect", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Detections")
                table = gr.Dataframe(headers=["class", "confidence", "box (px)"])
        queries = gr.Markdown(label="Retrieval queries")
        btn.click(inspect, [inp, conf], [out_img, table, queries])

        examples = sorted(str(p) for p in EXAMPLES_DIR.glob("*.jpg"))
        if examples:
            gr.Examples(examples, inputs=inp)
    return ui


if __name__ == "__main__":
    build().launch()
