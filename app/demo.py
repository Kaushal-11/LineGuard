"""Gradio demo for the defect detector.

    pip install -e ".[demo]"
    python app/demo.py

The model is downloaded from the Hugging Face repo unless LINEGUARD_DET_ONNX points to a
local .onnx file.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lineguard.detection.onnx_detector import load_detector
from lineguard.rag.report import Detection, detection_to_query

EXAMPLES_DIR = Path(__file__).parent / "examples"

COLORS = {
    "crazing": (230, 25, 75),
    "inclusion": (60, 180, 75),
    "patches": (0, 130, 200),
    "pitted_surface": (245, 130, 48),
    "rolled_in_scale": (145, 30, 180),
    "scratches": (240, 50, 230),
}


@lru_cache(maxsize=1)
def detector():
    return load_detector()


def draw(img: np.ndarray, boxes) -> Image.Image:
    # NEU-DET images are 200 px, so draw on an upscaled copy to keep labels readable
    scale = max(1, 600 // max(img.shape[:2]))
    out = Image.fromarray(img).resize(
        (img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST
    )
    d = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=16)
    for b in sorted(boxes, key=lambda b: b.confidence):  # most confident label on top
        color = COLORS.get(b.cls, (255, 255, 0))
        x1, y1, x2, y2 = (v * scale for v in b.xyxy)
        d.rectangle((x1, y1, x2, y2), outline=color, width=3)
        label = f"{b.cls} {b.confidence:.2f}"
        tx, ty = x1 + 2, max(0, y1 - 20)
        d.rectangle(d.textbbox((tx, ty), label, font=font), fill=color)
        d.text((tx, ty), label, fill=(255, 255, 255), font=font)
    return out


def inspect(image: np.ndarray, conf: float):
    if image is None:
        raise gr.Error("Upload an image first")
    det = detector()
    boxes, timings = det(image, conf=conf)

    h, w = image.shape[:2]
    rows, queries = [], []
    for b in boxes:
        x1, y1, x2, y2 = b.xyxy
        d = Detection(b.cls, b.confidence, x1 / w, y1 / h, x2 / w, y2 / h)
        rows.append([b.cls, round(b.confidence, 3), [round(v) for v in b.xyxy]])
        queries.append(f"- **{b.cls}** ({b.confidence:.2f}): {detection_to_query(d)}")

    summary = "\n".join(queries) if queries else "No defects found at this threshold."
    total = sum(timings.values())
    summary += f"\n\n*{total:.0f} ms on CPU (ONNX Runtime, {det.imgsz} px input)*"
    return draw(image, boxes), rows, summary


def build() -> gr.Blocks:
    with gr.Blocks(title="LineGuard") as ui:
        gr.Markdown(
            "# LineGuard\n"
            "Steel surface defect detection: YOLO11s trained on NEU-DET (6 classes), "
            "running on CPU. [Code](https://github.com/Kaushal-11/LineGuard)"
        )
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="numpy", label="Input image")
                conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold")
                btn = gr.Button("Inspect", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Detections")
                table = gr.Dataframe(headers=["class", "confidence", "box (px)"])
        gr.Markdown("### Retrieval queries for the maintenance assistant")
        queries = gr.Markdown()
        btn.click(inspect, [inp, conf], [out_img, table, queries])

        examples = sorted(str(p) for p in EXAMPLES_DIR.glob("*.jpg"))
        if examples:
            gr.Examples(examples, inputs=inp)
    return ui


if __name__ == "__main__":
    build().launch()
