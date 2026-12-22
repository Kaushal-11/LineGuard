"""YOLO inference with ONNX Runtime only (no torch / ultralytics), for the API and demo.

Pre- and postprocessing follow ultralytics predict (bilinear letterbox, NMS IoU 0.5).

Works with detection models exported by `lineguard.detection.export` (YOLOv8 / YOLO11
heads, output shape [batch, 4 + classes, anchors]).
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Box:
    cls: str
    confidence: float
    xyxy: tuple[float, float, float, float]  # pixels in the original image


def letterbox(img: np.ndarray, size: int, pad_value: int = 114):
    """Resize keeping aspect ratio and pad to size x size. Returns image, scale, (pad_x, pad_y)."""
    import cv2

    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = round(h * scale), round(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((size, size, 3), pad_value, dtype=np.uint8)
    py, px = (size - nh) // 2, (size - nw) // 2
    out[py : py + nh, px : px + nw] = resized
    return out, scale, (px, py)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> list[int]:
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thres]
    return keep


def postprocess(
    pred: np.ndarray,
    names: list[str],
    scale: float,
    pad: tuple[int, int],
    orig_shape: tuple[int, int],
    conf: float = 0.25,
    iou: float = 0.5,
    max_det: int = 300,
) -> list[Box]:
    """pred: [4 + classes, anchors] for one image (cx, cy, w, h in letterboxed pixels)."""
    pred = pred.T
    scores_all = pred[:, 4:]
    cls_ids = scores_all.argmax(1)
    scores = scores_all[np.arange(len(pred)), cls_ids]
    mask = scores > conf
    if not mask.any():
        return []
    xywh, scores, cls_ids = pred[mask, :4], scores[mask], cls_ids[mask]

    xyxy = np.empty_like(xywh)
    xyxy[:, :2] = xywh[:, :2] - xywh[:, 2:] / 2
    xyxy[:, 2:] = xywh[:, :2] + xywh[:, 2:] / 2
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - pad[0]) / scale
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - pad[1]) / scale
    h, w = orig_shape
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)

    # per-class NMS: shift boxes of different classes apart
    offset = cls_ids[:, None] * (max(h, w) + 1)
    keep = nms(xyxy + offset, scores, iou)[:max_det]
    return [
        Box(names[cls_ids[i]], float(scores[i]), tuple(float(v) for v in xyxy[i]))
        for i in keep
    ]


class OnnxDetector:
    def __init__(self, path: str | Path, threads: int | None = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.path = Path(path)
        self.session = ort.InferenceSession(
            str(path), opts, providers=["CPUExecutionProvider"]
        )
        meta = self.session.get_modelmeta().custom_metadata_map
        self.imgsz = int(ast.literal_eval(meta.get("imgsz", "[640, 640]"))[0])
        names = ast.literal_eval(meta["names"])
        self.names = [names[i] for i in sorted(names)]
        self.input_name = self.session.get_inputs()[0].name

    def __call__(
        self, img: np.ndarray, conf: float = 0.25, iou: float = 0.5
    ) -> tuple[list[Box], dict[str, float]]:
        """img: HxWx3 RGB uint8 (grayscale HxW is also accepted)."""
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        img = img[:, :, :3]
        t0 = time.perf_counter()
        x, scale, pad = letterbox(img, self.imgsz)
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        t1 = time.perf_counter()
        pred = self.session.run(None, {self.input_name: x})[0][0]
        t2 = time.perf_counter()
        boxes = postprocess(pred, self.names, scale, pad, img.shape[:2], conf, iou)
        t3 = time.perf_counter()
        timings = {
            "preprocess": (t1 - t0) * 1000,
            "inference": (t2 - t1) * 1000,
            "postprocess": (t3 - t2) * 1000,
        }
        return boxes, timings


DEFAULT_REPO = "Kaushalb11/lineguard-neu-det-yolo"
DEFAULT_FILE = "a2_imgsz320/best.onnx"


def load_detector() -> OnnxDetector:
    """Local file from LINEGUARD_DET_ONNX, otherwise download from the Hugging Face repo."""
    import os

    path = os.environ.get("LINEGUARD_DET_ONNX")
    if not path:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            os.environ.get("LINEGUARD_HF_REPO", DEFAULT_REPO),
            os.environ.get("LINEGUARD_HF_FILE", DEFAULT_FILE),
        )
    return OnnxDetector(path)
