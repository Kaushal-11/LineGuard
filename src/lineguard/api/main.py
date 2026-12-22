"""
    uvicorn lineguard.api.main:app --reload
"""

from __future__ import annotations

import io
from functools import lru_cache
from typing import Annotated, Literal

import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile

from lineguard import __version__
from lineguard.api.schemas import AskRequest, AskResponse, BoxOut, InspectResponse
from lineguard.rag.report import Detection, detection_to_query

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(title="LineGuard", version=__version__)


@lru_cache(maxsize=1)
def get_detector():
    from lineguard.detection.onnx_detector import load_detector

    return load_detector()


def decode_image(data: bytes) -> np.ndarray:
    from PIL import Image, UnidentifiedImageError

    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(400, "Could not read the image") from e
    return np.asarray(img.convert("RGB"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/version")
def version() -> dict:
    models = {}
    if get_detector.cache_info().currsize:
        det = get_detector()
        models["detector"] = {"file": det.path.name, "imgsz": det.imgsz, "classes": det.names}
    return {"version": __version__, "models": models}


@app.post("/inspect", response_model=InspectResponse)
async def inspect(
    image: Annotated[UploadFile, File()],
    detector: Annotated[object, Depends(get_detector)],
    mode: Annotated[Literal["detect", "anomaly", "both"], Query()] = "detect",
    conf: Annotated[float, Query(gt=0, lt=1)] = 0.25,
) -> InspectResponse:
    if mode != "detect":
        raise HTTPException(501, "Only mode=detect is available")
    data = await image.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image too large")

    img = decode_image(data)
    boxes, timings = detector(img, conf=conf)
    h, w = img.shape[:2]

    out = []
    for b in boxes:
        x1, y1, x2, y2 = b.xyxy
        det = Detection(b.cls, b.confidence, x1 / w, y1 / h, x2 / w, y2 / h)
        out.append(
            BoxOut(
                cls=b.cls,
                confidence=round(b.confidence, 4),
                xyxy=[round(v, 1) for v in b.xyxy],
                query=detection_to_query(det),
            )
        )
    return InspectResponse(
        image_size=[w, h],
        detections=out,
        timings_ms={k: round(v, 2) for k, v in timings.items()},
    )


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    raise HTTPException(501, "Not implemented yet")
