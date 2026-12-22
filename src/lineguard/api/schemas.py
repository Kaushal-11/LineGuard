from __future__ import annotations

from pydantic import BaseModel, Field


class BoxOut(BaseModel):
    cls: str
    confidence: float = Field(ge=0, le=1)
    xyxy: list[float] = Field(min_length=4, max_length=4)
    # retrieval query for the maintenance assistant
    query: str | None = None


class InspectResponse(BaseModel):
    image_size: list[int] = Field(min_length=2, max_length=2)  # width, height
    detections: list[BoxOut] = []
    anomaly_score: float | None = None
    anomaly_heatmap_png_b64: str | None = None
    report: dict | None = None
    timings_ms: dict[str, float] = {}


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    page_start: int
    page_end: int


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation] = []
