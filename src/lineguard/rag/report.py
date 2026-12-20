"""Turn a detection into a search query and a maintenance report with citations."""

from __future__ import annotations

from dataclasses import dataclass

LOW_CONFIDENCE = 0.5


@dataclass
class Detection:
    cls: str
    confidence: float
    # box in normalized coordinates
    x1: float
    y1: float
    x2: float
    y2: float


def describe_position(d: Detection) -> str:
    cx, cy = (d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2
    vert = "upper" if cy < 1 / 3 else "lower" if cy > 2 / 3 else "middle"
    horiz = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "center"
    return "center" if (vert, horiz) == ("middle", "center") else f"{vert}-{horiz}"


def detection_to_query(d: Detection) -> str:
    # NEU-DET has no physical scale, so only relative size
    area = max(0.0, d.x2 - d.x1) * max(0.0, d.y2 - d.y1)
    name = d.cls.replace("_", " ")
    return (
        f"{name} defect on steel surface, {describe_position(d)}, "
        f"covering about {area:.0%} of the inspected area. "
        f"Probable causes of {name} and recommended maintenance and corrective actions."
    )


def validate_citations(cited: list[str], retrieved: list[str]) -> list[str]:
    # citations that point to chunks which were never retrieved
    allowed = set(retrieved)
    return [c for c in cited if c not in allowed]


def generate_report(detection: Detection) -> dict:
    raise NotImplementedError
