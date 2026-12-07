"""Observable OCR cells, screens, and native GUI actions."""
from dataclasses import dataclass, field
from pathlib import Path
import math


@dataclass
class OCRCell:
    id: int
    text: str
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float = 1.0


@dataclass
class Observation:
    id: str
    order: int
    source_step: int
    cells: list[OCRCell]
    width: int = 1080
    height: int = 2340
    image_path: Path | None = None
    mask_bands: list[tuple[float, float]] = field(default_factory=list)
    visual_signature: str | None = None
    # None disables temporal inference; records may be filtered or nonadjacent.
    previous_id: str | None = None
    keyboard_filter: dict | None = None


@dataclass
class ActionEvent:
    id: str
    action_type: str
    source_step: int
    xy: tuple[float, float] | None = None
    before_obs_id: str | None = None
    after_obs_id: str | None = None
    alignment: str = "unknown"
    observed_at_id: str | None = None
    typed_text: str | None = None


@dataclass
class Cell(OCRCell):
    polygon: tuple = ()
    line_height: float = 0.0


def polygon_height(polygon, width, height):
    """Line side lengths in pixels / screenshot height, including narrow digits."""
    points = [(p[0] * width, p[1] * height) for p in polygon]
    return (math.dist(points[0], points[3]) + math.dist(points[1], points[2])) / (
        2 * height
    )
