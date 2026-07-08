"""RoofModel v1 — the single contract between input providers, the editor and the engines.

All coordinates are meters in a local site frame: x grows east, y grows north,
origin at the building's south-west corner. Both input paths (satellite and
drawing) emit this same structure; the engines only ever read it.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field

Point = tuple[float, float]

ObstructionType = Literal["chimney", "vent", "skylight", "ac_unit"]
ValueSource = Literal["3d_data", "preset", "user"]


class SourceInfo(BaseModel):
    type: Literal["satellite", "drawing", "manual"]
    provider: str = "mock"
    imagery_date: str | None = None
    imagery_quality: Literal["high", "medium", "base"] | None = None
    confidence: float | None = None
    scale_provenance: str | None = None


class Building(BaseModel):
    storeys: int = 2
    height_m: float | None = None
    height_source: Literal["estimated", "user", "3d_data"] = "estimated"

    @property
    def effective_height_m(self) -> float:
        return self.height_m if self.height_m is not None else self.storeys * 3.0


class RoofFace(BaseModel):
    id: str
    name: str
    polygon: list[Point] = Field(min_length=3)  # plan view, meters
    tilt_deg: float = 22.0
    azimuth_deg: float = 180.0  # 180 = south-facing
    tilt_source: ValueSource = "preset"
    human_reviewed: bool = False
    plan_area_m2: float | None = None      # recomputed server-side
    surface_area_m2: float | None = None   # plan / cos(tilt)


class Obstruction(BaseModel):
    id: str
    type: ObstructionType
    face_id: str
    polygon: list[Point] = Field(min_length=3)  # plan view, meters
    clearance_m: float = 0.3


class Constraints(BaseModel):
    edge_setback_m: float = 0.46
    ridge_setback_m: float = 0.46
    panel_gap_m: float = 0.02


class DrawingRef(BaseModel):
    """World placement (plan-view meters) of the uploaded drawing image, so the
    editor can show that same drawing as the backdrop with the roof faces
    overlaid — continuity from the calibration screen. Axis-aligned, north-up."""
    cx: float
    cy: float
    width_m: float
    height_m: float


class RoofModel(BaseModel):
    schema_version: str = "1.0"
    source: SourceInfo
    building: Building = Building()
    faces: list[RoofFace]
    obstructions: list[Obstruction] = []
    constraints: Constraints = Constraints()
    drawing_ref: DrawingRef | None = None  # set only on the drawing-upload path

    def face_by_id(self, face_id: str) -> RoofFace | None:
        return next((f for f in self.faces if f.id == face_id), None)


# ---------- layout ----------

PanelOrientation = Literal["portrait", "landscape", "auto"]


class PanelProduct(BaseModel):
    watts: int = 440
    length_m: float = 1.76  # long side
    width_m: float = 1.13   # short side
    label: str = "440 W · 1.76 × 1.13 m — standard"


PANEL_PRODUCTS: dict[int, PanelProduct] = {
    400: PanelProduct(watts=400, length_m=1.72, width_m=1.13, label="400 W · 1.72 × 1.13 m — value"),
    440: PanelProduct(watts=440, length_m=1.76, width_m=1.13, label="440 W · 1.76 × 1.13 m — standard"),
    470: PanelProduct(watts=470, length_m=1.81, width_m=1.13, label="470 W · 1.81 × 1.13 m — premium"),
}


class LayoutOptions(BaseModel):
    panel_watts: int = 440
    orientation: PanelOrientation = "auto"
    excluded_panel_ids: list[str] = []
    target_count: int | None = None  # None = fill to max
    region: str = "us-or"
    monthly_bill: float | None = None


class PanelPlacement(BaseModel):
    id: str
    face_id: str
    corners: list[Point]  # 4 plan-view corner points, meters
    orientation: Literal["portrait", "landscape"]
    active: bool = True


class FaceLayout(BaseModel):
    face_id: str
    max_panels: int
    orientation: Literal["portrait", "landscape"]
    sun_factor: float  # 0..1 orientation-derived yield factor


class LayoutResult(BaseModel):
    placements: list[PanelPlacement]
    faces: list[FaceLayout]
    max_panels: int
    active_panels: int
    recommended_panels: int
    system_kw: float
    yearly_kwh: float
    bill_coverage_pct: int
    panel: PanelProduct


# ---------- quote ----------

class QuoteRequest(BaseModel):
    roof_model: RoofModel
    options: LayoutOptions
    tier: Literal["good", "better", "best"] = "better"


class LineItem(BaseModel):
    id: str
    label: str
    value_display: str
    formula: str
    negative: bool = False


class Quote(BaseModel):
    tier: str
    tier_blurb: str
    currency: str
    net_price: float
    net_price_display: str
    line_items: list[LineItem]
    region_label: str
    region_config_version: str
    layout: LayoutResult


def polygon_area(points: list[Point]) -> float:
    """Shoelace area (abs), meters²."""
    n = len(points)
    s = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def recompute_areas(model: RoofModel) -> RoofModel:
    """Server-side truth: plan area from geometry, surface area via tilt."""
    for f in model.faces:
        f.plan_area_m2 = round(polygon_area(f.polygon), 1)
        f.surface_area_m2 = round(f.plan_area_m2 / math.cos(math.radians(f.tilt_deg)), 1)
    return model
