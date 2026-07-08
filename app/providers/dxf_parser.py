"""Deterministic DXF parsing (research/03 §2: when the upload is a real CAD file,
parsing beats vision — entities carry exact coordinates and real dimension values).

Strategy:
- outline: the largest closed LWPOLYLINE/POLYLINE in modelspace (annotation-ish
  layers skipped), simplified to ≤ 16 vertices;
- dimensions: DIMENSION entities' actual measurements, plus TEXT/MTEXT that look
  like measurements, placed at their true positions;
- scale: exact from the $INSUNITS header — no AI, no calibration. Unitless files
  are handled honestly: geometry is still exact, but the user must calibrate.

Output is normalized into the same canvas-fraction space the vision path uses,
plus `m_per_px` so `finalize()` can reconstruct exact meters.
"""

from __future__ import annotations

import io
import math
import re

from ezdxf import recover
from shapely.geometry import Polygon

CANVAS_W, CANVAS_H = 720.0, 540.0
MARGIN = 0.12  # fraction of canvas kept clear around the drawing

# $INSUNITS → meters per drawing unit (0 = unitless)
INSUNITS_TO_M = {1: 0.0254, 2: 0.3048, 3: 1609.34, 4: 0.001, 5: 0.01, 6: 1.0, 7: 1000.0}
INSUNITS_LABEL = {1: "inches", 2: "feet", 3: "miles", 4: "millimeters", 5: "centimeters",
                  6: "meters", 7: "kilometers"}

SKIP_LAYER_HINTS = ("DIM", "TEXT", "ANNO", "TITLE", "HATCH", "AXIS", "GRID")
MEASUREMENT_TEXT = re.compile(r"^\s*~?\d{1,6}([.,]\d{1,3})?\s*(m|mm|cm|ft|'|\")?\s*$")


class DxfUnavailable(Exception):
    pass


def _closed_polylines(msp):
    for entity in msp:
        kind = entity.dxftype()
        if kind not in ("LWPOLYLINE", "POLYLINE"):
            continue
        layer = (entity.dxf.layer or "").upper()
        if any(hint in layer for hint in SKIP_LAYER_HINTS):
            continue
        if kind == "LWPOLYLINE":
            if not entity.closed:
                continue
            points = [(p[0], p[1]) for p in entity.get_points()]
        else:
            if not entity.is_closed:
                continue
            points = [(v.dxf.location.x, v.dxf.location.y) for v in entity.vertices]
        if len(points) >= 3:
            yield points


def parse(content: bytes) -> dict:
    try:
        doc, _auditor = recover.read(io.BytesIO(content))
    except Exception as exc:
        raise DxfUnavailable(f"unreadable DXF: {exc}") from exc

    insunits = int(doc.header.get("$INSUNITS", 0) or 0)
    unit_m = INSUNITS_TO_M.get(insunits)
    units_known = unit_m is not None

    msp = doc.modelspace()
    candidates = []
    for points in _closed_polylines(msp):
        poly = Polygon(points)
        if poly.is_valid and poly.area > 0:
            candidates.append(poly)
    if not candidates:
        raise DxfUnavailable("no closed outline polyline found in modelspace")
    outline = max(candidates, key=lambda p: p.area)
    outline = outline.simplify(max(outline.length / 400.0, 1e-9))
    verts = list(outline.exterior.coords)[:-1]
    if len(verts) > 16:
        outline = outline.simplify(outline.length / 100.0)
        verts = list(outline.exterior.coords)[:-1][:16]

    # Fit into canvas-fraction space, preserving aspect.
    minx, miny, maxx, maxy = outline.bounds
    width_u, height_u = maxx - minx, maxy - miny
    if width_u <= 0 or height_u <= 0:
        raise DxfUnavailable("degenerate outline")
    scale_px = min(CANVAS_W * (1 - 2 * MARGIN) / width_u, CANVAS_H * (1 - 2 * MARGIN) / height_u)
    off_x = (CANVAS_W - width_u * scale_px) / 2
    off_y = (CANVAS_H - height_u * scale_px) / 2

    def to_fraction(x: float, y: float) -> tuple[float, float]:
        # DXF y grows up; canvas y grows down. Clamped so labels placed outside
        # the outline (dimension offsets) stay visible on the canvas.
        px = off_x + (x - minx) * scale_px
        py = off_y + (maxy - y) * scale_px
        return (round(min(0.98, max(0.02, px / CANVAS_W)), 4),
                round(min(0.98, max(0.02, py / CANVAS_H)), 4))

    outline_fractions = [to_fraction(x, y) for x, y in verts]

    # Dimensions: real DIMENSION entities first, measurement-looking text second.
    dimensions = []
    for entity in msp:
        if entity.dxftype() == "DIMENSION":
            try:
                value_u = float(entity.dxf.actual_measurement)
            except Exception:
                continue
            if value_u <= 0:
                continue
            pos = getattr(entity.dxf, "text_midpoint", None) or getattr(entity.dxf, "defpoint", None)
            if pos is None:
                continue
            if units_known:
                text = f"{value_u * unit_m:.2f} m".replace(".00 ", " ")
            else:
                text = f"{value_u:g}"
            fx, fy = to_fraction(pos[0], pos[1])
            dimensions.append({"text": text, "status": "matched", "fx": fx, "fy": fy})
        elif entity.dxftype() in ("TEXT", "MTEXT"):
            raw = (entity.dxf.text if entity.dxftype() == "TEXT" else entity.text) or ""
            if MEASUREMENT_TEXT.match(raw.strip()):
                pos = entity.dxf.insert
                fx, fy = to_fraction(pos[0], pos[1])
                dimensions.append({"text": raw.strip()[:24], "status": "matched", "fx": fx, "fy": fy})
    dimensions = dimensions[:8]

    m_per_px = (unit_m / scale_px) if units_known else None
    footprint_m2 = outline.area * unit_m * unit_m if units_known else 0.0

    return {
        "outline_fractions": outline_fractions,
        "dimensions": dimensions,
        "footprint_m2": round(footprint_m2, 1),
        "m_per_px": m_per_px,
        "units_label": INSUNITS_LABEL.get(insunits, "no units set"),
        "units_known": units_known,
    }
