"""Deterministic panel-layout engine.

Approach (research/04 §7): work in the roof plane, not the plan view.
For each face:
  1. rotate the plan polygon so the fall line (azimuth direction) points down the +Y axis,
  2. stretch Y by 1/cos(tilt) to get true roof-plane geometry,
  3. usable = polygon.buffer(-edge_setback) minus every obstruction buffered by its clearance,
  4. grid-fill with panel rectangles — portrait and landscape, each swept over a 3x3
     grid-phase offset — keep the best,
  5. transform placements back to plan view for rendering.

Pure geometry: same model in, same layout out. No ML anywhere in this module.
"""

from __future__ import annotations

import math

from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from ..schemas import (
    PANEL_PRODUCTS,
    FaceLayout,
    LayoutOptions,
    LayoutResult,
    PanelPlacement,
    RoofFace,
    RoofModel,
)

OFFSET_PHASES = (0.0, 1.0 / 3.0, 2.0 / 3.0)
# Mounting tolerance for the fit test: real segments carry sub-degree residual
# tilt and centimeter rounding; a few-mm clip at a cell corner must not reject a
# panel that racking hardware would absorb. Well under obstruction clearances.
FIT_TOL = 0.02


def sun_factor(azimuth_deg: float, hemisphere: str = "north") -> float:
    """Yield factor by face orientation. Equator-facing = 1.0, east/west ~0.8, poleward ~0.62.

    Documented deterministic approximation (cosine falloff, floored) — a real
    deployment swaps this for PVWatts/PVGIS per research/04 §5.
    """
    equator = 180.0 if hemisphere == "north" else 0.0
    dev = abs((azimuth_deg - equator + 180) % 360 - 180)  # 0..180
    return round(max(0.62, math.cos(math.radians(dev * 0.55))), 2)


def _grid_rotations(face: RoofFace) -> list[float]:
    """Candidate grid angles: the fall line (from azimuth) and the face's longest
    edge (research/04 §7 tries both). Real eaves are usually a degree or two off
    the reported azimuth; aligning to the edge recovers the cells a skewed grid
    clips at the boundary. The tilt stretch along a near-fall-line axis differs by
    cos(delta) — negligible for the few degrees involved.
    """
    azimuth_rotation = face.azimuth_deg - 180.0
    longest, edge_angle = 0.0, 0.0
    pts = face.polygon
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        length = math.hypot(x2 - x1, y2 - y1)
        if length > longest:
            longest = length
            edge_angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
    # Rotation that makes the longest edge axis-aligned, normalized to (-45, 45]
    # so near-horizontal edges (including slightly negative angles) stay near 0
    # instead of flipping 90 degrees.
    edge_rotation = ((-edge_angle + 45.0) % 90.0) - 45.0
    rotations = [azimuth_rotation]
    if abs(((edge_rotation - azimuth_rotation) + 180) % 360 - 180) > 0.1:
        rotations.append(edge_rotation)
    return rotations


def pack_face(
    face: RoofFace,
    model: RoofModel,
    panel_l: float,
    panel_w: float,
    orientation: str,
) -> list[tuple[list[tuple[float, float]], str]]:
    """Best packing for one face. Returns [(plan-view corner points, orientation), ...]."""
    plan = Polygon(face.polygon)
    if not plan.is_valid or plan.is_empty:
        return []
    stretch = 1.0 / math.cos(math.radians(face.tilt_deg))
    origin = plan.centroid
    gap = model.constraints.panel_gap_m
    orientations = ["portrait", "landscape"] if orientation == "auto" else [orientation]

    best_cells: list = []
    best_orient = "portrait"
    best_rotation = 0.0
    for rotation in _grid_rotations(face):
        def to_plane(g, rot=rotation):
            g = affinity.rotate(g, rot, origin=origin)
            return affinity.scale(g, xfact=1.0, yfact=stretch, origin=origin)

        surface = to_plane(plan)
        usable = surface.buffer(-model.constraints.edge_setback_m, join_style="mitre")
        obs = [
            to_plane(Polygon(o.polygon)).buffer(o.clearance_m)
            for o in model.obstructions
            if o.face_id == face.id
        ]
        if obs:
            usable = usable.difference(unary_union(obs))
        if usable.is_empty:
            continue

        minx, miny, maxx, maxy = usable.bounds
        for orient in orientations:
            w, h = (panel_w, panel_l) if orient == "portrait" else (panel_l, panel_w)
            pitch_x, pitch_y = w + gap, h + gap
            for phase_x in OFFSET_PHASES:
                for phase_y in OFFSET_PHASES:
                    placed = []
                    y = miny + phase_y * pitch_y
                    while y + h <= maxy + 1e-9:
                        x = minx + phase_x * pitch_x
                        while x + w <= maxx + 1e-9:
                            if box(x + FIT_TOL, y + FIT_TOL,
                                   x + w - FIT_TOL, y + h - FIT_TOL).within(usable):
                                placed.append(box(x, y, x + w, y + h))
                            x += pitch_x
                        y += pitch_y
                    if len(placed) > len(best_cells):
                        best_cells, best_orient, best_rotation = placed, orient, rotation

    result = []
    for cell in best_cells:
        plan_cell = affinity.rotate(
            affinity.scale(cell, xfact=1.0, yfact=1.0 / stretch, origin=origin),
            -best_rotation, origin=origin,
        )
        corners = [(round(px, 3), round(py, 3)) for px, py in list(plan_cell.exterior.coords)[:4]]
        result.append((corners, best_orient))
    return result


def compute_layout(model: RoofModel, options: LayoutOptions) -> LayoutResult:
    panel = PANEL_PRODUCTS.get(options.panel_watts, PANEL_PRODUCTS[440])
    hemisphere = "south" if options.region.startswith("au") else "north"

    placements: list[PanelPlacement] = []
    face_layouts: list[FaceLayout] = []
    # Sunniest faces first, so target counts fill the best roof area before the worst.
    ordered = sorted(model.faces, key=lambda f: -sun_factor(f.azimuth_deg, hemisphere))
    for f in ordered:
        packed = pack_face(f, model, panel.length_m, panel.width_m, options.orientation)
        sf = sun_factor(f.azimuth_deg, hemisphere)
        face_layouts.append(FaceLayout(
            face_id=f.id, max_panels=len(packed),
            orientation=packed[0][1] if packed else "portrait", sun_factor=sf,
        ))
        for i, (corners, orient) in enumerate(packed):
            placements.append(PanelPlacement(
                id=f"{f.id}:{i}", face_id=f.id, corners=corners, orientation=orient,
            ))

    max_panels = len(placements)

    # Recommended size: cover the bill at the region's specific yield (research/04 §6).
    from .quote import REGIONS  # local import to avoid cycle
    region = REGIONS.get(options.region, REGIONS["us-or"])
    recommended = max_panels
    if options.monthly_bill:
        yearly_kwh_needed = options.monthly_bill * 12 / region["tariff_kwh"]
        kw_needed = yearly_kwh_needed / region["specific_yield_kwh_per_kw"]
        recommended = min(max_panels, max(4, math.ceil(kw_needed * 1000 / panel.watts)))

    # Active set: the first `target` placements (sunniest-first order) form the
    # selection window; exclusions remove panels from it without backfilling, so
    # clicking a panel off visibly lowers the count (design behavior).
    target = options.target_count if options.target_count is not None else recommended
    target = max(0, min(target, max_panels))
    excluded = set(options.excluded_panel_ids)
    active = 0
    for i, p in enumerate(placements):
        p.active = i < target and p.id not in excluded
        if p.active:
            active += 1

    sf_by_face = {fl.face_id: fl.sun_factor for fl in face_layouts}
    system_kw = active * panel.watts / 1000.0
    yearly = sum(
        panel.watts / 1000.0 * region["specific_yield_kwh_per_kw"] * sf_by_face[p.face_id]
        for p in placements if p.active
    )
    coverage = 0
    if options.monthly_bill:
        usage = options.monthly_bill * 12 / region["tariff_kwh"]
        coverage = min(100, round(yearly / usage * 100))

    return LayoutResult(
        placements=placements, faces=face_layouts,
        max_panels=max_panels, active_panels=active, recommended_panels=recommended,
        system_kw=round(system_kw, 2), yearly_kwh=round(yearly),
        bill_coverage_pct=coverage, panel=panel,
    )
