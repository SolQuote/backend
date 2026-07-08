"""Option B satellite fidelity: Solar API `dataLayers` (roof mask + DSM GeoTIFFs)
refine the Option-A draft into true roof geometry.

What this adds over the segment rectangles:
- the real roof outline, vectorized from the building mask,
- faces = each segment's extent clipped to that outline,
- obstruction *hints* from DSM residuals above each segment's fitted plane
  (hints only — the user still owns the list, per risk R3),
- measured building height (median roof DSM minus median surrounding ground).

The rasters arrive in a projected UTM CRS at ~0.1 m/px; geometry is processed in
that CRS and converted to the model's local meter frame (via lon/lat) only at
the end, so it stays consistent with the frontend's imagery math. Any failure
anywhere raises — the caller keeps the Option-A draft.
"""

from __future__ import annotations

import math

import httpx
import numpy as np
import rasterio
from rasterio import features as rio_features
from rasterio.io import MemoryFile
from rasterio.warp import transform as warp_transform
from shapely import affinity
from shapely.geometry import Polygon, mapping, shape

from .. import config
from ..schemas import Obstruction, Point, RoofModel, recompute_areas
from . import geo
from .google_solar import CENTER_M

DATA_LAYERS_URL = "https://solar.googleapis.com/v1/dataLayers:get"
METERS_PER_DEG_LAT = 111320.0

BUMP_THRESHOLD_M = 0.35     # DSM residual above the segment plane that counts as a bump
BUMP_AREA_RANGE = (0.15, 8.0)
MAX_HINTS = 8
FACE_EXPAND = 1.30          # segment rects grow before clipping to the outline


class HdUnavailable(Exception):
    pass


# ---------- raster fetching ----------

def _radius_m(insights: dict) -> float:
    box_ = insights.get("boundingBox")
    if not box_:
        return 25.0
    sw, ne = box_["sw"], box_["ne"]
    lat_mid = (sw["latitude"] + ne["latitude"]) / 2
    w = (ne["longitude"] - sw["longitude"]) * METERS_PER_DEG_LAT * math.cos(math.radians(lat_mid))
    h = (ne["latitude"] - sw["latitude"]) * METERS_PER_DEG_LAT
    return min(max(math.hypot(w, h) / 2 + 8.0, 15.0), 50.0)


def fetch_rasters(lat: float, lng: float, radius_m: float) -> dict:
    """Returns mask/dsm numpy arrays plus the affine transform and CRS — and the
    RGB aerial (the imagery the roof data was measured from), used as the
    perfectly-aligned editor backdrop."""
    with httpx.Client(timeout=20.0) as client:
        resp = client.get(DATA_LAYERS_URL, params={
            "location.latitude": f"{lat:.7f}", "location.longitude": f"{lng:.7f}",
            "radiusMeters": f"{radius_m:.0f}", "view": "IMAGERY_LAYERS",
            "requiredQuality": "MEDIUM", "key": config.GOOGLE_MAPS_API_KEY,
        })
        if resp.status_code == 404:
            raise HdUnavailable("no data layers at this location")
        resp.raise_for_status()
        layers = resp.json()
        out: dict = {}
        for name, key in (("maskUrl", "mask"), ("dsmUrl", "dsm"), ("rgbUrl", "rgb")):
            if name not in layers:
                if key == "rgb":
                    continue  # optional nicety, not required for HD geometry
                raise HdUnavailable(f"dataLayers response missing {name}")
            data = client.get(layers[name] + "&key=" + config.GOOGLE_MAPS_API_KEY, timeout=30.0).content
            with MemoryFile(data) as mf, mf.open() as src:
                if key == "rgb":
                    out["rgb"] = src.read()[:3].astype("uint8")
                    out["rgb_transform"] = src.transform
                else:
                    out[key] = src.read(1)
                    out["transform"] = src.transform
                out["crs"] = src.crs
    return out


# ---------- pure geometry helpers (unit-tested on synthetic arrays) ----------

def building_outline(mask: np.ndarray, transform, center_xy: tuple[float, float]) -> Polygon:
    """Vectorize the roof mask and pick the building nearest the requested center."""
    roof = (mask == 1).astype(np.uint8)
    candidates = []
    for geom, value in rio_features.shapes(roof, mask=roof.astype(bool), transform=transform):
        if value != 1:
            continue
        poly = shape(geom)
        if poly.area < 6.0:
            continue
        candidates.append(poly)
    if not candidates:
        raise HdUnavailable("no roof polygons in mask")
    from shapely.geometry import Point as ShapelyPoint
    center = ShapelyPoint(*center_xy)
    best = min(candidates, key=lambda p: p.distance(center))
    if best.distance(center) > 12.0:
        raise HdUnavailable("mask building too far from requested center")
    return best.simplify(0.15)


def _erode(binary: np.ndarray, iterations: int = 3) -> np.ndarray:
    out = binary.copy()
    for _ in range(iterations):
        out = (out & np.roll(out, 1, 0) & np.roll(out, -1, 0)
               & np.roll(out, 1, 1) & np.roll(out, -1, 1))
    return out


def obstruction_hints(dsm: np.ndarray, mask: np.ndarray, transform,
                      faces_xy: list[tuple[Polygon, dict]]) -> list[tuple[Polygon, str]]:
    """DSM residuals above each segment's plane → small bump polygons."""
    rows, cols = dsm.shape
    xs = transform.c + (np.arange(cols) + 0.5) * transform.a
    ys = transform.f + (np.arange(rows) + 0.5) * transform.e
    grid_x, grid_y = np.meshgrid(xs, ys)

    bump = np.zeros(dsm.shape, dtype=bool)
    for poly, seg in faces_xy:
        plane_h = seg.get("planeHeightAtCenterMeters")
        cx, cy = seg["_center_xy"]
        if plane_h is None:
            continue
        face_px = rio_features.geometry_mask([mapping(poly)], dsm.shape, transform, invert=True)
        face_px = _erode(face_px & (mask == 1), 3)
        az = math.radians(seg.get("azimuthDegrees", 180.0))
        ux, uy = math.sin(az), math.cos(az)
        expected = plane_h - math.tan(math.radians(seg.get("pitchDegrees", 20.0))) * (
            (grid_x - cx) * ux + (grid_y - cy) * uy)
        bump |= face_px & ((dsm - expected) > BUMP_THRESHOLD_M)

    hints: list[tuple[Polygon, str]] = []
    for geom, value in rio_features.shapes(bump.astype(np.uint8), mask=bump, transform=transform):
        if value != 1:
            continue
        poly = shape(geom)
        if not (BUMP_AREA_RANGE[0] <= poly.area <= BUMP_AREA_RANGE[1]):
            continue
        kind = "vent" if poly.area < 0.5 else ("chimney" if poly.area < 2.5 else "ac_unit")
        hints.append((poly.simplify(0.08), kind))
    hints.sort(key=lambda h: -h[0].area)
    return hints[:MAX_HINTS]


def measure_height(dsm: np.ndarray, mask: np.ndarray, transform, outline: Polygon) -> float | None:
    roof_px = rio_features.geometry_mask([mapping(outline)], dsm.shape, transform, invert=True)
    ring = outline.buffer(6.0).difference(outline.buffer(1.5))
    ring_px = rio_features.geometry_mask([mapping(ring)], dsm.shape, transform, invert=True)
    ground_px = ring_px & (mask == 0)
    if roof_px.sum() < 20 or ground_px.sum() < 50:
        return None
    height = float(np.median(dsm[roof_px]) - np.median(dsm[ground_px]))
    return round(height, 1) if 2.2 <= height <= 25.0 else None


# ---------- coordinate plumbing ----------

def _lonlat_to_local(coords, anchor: dict) -> list[Point]:
    cos_lat = math.cos(math.radians(anchor["lat"]))
    return [(round((lng - anchor["lng"]) * METERS_PER_DEG_LAT * cos_lat, 2),
             round((lat - anchor["lat"]) * METERS_PER_DEG_LAT, 2)) for lng, lat in coords]


def _local_to_lonlat(coords: list[Point], anchor: dict):
    cos_lat = math.cos(math.radians(anchor["lat"]))
    return [(anchor["lng"] + x / (METERS_PER_DEG_LAT * cos_lat),
             anchor["lat"] + y / METERS_PER_DEG_LAT) for x, y in coords]


def _reproject_poly(poly: Polygon, src_crs, dst_crs) -> Polygon:
    xs, ys = zip(*poly.exterior.coords)
    tx, ty = warp_transform(src_crs, dst_crs, list(xs), list(ys))
    return Polygon(zip(tx, ty))


# ---------- the enhancement ----------

def enhance(insights: dict, model: RoofModel, anchor: dict,
            project_id: str | None = None) -> tuple[RoofModel, dict]:
    center = insights["center"]
    radius = _radius_m(insights)
    rasters = fetch_rasters(center["latitude"], center["longitude"], radius)
    mask, dsm, transform, crs = rasters["mask"], rasters["dsm"], rasters["transform"], rasters["crs"]

    # Register the RGB backdrop immediately: even if geometry refinement fails
    # below, the perfectly-aligned imagery is already a win for the editor.
    if project_id and "rgb" in rasters:
        geo.register_project_raster(project_id, rasters["rgb"], rasters["rgb_transform"], crs)

    # Building center and segment centers in the raster CRS.
    def to_raster_xy(lat: float, lng: float) -> tuple[float, float]:
        tx, ty = warp_transform("EPSG:4326", crs, [lng], [lat])
        return tx[0], ty[0]

    outline = building_outline(mask, transform, to_raster_xy(center["latitude"], center["longitude"]))

    segments = insights.get("solarPotential", {}).get("roofSegmentStats", [])
    seg_by_face: dict[str, dict] = {}
    for face in model.faces:
        idx = int(face.id.split("-")[1])
        seg = dict(segments[idx])
        seg_center = seg.get("center", {})
        seg["_center_xy"] = to_raster_xy(seg_center.get("latitude", center["latitude"]),
                                         seg_center.get("longitude", center["longitude"]))
        seg_by_face[face.id] = seg

    # Faces: expand each Option-A rectangle, reproject to raster CRS, clip to the outline.
    clipped: list[tuple[str, Polygon]] = []
    for face in sorted(model.faces, key=lambda f: -(f.plan_area_m2 or 0)):
        rect_lonlat = Polygon(_local_to_lonlat(face.polygon, anchor))
        rect_xy = _reproject_poly(rect_lonlat, "EPSG:4326", crs)
        grown = affinity.scale(rect_xy, xfact=FACE_EXPAND, yfact=FACE_EXPAND, origin=rect_xy.centroid)
        piece = grown.intersection(outline)
        for prior_id, prior in clipped:
            piece = piece.difference(prior)
        if piece.is_empty:
            continue
        if piece.geom_type == "MultiPolygon":
            piece = max(piece.geoms, key=lambda g: g.area)
        if piece.area < 1.5:
            continue
        clipped.append((face.id, piece.simplify(0.12)))
    if not clipped:
        raise HdUnavailable("outline clipping produced no usable faces")

    faces_for_hints = [(poly, seg_by_face[face_id]) for face_id, poly in clipped]
    hints = obstruction_hints(dsm, mask, transform, faces_for_hints)
    height = measure_height(dsm, mask, transform, outline)

    # Write back into the model, converting raster CRS → lon/lat → local meters.
    kept_ids = {face_id for face_id, _ in clipped}
    model.faces = [f for f in model.faces if f.id in kept_ids]
    for face_id, poly in clipped:
        face = model.face_by_id(face_id)
        lonlat = _reproject_poly(poly, crs, "EPSG:4326")
        face.polygon = _lonlat_to_local([(x, y) for x, y in lonlat.exterior.coords[:-1]], anchor)

    model.obstructions = []
    face_polys = {face_id: Polygon(model.face_by_id(face_id).polygon) for face_id, _ in clipped}
    for i, (poly, kind) in enumerate(hints):
        lonlat = _reproject_poly(poly, crs, "EPSG:4326")
        local = _lonlat_to_local([(x, y) for x, y in lonlat.exterior.coords[:-1]], anchor)
        hint_poly = Polygon(local)
        owner = max(face_polys, key=lambda fid: face_polys[fid].intersection(hint_poly).area,
                    default=None)
        if owner is None or face_polys[owner].intersection(hint_poly).area <= 0:
            continue
        model.obstructions.append(Obstruction(
            id=f"hint-{kind}-{i}", type=kind, face_id=owner,  # type: ignore[arg-type]
            polygon=local, clearance_m=0.3,
        ))

    if height is not None:
        model.building.height_m = height
        model.building.height_source = "3d_data"
        model.building.storeys = max(1, round(height / 3.2))

    # Re-center: the outline-derived building can be larger/offset relative to
    # the Option-A framing. Translate the model so its bbox center sits at
    # CENTER_M and shift the anchor the opposite way — world position unchanged,
    # canvas framing restored.
    xs = [p[0] for f in model.faces for p in f.polygon]
    ys = [p[1] for f in model.faces for p in f.polygon]
    dx = CENTER_M[0] - (min(xs) + max(xs)) / 2
    dy = CENTER_M[1] - (min(ys) + max(ys)) / 2
    if abs(dx) > 0.01 or abs(dy) > 0.01:
        shift = lambda poly: [(round(x + dx, 2), round(y + dy, 2)) for x, y in poly]
        for f in model.faces:
            f.polygon = shift(f.polygon)
        for o in model.obstructions:
            o.polygon = shift(o.polygon)
        cos_lat = math.cos(math.radians(anchor["lat"]))
        anchor = {**anchor,
                  "lat": anchor["lat"] - dy / METERS_PER_DEG_LAT,
                  "lng": anchor["lng"] - dx / (METERS_PER_DEG_LAT * cos_lat)}

    model.source.provider = "google-solar-api-hd"
    return recompute_areas(model), anchor
