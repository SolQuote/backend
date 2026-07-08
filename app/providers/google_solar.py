"""Real satellite extraction: Google Solar API `buildingInsights` → RoofModel draft.

This replaces the mock when GOOGLE_MAPS_API_KEY is configured. Design notes
(research/01): the API returns roof-segment *planes* — pitch, azimuth, area,
center, bounding box — not clean vector polygons and no labeled obstructions.
This adapter builds oriented rectangles from each segment (plan-area-scaled,
axis-aligned to the segment's fall line), which is exactly the draft-quality
geometry our editor is designed to let a human correct. Obstructions stay
user-owned (risk R3). Precision beyond this (mask + DSM vectorization via
`dataLayers`) is the documented month-2 upgrade.
"""

from __future__ import annotations

import math

import httpx

from .. import config
from ..schemas import Building, Constraints, RoofFace, RoofModel, SourceInfo, recompute_areas

ENDPOINT = "https://solar.googleapis.com/v1/buildingInsights:findClosest"
METERS_PER_DEG_LAT = 111320.0
# Where the building center should land in the local meter frame (matches the
# canvas framing the frontend uses for the demo building).
CENTER_M = (8.25, 3.4)
MAX_FACES = 6

MONTHS = ["", "January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]


class NotCovered(Exception):
    """Solar API has no building meeting the required quality at this location."""


def building_insights(lat: float, lng: float, required_quality: str = "MEDIUM") -> dict:
    params = {
        "location.latitude": f"{lat:.7f}",
        "location.longitude": f"{lng:.7f}",
        "requiredQuality": required_quality,
        "key": config.GOOGLE_MAPS_API_KEY,
    }
    with httpx.Client(timeout=10.0) as client:
        resp = client.get(ENDPOINT, params=params)
    if resp.status_code == 404:
        raise NotCovered(f"no coverage at {lat:.5f},{lng:.5f}")
    resp.raise_for_status()
    return resp.json()


def _to_meters(lat: float, lng: float, anchor: dict) -> tuple[float, float]:
    x = (lng - anchor["lng"]) * METERS_PER_DEG_LAT * math.cos(math.radians(anchor["lat"]))
    y = (lat - anchor["lat"]) * METERS_PER_DEG_LAT
    return x, y


def _face_name(azimuth: float, taken: set[str]) -> str:
    buckets = [(45, "North"), (135, "East"), (225, "South"), (315, "West"), (360, "North")]
    base = next(label for limit, label in buckets if azimuth % 360 < limit)
    name = f"{base} face"
    n = 2
    while name in taken:
        name = f"{base} face {n}"
        n += 1
    taken.add(name)
    return name


def _segment_polygon(seg: dict, anchor: dict) -> list[tuple[float, float]] | None:
    """Oriented rectangle for one roof segment: axes from the fall line (azimuth),
    extents from the bounding box, scaled so plan area matches the API's stats."""
    stats = seg.get("stats", {})
    center = seg.get("center")
    bbox = seg.get("boundingBox")
    if not center or not bbox:
        return None
    plan_area = stats.get("groundAreaMeters2") or (
        (stats.get("areaMeters2") or 0) * math.cos(math.radians(seg.get("pitchDegrees", 20)))
    )
    if plan_area < 1.5:
        return None

    az = math.radians(seg.get("azimuthDegrees", 180.0))
    u = (math.sin(az), math.cos(az))          # downhill direction in plan (x=east, y=north)
    v = (math.cos(az), -math.sin(az))         # cross-slope direction

    sw, ne = bbox["sw"], bbox["ne"]
    corners_ll = [(sw["latitude"], sw["longitude"]), (sw["latitude"], ne["longitude"]),
                  (ne["latitude"], ne["longitude"]), (ne["latitude"], sw["longitude"])]
    corners_m = [_to_meters(lat, lng, anchor) for lat, lng in corners_ll]
    proj_u = [px * u[0] + py * u[1] for px, py in corners_m]
    proj_v = [px * v[0] + py * v[1] for px, py in corners_m]
    lu = max(proj_u) - min(proj_u)
    lv = max(proj_v) - min(proj_v)
    if lu < 0.5 or lv < 0.5:
        return None
    # Preserve the bbox aspect ratio but honor the reported plan area.
    scale = math.sqrt(plan_area / (lu * lv))
    scale = min(max(scale, 0.4), 1.5)
    half_u, half_v = (lu * scale) / 2, (lv * scale) / 2

    cx, cy = _to_meters(center["latitude"], center["longitude"], anchor)
    ring = [
        (cx - u[0] * half_u - v[0] * half_v, cy - u[1] * half_u - v[1] * half_v),
        (cx - u[0] * half_u + v[0] * half_v, cy - u[1] * half_u + v[1] * half_v),
        (cx + u[0] * half_u + v[0] * half_v, cy + u[1] * half_u + v[1] * half_v),
        (cx + u[0] * half_u - v[0] * half_v, cy + u[1] * half_u - v[1] * half_v),
    ]
    return [(round(x, 2), round(y, 2)) for x, y in ring]


def to_roof_model(data: dict) -> tuple[RoofModel, dict]:
    """Map a buildingInsights response to (draft RoofModel, anchor lat/lng).

    The anchor is the lat/lng of the model's local origin (0,0): chosen so the
    building center lands at CENTER_M, which keeps the frontend's imagery
    window framed on the actual roof.
    """
    center = data["center"]
    lat0 = center["latitude"]
    anchor = {
        "lat": lat0 - CENTER_M[1] / METERS_PER_DEG_LAT,
        "lng": center["longitude"] - CENTER_M[0] / (METERS_PER_DEG_LAT * math.cos(math.radians(lat0))),
        "matched": True,
    }

    date = data.get("imageryDate") or {}
    imagery_date = f"{MONTHS[date.get('month', 0)]} {date.get('year', '')}".strip() or None
    quality = (data.get("imageryQuality") or "MEDIUM").lower()

    segments = sorted(
        (data.get("solarPotential", {}).get("roofSegmentStats") or []),
        key=lambda s: -(s.get("stats", {}).get("groundAreaMeters2") or 0),
    )[:MAX_FACES]

    taken: set[str] = set()
    faces: list[RoofFace] = []
    for i, seg in enumerate(segments):
        polygon = _segment_polygon(seg, anchor)
        if polygon is None:
            continue
        faces.append(RoofFace(
            id=f"seg-{i}",
            name=_face_name(seg.get("azimuthDegrees", 180.0), taken),
            polygon=polygon,
            tilt_deg=round(seg.get("pitchDegrees", 20.0), 1),
            azimuth_deg=round(seg.get("azimuthDegrees", 180.0), 1),
            tilt_source="3d_data",
        ))
    if not faces:
        raise NotCovered("covered building but no usable roof segments")

    model = RoofModel(
        source=SourceInfo(
            type="satellite", provider="google-solar-api",
            imagery_date=imagery_date, imagery_quality=quality if quality in ("high", "medium", "base") else "medium",
            confidence=0.85,
        ),
        building=Building(storeys=2, height_m=None, height_source="estimated"),
        faces=faces,
        obstructions=[],  # the API doesn't label obstructions — the user owns this list (R3)
        constraints=Constraints(),
    )
    return recompute_areas(model), anchor
