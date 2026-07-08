"""Unit tests for the Option-B raster helpers on synthetic mask/DSM arrays —
offline, no network, no key. A 12 x 8 m gable roof at 0.1 m/px with one chimney
bump and flat ground around it."""

import math

import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import Polygon

from app.providers.google_solar_hd import (
    building_outline,
    measure_height,
    obstruction_hints,
)

RES = 0.1
W, H = 300, 260               # 30 x 26 m scene
X0, Y0 = 500_000.0, 5_045_000.0
TRANSFORM = from_origin(X0, Y0, RES, RES)

ROOF_X = (90, 210)            # cols → 12 m wide
ROOF_Y = (80, 160)            # rows → 8 m deep
GROUND_Z = 100.0
EAVE_Z = 104.0
PITCH_DEG = 22.0


def synthetic_scene():
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[ROOF_Y[0]:ROOF_Y[1], ROOF_X[0]:ROOF_X[1]] = 1

    dsm = np.full((H, W), GROUND_Z, dtype=np.float32)
    ridge_row = (ROOF_Y[0] + ROOF_Y[1]) // 2
    slope = math.tan(math.radians(PITCH_DEG)) * RES
    for r in range(ROOF_Y[0], ROOF_Y[1]):
        z = EAVE_Z + (abs(ridge_row - ROOF_Y[0]) - abs(r - ridge_row)) * slope
        dsm[r, ROOF_X[0]:ROOF_X[1]] = z
    # chimney: 1 m x 1 m, +0.9 m, on the south half
    dsm[135:145, 150:160] += 0.9
    return mask, dsm


def xy(col: float, row: float) -> tuple[float, float]:
    return X0 + col * RES, Y0 - row * RES


def test_building_outline_finds_and_sizes_the_roof():
    mask, _ = synthetic_scene()
    outline = building_outline(mask, TRANSFORM, xy(150, 120))
    assert abs(outline.area - 12 * 8) / (12 * 8) < 0.05
    minx, miny, maxx, maxy = outline.bounds
    assert abs((maxx - minx) - 12.0) < 0.3 and abs((maxy - miny) - 8.0) < 0.3


def test_building_outline_rejects_far_buildings():
    mask, _ = synthetic_scene()
    with pytest.raises(Exception):
        building_outline(mask, TRANSFORM, xy(0, 255))  # ~13 m from the roof corner


def test_obstruction_hint_found_with_right_size_and_kind():
    mask, dsm = synthetic_scene()
    outline = building_outline(mask, TRANSFORM, xy(150, 120))
    ridge_y = (xy(0, (ROOF_Y[0] + ROOF_Y[1]) // 2))[1]
    south = Polygon([
        (xy(ROOF_X[0], ROOF_Y[1])[0], xy(0, ROOF_Y[1])[1]),
        (xy(ROOF_X[1], ROOF_Y[1])[0], xy(0, ROOF_Y[1])[1]),
        (xy(ROOF_X[1], 0)[0], ridge_y),
        (xy(ROOF_X[0], 0)[0], ridge_y),
    ])
    seg = {
        "pitchDegrees": PITCH_DEG, "azimuthDegrees": 180.0,
        "planeHeightAtCenterMeters": float(dsm[140, 100]),  # un-bumped plane sample row
        "_center_xy": xy(100, 140),
    }
    hints = obstruction_hints(dsm, mask, TRANSFORM, [(south.intersection(outline), seg)])
    assert len(hints) == 1
    poly, kind = hints[0]
    assert kind in ("vent", "chimney")
    assert 0.4 <= poly.area <= 1.6  # ~1 m² chimney


def test_measure_height():
    mask, dsm = synthetic_scene()
    outline = building_outline(mask, TRANSFORM, xy(150, 120))
    h = measure_height(dsm, mask, TRANSFORM, outline)
    assert h is not None
    # median roof height sits between eave (4 m) and ridge (~5.6 m) above ground
    assert 4.0 <= h <= 5.8
