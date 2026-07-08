"""Offline tests for the real drawing path: Gemini response parsing (pure) and
the calibrated-outline → meters finalize geometry."""

import pytest

from app.providers.drawing import CANVAS_H, CANVAS_W, DrawingFinalize, finalize
from app.providers.gemini_vision import VisionUnavailable, parse_response
from app.providers.google_solar import CENTER_M
from app.schemas import polygon_area


def test_parse_response_plain_and_fenced():
    raw = '{"outline": [[0.1, 0.2], [0.9, 0.2], [0.9, 0.8]], "dimensions": [{"text": "11.5 m", "status": "matched", "fx": 0.5, "fy": 0.1}], "confidence": 0.9, "notes": "ok"}'
    for text in (raw, f"```json\n{raw}\n```"):
        out = parse_response(text)
        assert len(out["outline"]) == 3
        assert out["dimensions"][0]["text"] == "11.5 m"
        assert out["confidence"] == 0.9


def test_parse_response_clamps_and_rejects():
    out = parse_response('{"outline": [[-0.2, 0.5], [1.4, 0.5], [0.5, 2.0]], "dimensions": [], "confidence": 3}')
    assert out["outline"][0] == (0.0, 0.5) and out["outline"][1] == (1.0, 0.5)
    assert out["confidence"] == 1.0
    with pytest.raises(VisionUnavailable):
        parse_response('{"outline": [[0.1, 0.1], [0.2, 0.2]], "dimensions": []}')  # 2 verts


def make_params(**kw) -> DrawingFinalize:
    defaults = dict(
        storeys=2, height_m=5.5, pitch_preset="low", calibrated_length_m=12.0,
        # square outline: 0.2..0.8 of the canvas; scale reference across its top edge
        outline_fractions=[(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)],
        scale_a=(0.2, 0.2), scale_b=(0.8, 0.2),
    )
    defaults.update(kw)
    return DrawingFinalize(**defaults)


def test_finalize_builds_real_geometry():
    model = finalize("any address", make_params())
    assert model.source.provider == "gemini-vision+calibration"
    assert len(model.faces) == 1
    face = model.faces[0]
    # reference edge: 0.6 * 720 px = 432 px = 12 m -> m/px = 1/36
    # width: 432 px -> 12 m ; height: 0.6 * 540 = 324 px -> 9 m
    xs = [p[0] for p in face.polygon]
    ys = [p[1] for p in face.polygon]
    assert abs((max(xs) - min(xs)) - 12.0) < 0.05
    assert abs((max(ys) - min(ys)) - 9.0) < 0.05
    assert abs(polygon_area(face.polygon) - 108.0) < 1.0
    # recentered onto the canvas framing
    assert abs((min(xs) + max(xs)) / 2 - CENTER_M[0]) < 0.05
    assert abs((min(ys) + max(ys)) / 2 - CENTER_M[1]) < 0.05
    # provenance honesty
    assert face.tilt_source == "preset" and face.tilt_deg == 10.0
    assert model.building.height_m == 5.5 and model.building.height_source == "user"
    assert "12.00 m reference" in model.source.scale_provenance


def test_finalize_y_axis_points_north():
    # A vertex higher on the canvas (smaller fy) must land at larger y (north).
    model = finalize("addr", make_params(outline_fractions=[(0.2, 0.1), (0.8, 0.5), (0.2, 0.8)]))
    poly = model.faces[0].polygon
    assert poly[0][1] > poly[1][1] > poly[2][1]


def test_finalize_falls_back_to_demo_without_outline():
    model = finalize("addr", DrawingFinalize(storeys=2, pitch_preset="standard",
                                             calibrated_length_m=12.4))
    assert model.source.provider == "mock-drawing"
    assert len(model.faces) == 3  # the demo building
