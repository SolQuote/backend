"""Mapper tests against a recorded real buildingInsights response (Portland demo
address, captured 2026-07-07) — offline, no key required."""

import json
from pathlib import Path

from app.engine.layout import compute_layout
from app.providers.google_solar import CENTER_M, to_roof_model
from app.schemas import LayoutOptions, polygon_area

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "building_insights_portland.json").read_text()
)


def test_maps_segments_to_faces():
    model, anchor = to_roof_model(FIXTURE)
    assert len(model.faces) == 2
    tilts = sorted(round(f.tilt_deg, 1) for f in model.faces)
    assert tilts == [21.7, 23.4]
    assert all(f.tilt_source == "3d_data" for f in model.faces)
    azimuths = sorted(f.azimuth_deg for f in model.faces)
    assert azimuths[0] < 45 and 135 < azimuths[1] < 225  # a north + a south face
    names = {f.name for f in model.faces}
    assert names == {"North face", "South face"}


def test_polygon_areas_match_api_plan_areas():
    model, _ = to_roof_model(FIXTURE)
    reported = sorted(
        s["stats"]["groundAreaMeters2"]
        for s in FIXTURE["solarPotential"]["roofSegmentStats"]
    )
    computed = sorted(polygon_area(f.polygon) for f in model.faces)
    for got, want in zip(computed, reported):
        assert abs(got - want) / want < 0.25, f"area {got:.1f} vs API {want:.1f}"


def test_anchor_frames_building_at_canvas_center():
    model, anchor = to_roof_model(FIXTURE)
    xs = [p[0] for f in model.faces for p in f.polygon]
    ys = [p[1] for f in model.faces for p in f.polygon]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    assert abs(cx - CENTER_M[0]) < 3.0 and abs(cy - CENTER_M[1]) < 3.0
    assert anchor["matched"] is True


def test_source_metadata_and_no_fabricated_obstructions():
    model, _ = to_roof_model(FIXTURE)
    assert model.source.provider == "google-solar-api"
    assert model.source.imagery_date == "May 2024"
    assert model.source.imagery_quality == "high"
    assert model.obstructions == []  # the API doesn't label them; the user owns the list


def test_engine_runs_on_real_draft():
    model, _ = to_roof_model(FIXTURE)
    result = compute_layout(model, LayoutOptions(monthly_bill=165.0))
    # Google's own estimate for this roof is maxArrayPanelsCount=8; our rectangle
    # approximation should land in the same neighborhood, not another universe.
    assert 3 <= result.max_panels <= 16
    assert result.active_panels > 0
