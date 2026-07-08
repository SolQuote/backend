"""Engine unit tests: geometry correctness and determinism."""

from shapely.geometry import Point, Polygon

from app.engine.layout import compute_layout, sun_factor
from app.schemas import (
    Building,
    Constraints,
    LayoutOptions,
    Obstruction,
    RoofFace,
    RoofModel,
    SourceInfo,
)


def rect(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def make_model(faces, obstructions=(), edge_setback=0.46) -> RoofModel:
    return RoofModel(
        source=SourceInfo(type="manual", provider="test"),
        building=Building(storeys=1, height_m=4.0, height_source="user"),
        faces=faces,
        obstructions=list(obstructions),
        constraints=Constraints(edge_setback_m=edge_setback),
    )


def simple_face(**kw) -> RoofFace:
    defaults = dict(
        id="f1", name="Face", polygon=rect(0, 0, 12.4, 3.4),
        tilt_deg=22.0, azimuth_deg=180.0, tilt_source="user",
    )
    defaults.update(kw)
    return RoofFace(**defaults)


OPTS = LayoutOptions(panel_watts=440, orientation="auto", region="us-or")


def test_packs_a_simple_face():
    result = compute_layout(make_model([simple_face()]), OPTS)
    # 12.4 x 3.4 m plan face at 22 deg with 0.46 m setbacks fits roughly a dozen panels.
    assert 8 <= result.max_panels <= 16
    assert len(result.placements) == result.max_panels


def test_deterministic():
    model = make_model([simple_face()])
    a = compute_layout(model, OPTS)
    b = compute_layout(model, OPTS)
    assert [p.corners for p in a.placements] == [p.corners for p in b.placements]
    assert a.max_panels == b.max_panels


def test_obstruction_reduces_count():
    base = compute_layout(make_model([simple_face()]), OPTS)
    chimney = Obstruction(
        id="o1", type="chimney", face_id="f1",
        polygon=rect(5.6, 1.2, 6.7, 2.2), clearance_m=0.3,
    )
    blocked = compute_layout(make_model([simple_face()], [chimney]), OPTS)
    assert blocked.max_panels < base.max_panels


def test_bigger_setback_means_fewer_or_equal_panels():
    small = compute_layout(make_model([simple_face()], edge_setback=0.2), OPTS)
    big = compute_layout(make_model([simple_face()], edge_setback=0.91), OPTS)
    assert big.max_panels < small.max_panels


def test_orientation_auto_beats_or_matches_forced():
    model = make_model([simple_face()])
    auto = compute_layout(model, OPTS)
    portrait = compute_layout(model, OPTS.model_copy(update={"orientation": "portrait"}))
    landscape = compute_layout(model, OPTS.model_copy(update={"orientation": "landscape"}))
    assert auto.max_panels >= max(portrait.max_panels, landscape.max_panels)


def test_placements_stay_inside_face_and_off_obstructions():
    vent = Obstruction(
        id="o1", type="vent", face_id="f1",
        polygon=rect(10.0, 1.2, 10.5, 1.7), clearance_m=0.3,
    )
    model = make_model([simple_face()], [vent])
    result = compute_layout(model, OPTS)
    face_poly = Polygon(rect(0, 0, 12.4, 3.4)).buffer(0.01)
    vent_center = Point(10.25, 1.45)
    for p in result.placements:
        panel_poly = Polygon(p.corners)
        assert panel_poly.within(face_poly)
        assert not panel_poly.intersects(vent_center.buffer(0.25))


def test_target_count_and_exclusions():
    model = make_model([simple_face()])
    opts = OPTS.model_copy(update={"target_count": 5})
    result = compute_layout(model, opts)
    assert result.active_panels == 5
    first_active = next(p.id for p in result.placements if p.active)
    opts2 = opts.model_copy(update={"excluded_panel_ids": [first_active]})
    result2 = compute_layout(model, opts2)
    assert result2.active_panels == 4  # target caps the scan window; exclusion removes one
    assert all(not p.active for p in result2.placements if p.id == first_active)


def test_recommended_from_bill():
    model = make_model([simple_face(polygon=rect(0, 0, 20, 8))])
    opts = OPTS.model_copy(update={"monthly_bill": 165.0})
    result = compute_layout(model, opts)
    # $165/mo at $0.19/kWh needs ~10.4 MWh/yr => ~8.3 kW => ~19 panels of 440 W
    assert 15 <= result.recommended_panels <= 22
    assert result.bill_coverage_pct > 0


def test_sun_factor_orientation():
    assert sun_factor(180) == 1.0                 # due south, northern hemisphere
    assert sun_factor(90) < sun_factor(180)       # east worse than south
    assert sun_factor(358) < sun_factor(90)       # north worst
    assert sun_factor(0, hemisphere="south") == 1.0  # due north, southern hemisphere
