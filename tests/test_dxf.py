"""DXF parsing tests: a real ezdxf-authored document, fully offline.

The test building is the same L-shape as the vision test drawing: 11.5 x 5.0 m
main block + 7.75 x 3.0 m wing, authored in millimeters.
"""

import io
import math

import ezdxf
import pytest

from app.providers.dxf_parser import CANVAS_H, CANVAS_W, DxfUnavailable, parse
from app.providers.drawing import DrawingFinalize, analyze, finalize
from app.schemas import polygon_area

L_OUTLINE_MM = [(0, 0), (11500, 0), (11500, 5000), (7750, 5000), (7750, 8000), (0, 8000)]
L_AREA_M2 = 11.5 * 5.0 + 7.75 * 3.0  # 80.75


def build_dxf(insunits: int = 4, with_dims: bool = True) -> bytes:
    doc = ezdxf.new("R2010", setup=True)
    doc.header["$INSUNITS"] = insunits
    msp = doc.modelspace()
    msp.add_lwpolyline(L_OUTLINE_MM, close=True, dxfattribs={"layer": "ROOF"})
    # decoy on an annotation layer: must not be picked as the outline
    msp.add_lwpolyline([(0, 0), (30000, 0), (30000, 20000), (0, 20000)], close=True,
                       dxfattribs={"layer": "TITLEBLOCK"})
    if with_dims:
        dim = msp.add_aligned_dim(p1=(0, 0), p2=(11500, 0), distance=800)
        dim.render()
        msp.add_text("11.5 m", dxfattribs={"layer": "TEXT"}).set_placement((5000, -1500))
    sio = io.StringIO()
    doc.write(sio)
    return sio.getvalue().encode("utf-8")


def test_parse_outline_units_and_footprint():
    parsed = parse(build_dxf())
    assert parsed["units_known"] is True
    assert parsed["units_label"] == "millimeters"
    assert len(parsed["outline_fractions"]) == 6
    assert abs(parsed["footprint_m2"] - L_AREA_M2) < 0.5
    # exact scale reconstructs real lengths: widest span in fractions * canvas * m/px = 11.5 m
    xs = [fx for fx, _ in parsed["outline_fractions"]]
    width_m = (max(xs) - min(xs)) * CANVAS_W * parsed["m_per_px"]
    assert abs(width_m - 11.5) < 0.05


def test_parse_reads_dimension_entities():
    parsed = parse(build_dxf())
    texts = [d["text"] for d in parsed["dimensions"]]
    assert any("11.5" in t for t in texts)
    assert all(d["status"] == "matched" for d in parsed["dimensions"])


def test_parse_unitless_requires_calibration():
    parsed = parse(build_dxf(insunits=0))
    assert parsed["units_known"] is False
    assert parsed["m_per_px"] is None
    assert parsed["footprint_m2"] == 0.0


def test_parse_rejects_dxf_without_closed_outline():
    doc = ezdxf.new("R2010")
    doc.modelspace().add_line((0, 0), (1000, 0))
    sio = io.StringIO()
    doc.write(sio)
    with pytest.raises(DxfUnavailable):
        parse(sio.getvalue().encode("utf-8"))


def test_analyze_dxf_end_to_end():
    extraction = analyze("plan.dxf", build_dxf())
    assert extraction.triage == "exact"
    assert extraction.scale_confirmed is True
    assert "millimeters" in extraction.scale_provenance
    assert extraction.exact_m_per_px and extraction.exact_m_per_px > 0
    assert abs(extraction.footprint_m2 - L_AREA_M2) < 0.5


def test_finalize_exact_path_builds_true_meters():
    extraction = analyze("plan.dxf", build_dxf())
    model = finalize("addr", DrawingFinalize(
        storeys=2, height_m=5.5, pitch_preset="standard", calibrated_length_m=12.4,
        outline_fractions=extraction.outline_fractions,
        exact_m_per_px=extraction.exact_m_per_px,
    ))
    assert model.source.provider == "dxf-exact"
    assert "Exact scale from CAD units" in model.source.scale_provenance
    face = model.faces[0]
    assert abs(polygon_area(face.polygon) - L_AREA_M2) < 1.0
    xs = [p[0] for p in face.polygon]
    assert abs((max(xs) - min(xs)) - 11.5) < 0.05
