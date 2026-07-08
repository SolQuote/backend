"""Drawing-extraction provider.

Pipeline shape per the research (research/03 §5): triage by file type first.
- Raster files (PNG/JPG/WEBP) and PDFs → **real vision-LLM draft** (Gemini) when
  a key is configured: outline + dimension labels as image fractions, always
  behind the mandatory two-click scale calibration.
- DXF (vector CAD) → deterministic parsing is the documented next step; today it
  falls back to the demo extraction, honestly labeled.
- No key / vision failure → demo extraction, so the flow never dead-ends.

`finalize()` builds the actual RoofModel from the user-calibrated outline: the
edited fractions plus the two scale clicks and reference length become meters.
"""

from __future__ import annotations

import base64
import io
import math

from pydantic import BaseModel

from ..schemas import (
    Building, Constraints, DrawingRef, Point, RoofFace, RoofModel, SourceInfo,
    recompute_areas,
)
from . import dxf_parser, gemini_vision
from .google_solar import CENTER_M
from .satellite import draft_roof_model

VECTOR_EXTENSIONS = {"dxf", "dwg", "ifc"}
PITCH_PRESETS = {"flat": 2.0, "low": 10.0, "standard": 22.0, "steep": 35.0}

# The calibration canvas the frontend renders extraction fractions onto.
CANVAS_W, CANVAS_H = 720.0, 540.0


class DimensionLabel(BaseModel):
    text: str
    status: str  # matched | interpolated | unreadable
    fx: float
    fy: float


class DrawingExtraction(BaseModel):
    filename: str
    triage: str            # exact | draft
    triage_message: str
    scale_confirmed: bool
    scale_provenance: str
    outline_fractions: list[Point]
    dimensions: list[DimensionLabel]
    footprint_m2: float    # 0.0 = unknown until the user calibrates
    exact_m_per_px: float | None = None  # set only by the deterministic CAD path
    preview_url: str | None = None       # PNG data URL of page 1, so PDFs are
                                         # visible on the calibration canvas


# Demo drawing (kept for DXF / keyless / failure paths): an L-shaped roof plan.
DEMO_OUTLINE = [(0.21, 0.22), (0.79, 0.22), (0.79, 0.56), (0.64, 0.56), (0.64, 0.78), (0.21, 0.78)]

DEMO_DIMENSIONS = [
    DimensionLabel(text="12.4 m", status="matched", fx=0.49, fy=0.18),
    DimensionLabel(text="5.4 m", status="matched", fx=0.85, fy=0.39),
    DimensionLabel(text="9.3 m", status="matched", fx=0.41, fy=0.83),
    DimensionLabel(text="~8.9 m", status="interpolated", fx=0.16, fy=0.50),
    DimensionLabel(text="3 6??", status="unreadable", fx=0.70, fy=0.66),
]


def _demo_extraction(filename: str, ext: str, reason: str) -> DrawingExtraction:
    is_vector = ext in VECTOR_EXTENSIONS or ext == "pdf"
    return DrawingExtraction(
        filename=filename,
        triage="exact" if is_vector else "draft",
        triage_message=(
            "CAD file — exact geometry read directly (demo)"
            if is_vector else f"Demo outline — {reason}"
        ),
        scale_confirmed=is_vector,
        scale_provenance=(
            "Scale: 1 cm = 1.2 m · from 14 of 15 dimension labels"
            if is_vector else "Scale assumed — please calibrate"
        ),
        outline_fractions=DEMO_OUTLINE,
        dimensions=DEMO_DIMENSIONS,
        footprint_m2=104.1,
    )


def _pdf_preview_data_url(content: bytes, max_w: int = 1600) -> str | None:
    """Render page 1 of a PDF to a PNG data URL so the calibration canvas can
    show it — the vision model reads the whole page, so the human confirming the
    outline needs to see that same page, not a blank backdrop."""
    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(content)
        try:
            page = pdf[0]
            base_w = page.get_size()[0] or 612.0  # points
            scale = max(0.5, min(3.0, max_w / base_w))
            bitmap = page.render(scale=scale)
            img = bitmap.to_pil().convert("RGB")
        finally:
            pdf.close()
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=82)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None  # preview is best-effort; calibration still works without it


def analyze(filename: str, content: bytes | None = None) -> DrawingExtraction:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    mime = gemini_vision.MIME_BY_EXT.get(ext)

    if content and ext == "dxf":
        try:
            parsed = dxf_parser.parse(content)
            if parsed["units_known"]:
                message = f"CAD file — exact geometry read directly ({parsed['units_label']})"
                provenance = f"Exact scale from CAD units ({parsed['units_label']})"
            else:
                message = "CAD file — exact geometry, but no units set: please calibrate"
                provenance = "Scale assumed — CAD file has no units, please calibrate"
            return DrawingExtraction(
                filename=filename,
                triage="exact",
                triage_message=message,
                scale_confirmed=parsed["units_known"],
                scale_provenance=provenance,
                outline_fractions=parsed["outline_fractions"],
                dimensions=[DimensionLabel(**d) for d in parsed["dimensions"]],
                footprint_m2=parsed["footprint_m2"],
                exact_m_per_px=parsed["m_per_px"],
            )
        except Exception:
            return _demo_extraction(filename, ext, "DXF had no readable closed outline, showing a sample")

    if content and mime:
        # A PDF isn't a raster the browser can show directly — render page 1 so
        # the user can see what they're confirming (images carry their own preview).
        preview = _pdf_preview_data_url(content) if ext == "pdf" else None
        try:
            result = gemini_vision.extract(content, mime)
            return DrawingExtraction(
                filename=filename,
                triage="draft",
                triage_message=(
                    f"AI-drafted outline (confidence {result['confidence']:.0%}) "
                    "— drag the corners to match, then calibrate"
                ),
                scale_confirmed=False,
                scale_provenance="Scale assumed — please calibrate",
                outline_fractions=[(round(fx, 4), round(fy, 4)) for fx, fy in result["outline"]],
                dimensions=[DimensionLabel(**d) for d in result["dimensions"]],
                footprint_m2=0.0,  # unknown until the user sets the scale
                preview_url=preview,
            )
        except Exception:
            fallback = _demo_extraction(filename, ext, "vision extraction unavailable, showing a sample")
            fallback.preview_url = preview
            return fallback

    reason = "vector parsing lands with the ezdxf integration" if ext in VECTOR_EXTENSIONS \
        else "no vision key configured, showing a sample"
    return _demo_extraction(filename, ext, reason)


class DrawingFinalize(BaseModel):
    storeys: int = 2
    height_m: float | None = None
    pitch_preset: str = "standard"
    calibrated_length_m: float = 12.4
    outline_fractions: list[Point] | None = None   # user-edited outline
    scale_a: Point | None = None                   # two-click reference, fractions
    scale_b: Point | None = None
    exact_m_per_px: float | None = None            # CAD path: exact, no calibration


def finalize(address: str, params: DrawingFinalize) -> RoofModel:
    """Unified RoofModel from the confirmed drawing.

    With a calibrated outline (the real path): fractions × canvas × the two-click
    scale become meters — a single draft face the user refines in the editor,
    pitch honestly amber (a 2D plan carries no 3D truth). Without one, the demo
    building stands in (DXF path until vector parsing lands)."""
    tilt = PITCH_PRESETS.get(params.pitch_preset, 22.0)

    m_per_px: float | None = None
    provenance = f"Scale calibrated by you · {params.calibrated_length_m:.2f} m reference"
    provider = "gemini-vision+calibration"
    if params.outline_fractions and len(params.outline_fractions) >= 3:
        if params.exact_m_per_px and params.exact_m_per_px > 0:
            m_per_px = params.exact_m_per_px
            provenance = "Exact scale from CAD units"
            provider = "dxf-exact"
        elif params.scale_a and params.scale_b and params.calibrated_length_m > 0.5:
            ref_px = math.hypot((params.scale_b[0] - params.scale_a[0]) * CANVAS_W,
                                (params.scale_b[1] - params.scale_a[1]) * CANVAS_H)
            if ref_px >= 5:
                m_per_px = params.calibrated_length_m / ref_px

    if m_per_px is not None:

        # Canvas y grows downward; the site frame's y grows north (up).
        pts = [(fx * CANVAS_W * m_per_px, (CANVAS_H - fy * CANVAS_H) * m_per_px)
               for fx, fy in params.outline_fractions]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        dx = CENTER_M[0] - (min(xs) + max(xs)) / 2
        dy = CENTER_M[1] - (min(ys) + max(ys)) / 2
        polygon: list[Point] = [(round(x + dx, 2), round(y + dy, 2)) for x, y in pts]

        # World rect of the full drawing image (fractions 0..1 over the canvas),
        # so the editor can render the uploaded plan as an aligned backdrop.
        w_m, h_m = CANVAS_W * m_per_px, CANVAS_H * m_per_px
        drawing_ref = DrawingRef(
            cx=round(dx + w_m / 2, 2), cy=round(dy + h_m / 2, 2),
            width_m=round(w_m, 2), height_m=round(h_m, 2),
        )

        model = RoofModel(
            source=SourceInfo(
                type="drawing", provider=provider,
                confidence=0.95 if provider == "dxf-exact" else 0.7,
                scale_provenance=provenance,
            ),
            building=Building(
                storeys=params.storeys, height_m=params.height_m,
                height_source="user" if params.height_m is not None else "estimated",
            ),
            faces=[RoofFace(
                id="main", name="Main roof", polygon=polygon,
                tilt_deg=tilt, azimuth_deg=180.0, tilt_source="preset",
            )],
            obstructions=[],
            constraints=Constraints(),
            drawing_ref=drawing_ref,
        )
        return recompute_areas(model)

    return _demo_finalize(address, params, tilt)


def _demo_finalize(address: str, params: DrawingFinalize, tilt: float) -> RoofModel:
    model = draft_roof_model(address)
    model.source.type = "drawing"
    model.source.provider = "mock-drawing"
    model.source.imagery_date = None
    model.source.imagery_quality = None
    model.source.confidence = 0.72
    model.source.scale_provenance = (
        f"Scale calibrated by you · {params.calibrated_length_m:.2f} m reference"
    )
    for face in model.faces:
        if face.id != "garage":
            face.tilt_deg = tilt
        face.tilt_source = "preset"
    model.building.storeys = params.storeys
    model.building.height_m = params.height_m
    model.building.height_source = "user" if params.height_m is not None else "estimated"
    return recompute_areas(model)
