"""Mock satellite extraction provider.

Stands in for Google Solar API / a segmentation pipeline (research/01 §5 fallback
chain). Same interface a real provider would implement: submit(address) -> job,
poll(job) -> staged progress -> draft RoofModel with per-value confidence.

The demo building is the Alder Crescent house from the approved design:
16.5 x 6.9 m footprint — two 12.4 x 3.4 m faces meeting at a ridge, an attached
garage, and four obstructions (chimney, vent, skylight, AC unit). Other addresses
get deterministic size variants (hash-scaled) so the demo isn't single-note.
Addresses containing "failing" simulate the no-imagery case (design screen 2a-fallback).
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field

from .. import config
from ..schemas import Building, Constraints, Obstruction, RoofFace, RoofModel, SourceInfo, recompute_areas
from . import geo, google_solar

STEP_LABELS = [
    "Finding your building",
    "Checking imagery quality",
    "Tracing roof faces",
    "Spotting obstructions",
    "Drafting your roof model",
]
STEP_SECONDS = 0.7


@dataclass
class ExtractionJob:
    id: str
    project_id: str
    address: str
    location: dict = field(default_factory=dict)  # {lat, lng, matched}
    created_at: float = field(default_factory=time.time)
    result: tuple | None = None  # cached ('complete'|'no_imagery', model|None, anchor)

    @property
    def no_imagery(self) -> bool:
        return "failing" in self.address.lower()

    def progress(self) -> dict:
        elapsed = time.time() - self.created_at
        step = min(len(STEP_LABELS), int(elapsed / STEP_SECONDS))
        if self.no_imagery and step >= 2:
            return {
                "status": "no_imagery", "step": 2, "steps": STEP_LABELS,
                "location": self.location,
                "message": "The most recent satellite pass is too cloudy to trace reliably.",
            }
        if step >= len(STEP_LABELS):
            return {"status": "complete", "step": len(STEP_LABELS), "steps": STEP_LABELS,
                    "location": self.location}
        return {"status": "running", "step": step, "steps": STEP_LABELS, "location": self.location}


_JOBS: dict[str, ExtractionJob] = {}


def submit(project_id: str, address: str) -> ExtractionJob:
    job = ExtractionJob(
        id=uuid.uuid4().hex[:12], project_id=project_id, address=address,
        location=geo.geocode(address),
    )
    _JOBS[job.id] = job
    return job


def get_job(job_id: str) -> ExtractionJob | None:
    return _JOBS.get(job_id)


def fetch_result(job: ExtractionJob) -> tuple:
    """Resolve a completed job to ('complete', RoofModel, anchor) or
    ('no_imagery', None, location). Uses the real Google Solar API when a key is
    configured; falls back to the mock so the PoC still runs offline. Cached so
    repeated status polls don't refetch."""
    if job.result is not None:
        return job.result

    if config.GOOGLE_MAPS_API_KEY and not job.no_imagery:
        try:
            data = google_solar.building_insights(job.location["lat"], job.location["lng"])
            model, anchor = google_solar.to_roof_model(data)
            if config.SOLAR_HD:
                try:
                    from . import google_solar_hd
                    model, anchor = google_solar_hd.enhance(data, model, anchor, job.project_id)
                except Exception:
                    pass  # Option-A draft is a complete answer on its own
            job.result = ("complete", model, anchor)
            return job.result
        except google_solar.NotCovered:
            job.result = ("no_imagery", None, job.location)
            return job.result
        except Exception:
            # API/network hiccup: degrade to the mock draft rather than dead-ending.
            model = draft_roof_model(job.address)
            model.source.provider = "mock-solar (api fallback)"
            job.result = ("complete", model, job.location)
            return job.result

    model = draft_roof_model(job.address)
    job.result = ("complete", model, job.location)
    return job.result


def _scale_for(address: str) -> float:
    """Deterministic size variant per address; the canonical demo address is 1.0."""
    if "alder" in address.lower():
        return 1.0
    h = int(hashlib.sha256(address.lower().encode()).hexdigest(), 16)
    return 1.0 + ((h % 7) - 3) * 0.05  # 0.85 .. 1.15


def rect(x0: float, y0: float, x1: float, y1: float, s: float = 1.0) -> list[tuple[float, float]]:
    return [(x0 * s, y0 * s), (x1 * s, y0 * s), (x1 * s, y1 * s), (x0 * s, y1 * s)]


def draft_roof_model(address: str) -> RoofModel:
    """The AI 'draft': geometry + confident values where the mock '3D data' covers
    them (main faces), preset-with-amber-flag where it doesn't (garage)."""
    s = _scale_for(address)
    model = RoofModel(
        source=SourceInfo(
            type="satellite", provider="mock-solar",
            imagery_date="March 2024", imagery_quality="high", confidence=0.87,
        ),
        building=Building(storeys=2, height_m=None, height_source="estimated"),
        faces=[
            RoofFace(
                id="south", name="South face", polygon=rect(0, 0, 12.4, 3.4, s),
                tilt_deg=22.0, azimuth_deg=178.0, tilt_source="3d_data",
            ),
            RoofFace(
                id="north", name="North face", polygon=rect(0, 3.4, 12.4, 6.8, s),
                tilt_deg=22.0, azimuth_deg=358.0, tilt_source="3d_data",
            ),
            RoofFace(
                id="garage", name="Garage face", polygon=rect(12.4, 1.0, 16.5, 5.83, s),
                tilt_deg=8.0, azimuth_deg=268.0, tilt_source="preset",
            ),
        ],
        obstructions=[
            Obstruction(id="obs-chimney", type="chimney", face_id="north",
                        polygon=rect(2.48, 5.03, 3.65, 5.85, s)),
            Obstruction(id="obs-skylight", type="skylight", face_id="north",
                        polygon=rect(8.27, 4.83, 9.30, 5.58, s)),
            Obstruction(id="obs-vent", type="vent", face_id="south",
                        polygon=rect(9.98, 1.69, 10.68, 2.39, s)),
            Obstruction(id="obs-ac", type="ac_unit", face_id="garage",
                        polygon=rect(13.90, 2.03, 14.79, 2.93, s)),
        ],
        constraints=Constraints(edge_setback_m=0.46, ridge_setback_m=0.46),
    )
    return recompute_areas(model)
