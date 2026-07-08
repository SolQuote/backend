"""HTTP API. The panel engine runs synchronously (deterministic, milliseconds);
only AI extraction is job-shaped — matching the reference architecture (research/05 §5)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Response, UploadFile
from pydantic import BaseModel

from . import db
from .engine.layout import compute_layout
from .engine.quote import REGION_CONFIG_VERSION, REGIONS, compute_quote
from .providers import drawing as drawing_provider
from .providers import geo as geo_provider
from .providers import satellite as satellite_provider
from .schemas import LayoutOptions, LayoutResult, Quote, QuoteRequest, RoofModel, recompute_areas

router = APIRouter(prefix="/api")


# ---------- projects ----------

class ProjectCreate(BaseModel):
    address: str
    monthly_bill: float | None = None


@router.post("/projects")
def create_project(body: ProjectCreate) -> dict:
    return db.create_project(body.address, body.monthly_bill)


@router.get("/projects")
def list_projects() -> list[dict]:
    return db.list_projects()


@router.get("/projects/{pid}")
def get_project(pid: str) -> dict:
    project = db.get_project(pid)
    if project is None:
        raise HTTPException(404, "project not found")
    return project


class ProjectPatch(BaseModel):
    status: str | None = None
    summary: dict | None = None


@router.patch("/projects/{pid}")
def patch_project(pid: str, body: ProjectPatch) -> dict:
    if db.get_project(pid) is None:
        raise HTTPException(404, "project not found")
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    return db.update_project(pid, **fields)


@router.put("/projects/{pid}/roof-model")
def save_roof_model(pid: str, model: RoofModel) -> RoofModel:
    """Validate + persist. Areas are recomputed server-side — client math never enters the quote."""
    if db.get_project(pid) is None:
        raise HTTPException(404, "project not found")
    model = recompute_areas(model)
    db.update_project(pid, roof_model=model.model_dump(mode="json"))
    return model


# ---------- satellite extraction (job-shaped) ----------

@router.post("/projects/{pid}/extract/satellite")
def extract_satellite(pid: str) -> dict:
    project = db.get_project(pid)
    if project is None:
        raise HTTPException(404, "project not found")
    job = satellite_provider.submit(pid, project["address"])
    db.update_project(pid, location=job.location)
    return {"job_id": job.id, "location": job.location}


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = satellite_provider.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    progress = job.progress()
    if progress["status"] == "complete":
        status, model, anchor = satellite_provider.fetch_result(job)
        if status == "no_imagery":
            progress["status"] = "no_imagery"
            progress["message"] = "No aerial roof data is available for this address."
            db.update_project(job.project_id, status="blocked")
            return progress
        db.update_project(job.project_id, roof_model=model.model_dump(mode="json"),
                          status="awaiting_review", location=anchor)
        progress["roof_model"] = model.model_dump(mode="json")
        progress["location"] = anchor
        progress["imagery"] = {"date": model.source.imagery_date,
                               "quality": model.source.imagery_quality}
    elif progress["status"] == "no_imagery":
        db.update_project(job.project_id, status="blocked")
    return progress


# ---------- drawing extraction ----------

@router.post("/projects/{pid}/extract/drawing")
async def extract_drawing(pid: str, file: UploadFile) -> drawing_provider.DrawingExtraction:
    if db.get_project(pid) is None:
        raise HTTPException(404, "project not found")
    content = await file.read()
    return drawing_provider.analyze(file.filename or "upload.png", content)


@router.post("/projects/{pid}/roof-model/from-drawing")
def finalize_drawing(pid: str, params: drawing_provider.DrawingFinalize) -> RoofModel:
    project = db.get_project(pid)
    if project is None:
        raise HTTPException(404, "project not found")
    model = drawing_provider.finalize(project["address"], params)
    db.update_project(pid, roof_model=model.model_dump(mode="json"), status="awaiting_review")
    return model


# ---------- engines (stateless) ----------

class LayoutRequest(BaseModel):
    roof_model: RoofModel
    options: LayoutOptions


@router.post("/layout")
def layout(body: LayoutRequest) -> LayoutResult:
    return compute_layout(body.roof_model, body.options)


@router.post("/quote")
def quote(body: QuoteRequest, project_id: str | None = None) -> Quote:
    result = compute_quote(body)
    if project_id and db.get_project(project_id) is not None:
        db.update_project(
            project_id, status="quoted",
            summary={
                "panels": str(result.layout.active_panels),
                "value": result.net_price_display,
                "imagery": "green" if body.roof_model.source.type == "satellite" else "amber",
                "imagery_text": ("High res" if body.roof_model.source.type == "satellite"
                                 else "From drawing"),
                "ai": "green" if all(f.human_reviewed for f in body.roof_model.faces) else "amber",
                "ai_text": ("All confirmed" if all(f.human_reviewed for f in body.roof_model.faces)
                            else "Unconfirmed values"),
                "attention": not all(f.human_reviewed for f in body.roof_model.faces),
                "updated": "just now",
                "thumb": min(20, result.layout.active_panels),
            },
        )
    return result


@router.get("/imagery")
def imagery(lat: float, lng: float, width_m: float = 34.45, height_m: float = 21.36,
            px_w: int = 1000, px_h: int = 620, pid: str | None = None) -> Response:
    """Georeferenced aerial JPEG covering the requested ground-meter window,
    sized for 1:1 overlay on the canvas. Source priority: the project's cached
    Google RGB raster (0.1 m/px, perfectly aligned with the roof data), then
    Esri World Imagery tiles (the tracing-permitted basemap)."""
    if not (2 <= width_m <= 200 and 2 <= height_m <= 200 and 16 <= px_w <= 2400 and 16 <= px_h <= 2400):
        raise HTTPException(400, "unreasonable imagery window")
    if pid:
        data = geo_provider.crop_project_imagery(pid, lat, lng, width_m, height_m, px_w, px_h)
        if data is not None:
            return Response(content=data, media_type="image/jpeg",
                            headers={"Cache-Control": "public, max-age=3600",
                                     "X-Attribution": "Imagery © Google"})
    data = geo_provider.stitch_imagery(lat, lng, width_m, height_m, px_w, px_h)
    if data is None:
        raise HTTPException(404, "imagery unavailable")
    return Response(content=data, media_type="image/jpeg",
                    headers={"Cache-Control": "public, max-age=3600",
                             "X-Attribution": geo_provider.ESRI_ATTRIBUTION})


@router.get("/regions")
def regions() -> dict:
    return {
        "version": REGION_CONFIG_VERSION,
        "regions": {
            key: {"label": cfg["label"], "currency": cfg["currency"],
                  "fire_rule": cfg["fire_rule"], "edge_setback_m": cfg["edge_setback_m"],
                  "pathway_m": cfg["pathway_m"]}
            for key, cfg in REGIONS.items()
        },
    }
