"""Vision-LLM drawing extraction: Gemini reads a raster roof plan and drafts the
outline + dimension annotations.

Design constraints from the research (research/03): vision models read drawing
*text* at ~95% but geometry at 40–80%, so everything returned here is a DRAFT —
fractions of the image, rendered as a draggable overlay, gated behind the
mandatory two-click scale calibration. Live validation on a synthetic L-shaped
plan: correct 6-vertex topology, all three dimension labels read, coordinates
approximate — exactly the draft-plus-human-confirm contract.
"""

from __future__ import annotations

import base64
import json
import re

import httpx

from .. import config

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
FALLBACK_MODEL = "gemini-2.5-flash"

MIME_BY_EXT = {
    "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
    "webp": "image/webp", "pdf": "application/pdf",
}

PROMPT = """You are extracting roof geometry from a 2D architectural drawing for a solar quotation tool.
Analyze the image and return STRICT JSON only (no markdown fences), exactly this shape:
{"outline": [[fx, fy], ...], "dimensions": [{"text": "...", "status": "matched", "fx": 0.5, "fy": 0.5}, ...], "confidence": 0.0, "notes": "..."}
Rules:
- "outline": the main roof outline as 3-12 [fx, fy] vertices, fractions of image width/height (0-1), in drawing order.
- "dimensions": every dimension annotation you can read; status "matched" if clearly legible, "unreadable" otherwise; fx/fy = the label's position.
- "confidence": 0-1 for the outline accuracy.
- "notes": one short sentence."""


class VisionUnavailable(Exception):
    pass


def parse_response(text: str) -> dict:
    """Strict-but-forgiving parse of the model output. Pure — unit tested."""
    text = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    data = json.loads(text)

    outline = data.get("outline") or []
    if not (3 <= len(outline) <= 12):
        raise VisionUnavailable(f"outline has {len(outline)} vertices")
    clamped = [(min(1.0, max(0.0, float(fx))), min(1.0, max(0.0, float(fy))))
               for fx, fy in outline]

    dimensions = []
    for d in (data.get("dimensions") or [])[:12]:
        status = d.get("status", "matched")
        dimensions.append({
            "text": str(d.get("text", ""))[:24],
            "status": status if status in ("matched", "interpolated", "unreadable") else "matched",
            "fx": min(1.0, max(0.0, float(d.get("fx", 0.5)))),
            "fy": min(1.0, max(0.0, float(d.get("fy", 0.5)))),
        })

    confidence = min(1.0, max(0.0, float(data.get("confidence", 0.5))))
    return {"outline": clamped, "dimensions": dimensions, "confidence": confidence,
            "notes": str(data.get("notes", ""))[:200]}


def extract(image_bytes: bytes, mime_type: str) -> dict:
    if not config.GEMINI_API_KEY:
        raise VisionUnavailable("no GEMINI_API_KEY configured")
    payload = {
        "contents": [{"parts": [
            {"inline_data": {"mime_type": mime_type,
                             "data": base64.b64encode(image_bytes).decode()}},
            {"text": PROMPT},
        ]}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    models = [config.GEMINI_MODEL]
    if FALLBACK_MODEL not in models:
        models.append(FALLBACK_MODEL)

    last_error: Exception | None = None
    for model in models:
        try:
            with httpx.Client(timeout=90.0) as client:
                resp = client.post(
                    ENDPOINT.format(model=model),
                    headers={"x-goog-api-key": config.GEMINI_API_KEY,
                             "content-type": "application/json"},
                    json=payload,
                )
            if resp.status_code in (429, 404):   # quota/preview-access: try fallback model
                last_error = VisionUnavailable(f"{model}: HTTP {resp.status_code}")
                continue
            resp.raise_for_status()
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            return parse_response(text)
        except VisionUnavailable:
            raise
        except Exception as exc:  # network, schema drift, JSON errors
            last_error = exc
            continue
    raise VisionUnavailable(str(last_error))
