"""Runtime configuration. Reads environment variables, with a minimal .env loader
so local development needs no shell setup. Real keys never live in code."""

import os
from pathlib import Path


def _load_dotenv() -> None:
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()

GOOGLE_MAPS_API_KEY = os.environ.get("GOOGLE_MAPS_API_KEY", "")

# Option-B fidelity: refine drafts with Solar API dataLayers (mask + DSM).
# One extra dataLayers call per extraction (1,000 free/month, then $0.075).
SOLAR_HD = os.environ.get("SOLAR_HD", "1") not in ("0", "false", "no")

# Vision extraction for raster drawings (Google AI Studio key — separate from
# the Maps key). 2.5-flash is the free-tier-friendly default; paid keys can set
# GEMINI_MODEL=gemini-3-pro-preview (the drawing-benchmark leader).
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
