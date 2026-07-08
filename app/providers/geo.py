"""Geocoding + aerial imagery provider.

- Geocoding: OSM Nominatim (free, CORS-friendly, light use with attribution).
- Imagery: Esri World Imagery tiles, stitched server-side into a georeferenced
  JPEG covering an exact ground-meter window. Esri explicitly permits tracing
  features from World Imagery (research/05 §2) — this is why the app doesn't
  use Google satellite tiles, whose ToS forbids deriving building outlines.

Both calls degrade gracefully: geocode failure returns the demo location,
imagery failure returns 404 and the frontend keeps its stylized backdrop.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import httpx
from PIL import Image, ImageFilter, ImageStat

from .. import config

USER_AGENT = "SolQuote-demo/1.0 (take-home assignment)"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
GOOGLE_GEOCODE_URL = "https://maps.googleapis.com/maps/api/geocode/json"
ESRI_TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ESRI_ATTRIBUTION = "Imagery © Esri, Maxar, Earthstar Geographics"

# Fallback anchor: the demo address's neighborhood (SE Portland, OR).
DEFAULT_LOCATION = {"lat": 45.5178, "lng": -122.6512}

ORIGIN_SHIFT = 20037508.342789244
TILE_SIZE = 256
ZOOM_LEVELS = (21, 20, 19)  # sharpest first; placeholder detection skips missing levels


def geocode(address: str) -> dict:
    """Address -> {lat, lng, matched, provider[, precision]}. Never raises.

    Google Geocoding is primary when a key is configured (rooftop-grade where
    available); OSM Nominatim keeps the keyless/offline path working."""
    if config.GOOGLE_MAPS_API_KEY:
        try:
            with httpx.Client(timeout=4.0) as client:
                resp = client.get(GOOGLE_GEOCODE_URL, params={
                    "address": address, "key": config.GOOGLE_MAPS_API_KEY,
                })
                resp.raise_for_status()
                data = resp.json()
            if data.get("status") == "OK" and data.get("results"):
                geometry = data["results"][0]["geometry"]
                loc = geometry["location"]
                return {"lat": float(loc["lat"]), "lng": float(loc["lng"]),
                        "matched": True, "provider": "google",
                        "precision": geometry.get("location_type", "UNKNOWN").lower()}
        except Exception:
            pass  # fall through to Nominatim

    try:
        with httpx.Client(timeout=4.0, headers={"User-Agent": USER_AGENT}) as client:
            resp = client.get(NOMINATIM_URL, params={"q": address, "format": "json", "limit": 1})
            resp.raise_for_status()
            results = resp.json()
        if results:
            return {"lat": float(results[0]["lat"]), "lng": float(results[0]["lon"]),
                    "matched": True, "provider": "nominatim"}
    except Exception:
        pass
    return {**DEFAULT_LOCATION, "matched": False, "provider": "default"}


def _mercator(lat: float, lng: float) -> tuple[float, float]:
    mx = lng * ORIGIN_SHIFT / 180.0
    my = math.log(math.tan((90 + lat) * math.pi / 360.0)) / (math.pi / 180.0) * ORIGIN_SHIFT / 180.0
    return mx, my


_cache: OrderedDict[tuple, bytes] = OrderedDict()
_CACHE_MAX = 120


# ---------- project imagery: Google's own RGB raster (0.1 m/px, HIGH quality) ----------
# Registered during HD extraction from the dataLayers rgb GeoTIFF — the very
# imagery the roof data was measured from, so the draft aligns with the photo
# perfectly. In-memory cache: a backend restart simply falls back to Esri.

_project_rasters: dict[str, dict] = {}
_PROJECT_RASTER_MAX = 24


def register_project_raster(project_id: str, rgb, transform, crs) -> None:
    _project_rasters[project_id] = {"rgb": rgb, "transform": transform, "crs": crs}
    while len(_project_rasters) > _PROJECT_RASTER_MAX:
        _project_rasters.pop(next(iter(_project_rasters)))


def crop_project_imagery(project_id: str, lat: float, lng: float,
                         width_m: float, height_m: float,
                         px_w: int, px_h: int) -> bytes | None:
    """Crop the cached Google RGB raster to the requested ground window.
    Returns None (→ Esri fallback) when uncached or the window leaves the raster."""
    entry = _project_rasters.get(project_id)
    if entry is None:
        return None
    from rasterio.warp import transform as warp_transform  # lazy: rasterio is heavy
    rgb, tfm, crs = entry["rgb"], entry["transform"], entry["crs"]
    xs, ys = warp_transform("EPSG:4326", crs, [lng], [lat])
    cx, cy = xs[0], ys[0]
    res = abs(tfm.a)  # meters per source pixel (projected CRS)
    half_w_px = (width_m / res) / 2
    half_h_px = (height_m / res) / 2
    col_c = (cx - tfm.c) / tfm.a
    row_c = (cy - tfm.f) / tfm.e
    left, top = col_c - half_w_px, row_c - half_h_px
    right, bottom = col_c + half_w_px, row_c + half_h_px
    height, width = rgb.shape[1], rgb.shape[2]
    if left < 0 or top < 0 or right > width or bottom > height:
        return None  # pan left the captured area — Esri takes over seamlessly
    window = rgb[:, int(top):int(bottom), int(left):int(right)]
    if window.shape[1] < 8 or window.shape[2] < 8:
        return None
    img = Image.fromarray(window.transpose(1, 2, 0))
    return finish_image(img, px_w, px_h)


def stitch_imagery(lat: float, lng: float, width_m: float, height_m: float,
                   px_w: int, px_h: int) -> bytes | None:
    """JPEG covering `width_m x height_m` ground meters centered on lat/lng,
    resampled to px_w x px_h so the frontend can overlay it 1:1 on its
    meter-space canvas. Returns None if tiles can't be fetched."""
    key = (round(lat, 6), round(lng, 6), round(width_m, 1), round(height_m, 1), px_w, px_h)
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]

    for zoom in ZOOM_LEVELS:
        data = _stitch_at_zoom(zoom, lat, lng, width_m, height_m, px_w, px_h)
        if data is not None:
            _cache[key] = data
            if len(_cache) > _CACHE_MAX:
                _cache.popitem(last=False)
            return data
    return None


def _stitch_at_zoom(zoom: int, lat: float, lng: float, width_m: float, height_m: float,
                    px_w: int, px_h: int) -> bytes | None:
    res = 156543.03392804097 / (2 ** zoom)           # mercator meters per source pixel
    cos_lat = math.cos(math.radians(lat))
    merc_w = width_m / cos_lat                       # ground meters -> mercator meters
    merc_h = height_m / cos_lat
    mx, my = _mercator(lat, lng)

    # Source pixel window in global pixel coordinates at this zoom.
    px_left = (mx - merc_w / 2 + ORIGIN_SHIFT) / res
    px_top = (ORIGIN_SHIFT - (my + merc_h / 2)) / res
    win_w = merc_w / res
    win_h = merc_h / res

    tile_x0 = int(px_left // TILE_SIZE)
    tile_y0 = int(px_top // TILE_SIZE)
    tile_x1 = int((px_left + win_w) // TILE_SIZE)
    tile_y1 = int((px_top + win_h) // TILE_SIZE)
    if (tile_x1 - tile_x0 + 1) * (tile_y1 - tile_y0 + 1) > 32:
        return None  # sanity cap

    mosaic = Image.new("RGB", ((tile_x1 - tile_x0 + 1) * TILE_SIZE, (tile_y1 - tile_y0 + 1) * TILE_SIZE))
    coords = [(tx, ty) for ty in range(tile_y0, tile_y1 + 1) for tx in range(tile_x0, tile_x1 + 1)]
    try:
        # Fetch tiles concurrently (httpx.Client is thread-safe) — a zoomed-out
        # window needs 20+ tiles and serial fetching makes the pan feel stuck.
        with httpx.Client(timeout=6.0, headers={"User-Agent": USER_AGENT}) as client:
            def fetch(coord: tuple[int, int]) -> tuple[int, int, Image.Image]:
                tx, ty = coord
                resp = client.get(ESRI_TILE_URL.format(z=zoom, y=ty, x=tx))
                resp.raise_for_status()
                return tx, ty, Image.open(BytesIO(resp.content)).convert("RGB")
            with ThreadPoolExecutor(max_workers=8) as pool:
                for tx, ty, tile in pool.map(fetch, coords):
                    mosaic.paste(tile, ((tx - tile_x0) * TILE_SIZE, (ty - tile_y0) * TILE_SIZE))
    except Exception:
        return None

    crop_left = px_left - tile_x0 * TILE_SIZE
    crop_top = px_top - tile_y0 * TILE_SIZE
    window = mosaic.crop((int(crop_left), int(crop_top),
                          int(crop_left + win_w), int(crop_top + win_h)))
    # Esri serves a flat-gray "Map data not yet available" placeholder (HTTP 200)
    # where a zoom level has no coverage — detect it by variance and fall back.
    if sum(ImageStat.Stat(window.convert("L")).stddev) < 10:
        return None
    return finish_image(window, px_w, px_h)


def finish_image(window: Image.Image, px_w: int, px_h: int) -> bytes:
    """Resize to the requested output, sharpen when we had to upscale
    (perceptually significant for aerial imagery), and encode."""
    upscale = px_w / max(1, window.width)
    out = window.resize((px_w, px_h), Image.LANCZOS)
    if upscale > 1.3:
        out = out.filter(ImageFilter.UnsharpMask(radius=2, percent=110, threshold=2))
    buf = BytesIO()
    out.save(buf, "JPEG", quality=88)
    return buf.getvalue()
