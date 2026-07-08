# SolQuote — Backend

The backend for **SolQuote**, an AI-assisted rooftop solar quotation system. It turns an
address or an uploaded drawing into an editable roof model, then computes the maximum panel
count and a quote. Built with **FastAPI + Shapely** (Python 3.13).

Design principle: **AI drafts, a human confirms, and everything after the confirmed model is
deterministic.** AI is used only for fuzzy extraction (satellite / drawing); panel packing and
pricing are exact, repeatable geometry and arithmetic.

The frontend is a separate repository: **[SolQuote/frontend](../frontend)**.

## What's real here

- **Panel-layout engine** (`app/engine/layout.py`) — Shapely geometry: usable area = face −
  edge/ridge setbacks − obstruction clearances, then an orientation + grid-offset sweep for the
  max panel count. Deterministic and unit-tested.
- **Quote engine** (`app/engine/quote.py`) — per-region config (US-OR, AU-NSW): setbacks, $/W
  tiers, tariffs, incentives; every line item carries its formula.
- **Satellite extraction** (`app/providers/`) — real **Google Solar API** (Building Insights +
  Data Layers) when a key is set, with an offline mock fallback.
- **Drawing extraction** — real **ezdxf** CAD parsing and **Gemini** vision drafting for
  scans/PDFs, behind a mandatory two-click scale calibration.

## Run it

Requires [uv](https://docs.astral.sh/uv/) (Python package manager).

```bash
uv sync
cp .env.example .env          # optional — add API keys for the real AI paths
uv run uvicorn app.main:app --port 8000
```

The API serves at `http://localhost:8000` (interactive docs at `/docs`). Without any keys it
runs in offline/mock mode, so the full flow still works.

## Tests

```bash
uv run pytest        # 34 tests: layout, quote, Solar-API mapper, DXF parser, drawing/vision
```

## Configuration

All configuration is via environment variables — see [`.env.example`](.env.example). Both keys
are optional; the app degrades gracefully to mock providers when they're absent.

> **Never commit `.env`** — it holds real API keys and is gitignored.
