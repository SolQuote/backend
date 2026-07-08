"""SolQuote backend entry point. Run: uv run uvicorn app.main:app --port 8000"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import db
from .api import router

app = FastAPI(title="SolQuote API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
db.init()


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}
