"""Production FastAPI server for the GridMind Energy Domain RAG Assistant.

Serves both the JSON API (`/health`, `/ask`) and the static frontend (`web/`)
from a single deployable server process (`uvicorn api:app`).
"""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.rag_engine import _get_engine, ask_question, get_index_stats

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "web"


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, description="User energy question")
    top_k: int = Field(default=8, ge=1, le=12, description="Number of FAISS chunks to retrieve")


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if raw:
        return [o.strip() for o in raw.split(",") if o.strip()]
    return [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:8500",
        "http://localhost:8500",
    ]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm up FAISS index, SQLite connection check, and embedder on startup."""
    await asyncio.to_thread(lambda: _get_engine()._ensure_loaded())
    yield


app = FastAPI(
    title="GridMind Energy RAG API",
    version="1.0.0",
    description="Hybrid SQLite + FAISS smart-meter and energy conservation QA API.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_origin_regex=os.getenv("CORS_ORIGIN_REGEX", r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
async def health() -> dict[str, Any]:
    """Return index readiness and non-sensitive provider configuration flags."""
    stats = await asyncio.to_thread(get_index_stats)
    engine = _get_engine()
    return {
        "status": "ok",
        "ready": engine._index is not None,
        "total_chunks": stats.get("total_chunks", 0),
        "txt_chunks": stats.get("txt_chunks", 0),
        "csv_chunks": stats.get("csv_chunks", 0),
        "unique_customers": stats.get("unique_customers", 0),
        "daily_rows": stats.get("daily_rows", 0),
        "providers": {
            "groq": bool(os.getenv("GROQ_API_KEY", "").strip()),
            "openrouter": bool(os.getenv("OPENROUTER_API_KEY", "").strip()),
        },
    }


@app.post("/ask")
async def ask(req: AskRequest) -> dict[str, Any]:
    """Run hybrid retrieval + LLM answer synthesis via `src.rag_engine.ask_question`."""
    t0 = time.perf_counter()
    result = await asyncio.to_thread(ask_question, req.query, top_k=req.top_k)
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "answer": result.get("answer", ""),
        "retrieved_sources": result.get("retrieved_sources", []),
        "provider": result.get("provider", "none"),
        "latency_s": elapsed,
    }


if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("api:app", host="0.0.0.0", port=port, reload=False)

