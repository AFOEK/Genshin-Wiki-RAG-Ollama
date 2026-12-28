from __future__ import annotations

import argparse
import logging
import sys
import time
import uvicorn

from pathlib import Path
from typing import Any
from dotenv import load_dotenv

RAG_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = RAG_ROOT.parent
for P in (str(RAG_ROOT), str(PROJECT_ROOT)):
    if P not in sys.path:
        sys.path.insert(0, P)

load_dotenv(PROJECT_ROOT / ".env")

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import Field
from pydantic.dataclasses import dataclass

from core.config import configure_runtime
from qna.engine import answer_question, retrieve_question_context
from qna.utils import load_cfg
from utils.logging_setup import setup_logging

log = logging.getLogger(__name__)

_CFG: dict[str, Any] = {}
_DEFAULT_RETRIEVER = "hybrid_all"
_DEFAULT_BACKEND: str | None = None
_PROFILE: str | None = None

@dataclass
class AskRequest():
    question: str = Field(..., min_length=1)
    retriever: str | None = None
    direct_top_k: int = Field(15, ge=1, le=200)
    broad_top_k: int = Field(80, ge=1, le=500)
    show_context: bool = False

@dataclass
class ChunkOut():
    chunk_id: int
    doc_id: int
    title: str
    source: str
    url: str
    text: str

@dataclass
class AskResponse():
    answer: str
    retriever: str
    elapsed_ms: float
    context: str | None = None
    chunks: list[ChunkOut] | None = None

def _init_config(profile, retriever, backend, finetune_mode=None):
    global _CFG, _DEFAULT_RETRIEVER, _DEFAULT_BACKEND, _PROFILE
    _PROFILE = profile
    _CFG = load_cfg(path=str(RAG_ROOT / "config.yaml") ,profile=profile, backend=backend, finetune_mode=finetune_mode)
    _DEFAULT_RETRIEVER = retriever or _CFG.get("retrieval", {}).get("default_retriever", "hybrid_all")
    _DEFAULT_BACKEND = None if backend == "finetune" else backend
    setup_logging(
        _CFG.get("logging", {}).get("file"),
        _CFG.get("logging", {}).get("level", "INFO")
    )
    configure_runtime(_CFG)
    log.info("[API] Config ready profile=%s, retriever=%s, backend=%s", profile, _DEFAULT_RETRIEVER, _DEFAULT_BACKEND)

app = FastAPI(title="Genshin RAG API", debug=True)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "profile": _PROFILE,
        "default_retriever": _DEFAULT_RETRIEVER,
        "default_backend": _DEFAULT_BACKEND
    }

@app.get("/config")
def config() -> dict[str, Any]:
    return {
        "profile": _PROFILE,
        "default_retriever": _DEFAULT_RETRIEVER,
        "backend": _DEFAULT_BACKEND,
        "qa_model": _CFG.get("ollama", {}).get("qa_model"),
        "embedding_model": _CFG.get("ollama", {}).get("embedding_model"),
        "faiss_index_mode": _CFG.get("faiss", {}).get("index_mode"),
        "reranker_mode": _CFG.get("reranker", {}).get("mode"),
        "retrieval_cache_enabled": bool(
            (_CFG.get("retrieval_cache", {}) or {}).get("enabled", False)
        ),
    }

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if not _CFG:
        raise HTTPException(500, "Config not initailized!")

    retriever = (req.retriever or "").strip() or _DEFAULT_RETRIEVER
    started = time.perf_counter()
    try:
        answer = answer_question(
            _CFG,
            req.question,
            retriever_name=retriever,
            direct_top_k=req.direct_top_k,
            broad_top_k=req.broad_top_k,
            backend=_DEFAULT_BACKEND
        )
    except Exception as ex:
        log.exception(f"[API] Answer question failed due to {ex}")
        raise HTTPException(500, f"{type(ex).__name__}: {ex}") from ex

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    out = AskResponse(answer=answer, retriever=retriever, elapsed_ms=elapsed_ms)

    if req.show_context:
        try:
            result = retrieve_question_context(
                _CFG,
                req.question,
                retriever_name=retriever,
                direct_top_k=req.direct_top_k,
                broad_top_k=req.broad_top_k,
                backend=_DEFAULT_BACKEND,
            )
            out.context = result.context
            out.chunks = [
                ChunkOut(
                    chunk_id=int(c["chunk_id"]),
                    doc_id=int(c["doc_id"]),
                    title=str(c.get("title") or ""),
                    source=str(c.get("source") or ""),
                    url=str(c.get("url") or ""),
                    text=str(c.get("text") or ""),
                )
                for c in result.selected_chunks
            ]
        except Exception as exc:
            log.exception("[API] context fetch failed")
            out.context = f"[context fetch failed: {type(exc).__name__}: {exc}]"

    return out

_dist = PROJECT_ROOT / "web" / "dist"
if _dist.is_dir():
    app.mount("/", StaticFiles(directory=str(_dist), html=True), name="static")

def main():
    ap = argparse.ArgumentParser(description="Genshin RAG QnA API")
    ap.add_argument("--profile", choices=["default", "hpc", "rpi5"], default=None)
    ap.add_argument("--retriever", default=None)
    ap.add_argument("--backend", default=None, choices=["ollama", "llamacpp", "llama.cpp", "finetune"])
    ap.add_argument("--finetune", type=str.lower, choices=["lora", "dvora"], default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    _init_config(args.profile, args.retriever, args.backend, args.finetune)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")

if __name__ == "__main__":
    main()