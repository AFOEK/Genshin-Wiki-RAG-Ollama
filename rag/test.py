from __future__ import annotations

import argparse

from dotenv import load_dotenv
from pathlib import Path

from qna.utils import load_cfg
from qna.engine import answer_question
from utils.logging_setup import setup_logging
from core.config import configure_runtime

def main():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", required=True)
    ap.add_argument("--config", default="rag/config.yaml")
    ap.add_argument("--retriever",
        choices=[
            "sqlite",
            "faiss",
            "bm25",
            "splade",
            "turbovec",
            "graph",
            "hybrid",
            "hybrid_hyde",
            "hybrid_splade",
            "hybrid_turbovec",
            "hybrid_faiss_turbovec",
            "hybrid_hyde_turbovec",
            "hybrid_splade_turbovec",
            "hybrid_hyde_splade_turbovec",
            "hybrid_graph",
            "hybrid_all",
        ],
        default=None,
    )
    ap.add_argument("--direct_top_k", type=int, default=12)
    ap.add_argument("--broad_top_k", type=int, default=60)
    ap.add_argument("--summarize_batch_size", type=int, default=8)
    ap.add_argument("--profile", choices=["default", "hpc", "rpi5"], default=None)
    ap.add_argument("--backend", default=None, choices=["ollama", "llamacpp", "llama.cpp", "finetune"])
    ap.add_argument("--finetune", type=str.lower, choices=["lora", "dvora"], default=None)
    args = ap.parse_args()
    cfg = load_cfg(args.config, profile=args.profile, backend=args.backend, finetune_mode=args.finetune)
    retriever_name = (args.retriever or cfg.get("retrieval", {}).get("default_retriever", "hybrid"))
    backend = None if args.backend == "finetune" else args.backend
    setup_logging(
        cfg.get("logging", {}).get("file"),
        cfg.get("logging", {}).get("level", "INFO")
    )
    configure_runtime(cfg)
    answer = answer_question(
        cfg,
        args.question,
        retriever_name=retriever_name,
        direct_top_k=args.direct_top_k,
        broad_top_k=args.broad_top_k,
        summarize_batch_size=args.summarize_batch_size,
        backend=backend,
    )

    print("\n=== ANSWER ===\n")
    print(answer)

if __name__ == "__main__":
    main()