from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import re
import requests
import sqlite3
import sys
import time
import yaml
import threading
import traceback
import faiss
import gc

import numpy as np
import pandas as pd

from pathlib import Path
from contextlib import ExitStack, closing
from urllib.parse import unquote
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any
from copy import deepcopy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))

from utils.logging_setup import setup_logging
from core.embed import embed, embedding_model_name
from core.embedding_workspace import activate_hq_workspace
from core.paths import resolve_db_path, resolve_faiss_dir
from qna.engine import retrieve_question_context, build_grounded_answer_prompt
from qna.generators import generate
from qna.utils import extract_entity_terms, normalize_query_vec
from qna.types import RetrievalResult
from qna.retrievers import FaissRetriever, faiss_retriever_cache
from qna.retrieval_metrics import RetrievalMetrics, make_retrieval_metric_record, DenseRetrievalMetrics, make_dense_metric_record

REPO_ROOT = Path(__file__).resolve().parents[1]

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a retrieval-grounded Genshin Impact assistant. "
    "Answer using only the provided context. "
    "Do not invent unsupported facts. "
    "If the context is insufficient, state that there is not "
    "enough evidence."
)

REFUSAL_MARKERS = (
    "i don't have enough evidence",
    "not enough evidence",
    "cannot determine from the context",
    "context does not provide",
    "couldn't retrieve any relevant chunks",
    "does not explicitly mention",
    "not explicitly stated",
    "not provided in the context",
    "provided context does not",
    "insufficient information",
    "cannot be determined",
    "the context lacks",
)

ANSWER_STYLE_MARKERS = (
    "[chunk_id=",
    "supporting evidence:",
    "**supporting evidence:**",
)

BAD_QUESTION_PATTERNS = (
    r"\bofficial (?:english )?name\b",
    r"\bliteral meaning\b",
    r"\bpronunciation\b",
    r"\bromanization\b",
    r"\btransliteration\b",
    (
        r"\b(?:chinese|japanese|korean|spanish|"
        r"french|german|thai|portuguese|russian|"
        r"vietnamese|indonesian)"
        r"(?:\s*\([^)]*\))?\s+name\b"
    ),
)

NEGATIVE_VALIDATION_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable_from_candidate": {
            "type": "boolean",
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
        },
        "reason": {
            "type": "string",
            "maxLength": 300,
        },
    },
    "required": [
        "answerable_from_candidate",
        "confidence",
        "reason",
    ],
    "additionalProperties": False,
}

RETRIEVAL_TEST_VALIDATION_SCHEMA = {
    "type": "object",
    "properties": {
        "answer_supported": {"type": "boolean"},
        "question_unambiguous": {"type": "boolean"},
        "question_self_contained": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "reason": {"type": "string", "maxLength": 300},
    },
    "required": [
        "answer_supported", "question_unambiguous",
        "question_self_contained", "confidence", "reason",
    ],
    "additionalProperties": False,
}

_worker_local = threading.local()
_ollama_semaphore = threading.BoundedSemaphore(2)

@dataclass
class ChunkTaskResult:
    task_index: int
    chunk_id: int

    records: list[dict] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)

    retrieval_pairs: list[dict] = field(default_factory=list)
    double_negative_records: list[dict] = field(default_factory=list)
    negative_sft_records: list[dict] = field(default_factory=list)

    retrieval_metric_records: list[dict] = field(default_factory=list)
    retrieval_metric_error: int = 0

    skipped: int = 0
    errors: list[str] = field(default_factory=list)

def is_refusal(answer: str) -> bool:
    answer_l = answer.lower()
    return any(marker in answer_l for marker in REFUSAL_MARKERS)

def make_record_id(chunk_id: int, question: str) -> str:
    question_hash = hashlib.sha256(
        question.encode("utf-8")
    ).hexdigest()[:12]

    return f"genshin_{chunk_id}_{question_hash}"

def clean_text(text: str) -> str:
    text = text or ""
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def load_existing_sft_keys(path: Path) -> tuple[set[str], set[str]]:
    record_ids: set[str] = set()
    questions: set[str] = set()

    if not path.exists() or path.stat().st_size == 0:
        return record_ids, questions

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            record_id = str(row.get("id") or "").strip()
            if record_id:
                record_ids.add(record_id)

            metadata = row.get("metadata") or {}
            question = str(metadata.get("question") or "").strip().lower()
            question = re.sub(r"\s+", " ", question).strip()
            if question:
                questions.add(question)

    return record_ids, questions

def is_good_chunk(text: str, title: str, source: str) -> bool:
    t = (text or "").lower()
    title_l = (title or "").lower()

    if len(t) < 350:
        return False
    
    bad_markers = [
        "create your free account",
        "what can you do as a free member",
        "article watchlist",
        "game bookmarks",
        "comment rating",
        "all message boards",
        "friend requests",
        "post details",
        "data:image",
        "comments section",
    ]

    if any(b in t for b in bad_markers):
        return False

    bad_titles = [
        "comment",
        "message board",
        "gallery",
        "media",
        "change history",
    ]

    if any(b in title_l for b in bad_titles):
        return False

    return True

def load_cfg(path: str | None) -> dict:
    if not path:
        return {}

    p = Path(path)

    if not p.is_absolute() and not p.exists():
        p = REPO_ROOT / path

    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def expand_path(value: str | Path) -> Path:
    raw = str(value).strip()
    home = str(Path.home())
    raw = raw.replace("${HOME}", home).replace("$HOME", home)
    raw = os.path.expandvars(raw)
    return Path(raw).expanduser()


def resolve_db_path_from_cfg(cfg: dict) -> Path:
    storage = cfg.get("storage", {}) or {}
    db_rel = cfg.get("db_path", "data/genshin_rag.db")

    candidates = []

    primary = storage.get("primary_root")
    if primary:
        candidates.append((expand_path(primary) / db_rel).resolve())

    secondary = storage.get("secondary_root")
    if secondary:
        candidates.append((expand_path(secondary) / db_rel).resolve())

    for p in candidates:
        if p.exists():
            return p

    if candidates:
        return candidates[0]

    return Path(db_rel).resolve()

def cfg_options(raw: Any, defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    output: dict[str, Any] = dict(defaults or {})
    if not raw:
        return output

    if not isinstance(raw, dict):
        raise ValueError(f"Expected options dict, got {type(raw).__name__}")

    int_keys = {"num_ctx", "num_predict", "top_k", "seed"}
    float_keys = {
        "temperature",
        "top_p",
        "min_p",
        "repeat_penalty",
        "presence_penalty",
        "frequency_penalty",
        "mirostat",
        "mirostat_tau",
        "mirostat_eta",
    }

    passthrough_keys = {"stop"}
    allowed = int_keys | float_keys | passthrough_keys

    for key, value in raw.items():
        key = str(key).strip()
        if value is None:
            continue
        if key not in allowed:
            log.warning("[OPTIONS] ignoring unsupported Ollama option: %s=%r", key, value)
            continue
        if key in int_keys:
            output[key] = int(value)
        elif key in float_keys:
            output[key] = float(value)
        else:
            output[key] = value

    return output

def jitter_options(options: dict[str, Any], jitter_cfg: dict[str, Any] | None, rng: random.Random) -> dict[str, Any]:
    out = dict(options or {})

    jitter_cfg = jitter_cfg or {}
    if not cfg_bool(jitter_cfg.get("enabled"), False):
        return out

    def jfloat(name: str):
        lo_key = f"{name}_min"
        hi_key = f"{name}_max"

        if lo_key in jitter_cfg and hi_key in jitter_cfg:
            out[name] = float(rng.uniform(float(jitter_cfg[lo_key]), float(jitter_cfg[hi_key])))

    def jint(name: str):
        lo_key = f"{name}_min"
        hi_key = f"{name}_max"

        if lo_key in jitter_cfg and hi_key in jitter_cfg:
            out[name] = int(rng.randint(int(jitter_cfg[lo_key]), int(jitter_cfg[hi_key])))

    jfloat("temperature")
    jfloat("top_p")
    jfloat("min_p")
    jfloat("repeat_penalty")
    jfloat("presence_penalty")
    jfloat("frequency_penalty")
    jint("top_k")
    jint("num_predict")

    return out


def is_low_value_question(question: str) -> bool:
    question = re.sub(r"\s+", " ", question,).strip()
    if len(question) > 220:
        return True
    return any(re.search(pattern, question, flags=re.IGNORECASE) for pattern in BAD_QUESTION_PATTERNS)

def resolve_output_path(path_value: str, cfg: dict) -> Path:
    p = expand_path(path_value)

    if p.is_absolute():
        return p

    storage = cfg.get("storage", {}) or {}
    primary = storage.get("primary_root")

    if primary:
        return (expand_path(primary) / p).resolve()

    return p.resolve()


def cfg_bool(x, default: bool = False) -> bool:
    if x is None:
        return default
    return str(x).strip().lower() in ("1", "true", "yes", "y", "on")


def cfg_int(x, default: int) -> int:
    if x is None:
        return default
    return int(x)


def cfg_float(x, default: float) -> float:
    if x is None:
        return default
    return float(x)

def resolve_user_path(value: str | Path) -> Path:
    path = expand_path(value)
    if path.is_absolute():
        return path.resolve()
    return (REPO_ROOT / path).resolve()

def cfg_sources(x, default: str) -> list[str]:
    if x is None:
        x = default

    if isinstance(x, list):
        return [str(s).strip() for s in x if str(s).strip()]

    return [s.strip() for s in str(x).split(",") if s.strip()]

def get_worker_http_session() -> requests.Session:
    session = getattr(_worker_local, "http_session", None)

    if session is None:
        session = requests.Session()
        _worker_local.http_session = session

    return session

def normalize_for_match(text: str) -> str:
    text = str(text).casefold()
    text = re.sub(r"[^\w%.-]+", " ", text,)
    return re.sub(r"\s+", " ", text,).strip()

def candidate_contains_reference(reference_answer: str, candidate_text: str) -> bool:
    reference_key = normalize_for_match(reference_answer)
    candidate_key = normalize_for_match(candidate_text)
    if len(reference_key) < 8:
        return False
    return reference_key in candidate_key

def ollama_generate(base_url: str, model: str, prompt: str, timeout: int = 300, response_format: dict | str | None = None, temperature: float = 0.2, top_p: float = 0.9, repeat_penalty: float = 1.05, min_p: float = 0.05, thinking: bool | str | None = None, options: dict[str, Any] | None = None) -> str:
    request_options: dict[str, Any] = {
        "temperature": temperature,
        "top_p": top_p,
        "min_p": min_p,
        "repeat_penalty": repeat_penalty,
    }

    if options:
        request_options.update(options)

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "10m",
        "options": request_options,
    }

    if thinking is not None:
        payload["think"] = thinking

    if response_format is not None:
        payload["format"] = response_format

    with _ollama_semaphore:
        response = get_worker_http_session().post(f"{base_url.rstrip('/')}/api/generate", json=payload, timeout=timeout)
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            raise requests.HTTPError(
                f"{exc}; body={response.text[:1000]!r}; model={model!r}; url={response.url!r}"
            ) from exc

    data = response.json()
    thinking_trace = str(data.get("thinking") or "").strip()
    raw_answer = str(data.get("response") or "").strip()
    done_reason = str(data.get("done_reason") or "").strip().lower()
    if done_reason == "length":
        raise ValueError(
            "Ollama output was truncated because "
            f"num_predict was exhausted: model={model!r}, "
            f"response_chars={len(raw_answer)}, "
            f"output_tokens={data.get('eval_count')}"
        )
    answer = re.sub(r"<think>.*?</think>", "", raw_answer, flags=re.DOTALL | re.IGNORECASE,).strip()
    log.info(
    "[DATASET_OLLAMA] model=%s think=%r thinking_chars=%d "
    "response_chars=%d response_preview=%r "
    "prompt_tokens=%s output_tokens=%s "
    "done_reason=%r total_duration=%.2fs options=%s", model, thinking, len(thinking_trace), len(answer), answer[:120], data.get("prompt_eval_count"), data.get("eval_count"), done_reason, float(data.get("total_duration", 0)) / 1_000_000_000, request_options)

    if not answer:
        if thinking_trace or "<think>" in raw_answer.lower() or done_reason == "length":
            raise ValueError(
                f"Ollama produced thinking but no final answer: model={model!r}, "
                f"think={thinking!r}, done_reason={done_reason!r}, "
                f"thinking_chars={len(thinking_trace)}, raw_response_chars={len(raw_answer)}"
            )

        raise ValueError("Ollama returned an empty response")
    return answer

def stable_seed(*parts: Any) -> int:
    text = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)

def process_source_row(task_index: int, row: dict, *, cfg: dict, settings: dict[str, Any]) -> ChunkTaskResult:
    chunk_id = int(row["chunk_id"])
    result = ChunkTaskResult(task_index=task_index, chunk_id=chunk_id)
    doc_id = int(row["doc_id"])
    source = str(row.get("source") or "")
    url = str(row.get("url") or "")
    title = str(row.get("title") or "")
    text = clean_text(str(row.get("text") or ""))
    draft_rng = random.Random(stable_seed(settings["seed"], chunk_id, "draft"))
    answer_rng = random.Random(stable_seed(settings["seed"], chunk_id, "answer"))
    validator_rng = random.Random(stable_seed(settings["seed"], chunk_id, "validator"))

    if not is_good_chunk(text, title, source):
        result.skipped += 1
        result.rejected.append(
            {
                "reason": "source_chunk_not_useful",
                "positive_chunk_id": chunk_id,
                "positive_doc_id": doc_id,
                "source": source,
                "title": title,
            }
        )
        return result

    prompt = make_prompt(title=title, source=source, url=url, text=text[: settings["max_chars"]], n=settings["qa_per_chunk"])

    try:
        draft_options = jitter_options(
            settings.get("draft_options") or {},
            settings.get("draft_jitter") or {},
            draft_rng
        )
        raw = ollama_generate(settings["ollama_url"], settings["draft_model"], prompt, timeout=settings["request_timeout"], thinking=settings["draft_think"], options=draft_options)
        items = extract_json_array(raw)

    except Exception as exc:
        traceback_text = traceback.format_exc()
        result.skipped += 1
        result.rejected.append(
            {
                "reason": "draft_generation_failed",
                "positive_chunk_id": chunk_id,
                "positive_doc_id": doc_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback_text
            }
        )
        return result

    if not items:
        log.warning("[DRAFT_EMPTY] Retrying chunk_id=%d source=%s title=%r raw=%r", chunk_id, source, title, raw[:120])
        retry_prompt = (
        prompt + """
Retry instruction:
The source passed programmatic content filtering.
If it contains even one explicit factual statement, return exactly one
useful and directly supported question-reference_answer pair.

Do not return [] merely because the text is fragmentary, contains tables,
or lacks a complete article introduction.

Return [] only if there is genuinely no factual statement in the source.
""")
        retry_options = dict(draft_options)
        retry_options.update(
            {
                "temperature": 0.0,
                "top_p": 0.9,
                "top_k": 35,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "num_predict": 512,
            }
        )

        try:
            retry_raw = ollama_generate(
                settings["ollama_url"],
                settings["draft_model"],
                retry_prompt,
                timeout=settings["request_timeout"],
                thinking=False,
                options=retry_options,
            )

            items = extract_json_array(retry_raw)

        except Exception as exc:
            log.warning("[DRAFT_EMPTY] retry failed chunk_id=%d error=%s: %s", chunk_id, type(exc).__name__, exc)
        
        if not items:
            result.skipped += 1
            result.rejected.append(
                {
                    "reason": "draft_generator_returned_empty_array",
                    "positive_chunk_id": chunk_id,
                    "positive_doc_id": doc_id,
                }
            )
            return result

    positive = {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "text": text,
        "source": source,
        "url": url,
        "title": title,
    }

    for item in items[:settings["qa_per_chunk"]]:
        if not isinstance(item, dict):
            result.skipped += 1
            result.rejected.append(
                {
                    "reason": "draft_item_not_object",
                    "positive_chunk_id": chunk_id,
                    "positive_doc_id": doc_id,
                    "draft_item": item,
                }
            )
            continue

        question = str(item.get("question", "")).strip()
        reference_answer = str(item.get("reference_answer") or item.get("answer") or "").strip()

        if not question or not reference_answer:
            result.skipped += 1
            result.rejected.append(
                {
                    "reason": "missing_question_or_reference_answer",
                    "positive_chunk_id": chunk_id,
                    "positive_doc_id": doc_id,
                    "draft_item": item,
                }
            )
            continue

        try:
            answer_options = jitter_options(
                settings.get("answer_options") or {},
                settings.get("answer_jitter") or {},
                answer_rng,
            )

            if is_low_value_question(question):
                result.skipped += 1
                result.rejected.append(
                    {
                        "reason": "low_value_generated_question",
                        "question": question,
                        "reference_answer": reference_answer,
                        "positive_chunk_id": chunk_id,
                        "positive_doc_id": doc_id,
                    }
                )
                continue
            retrieval_started=time.perf_counter()
            retrieval=retrieve_question_context(cfg, question, retriever_name = settings["retriever_name"], direct_top_k = settings["direct_top_k"], backend = settings["backend"])
            retrieval_elapsed_ms=(time.perf_counter() - retrieval_started) * 1000.0
            result.retrieval_metric_records.append(make_retrieval_metric_record(retrieval, doc_id, latency_ms=retrieval_elapsed_ms))
            record, rejection, _= process_generated_pair(
                cfg,
                question=question,
                reference_answer=reference_answer,
                positive=positive,
                retriever_name=settings["retriever_name"],
                direct_top_k=settings["direct_top_k"],
                backend=settings["backend"],
                require_positive_document=settings["require_positive_document"],
                answer_model=settings["answer_model"],
                answer_think=settings["answer_think"],
                answer_options=answer_options,
                retrieval=retrieval,
            )

        except Exception as exc:
            traceback_text = traceback.format_exc()
            result.skipped += 1
            result.retrieval_metric_error += 1
            result.rejected.append(
                {
                    "reason": "processing_exception",
                    "question": question,
                    "reference_answer": reference_answer,
                    "positive_chunk_id": chunk_id,
                    "positive_doc_id": doc_id,
                    "error_type": type(exc).__name__,
                    "traceback": traceback_text,
                    "error": str(exc),
                }
            )
            continue

        if record is None:
            result.skipped += 1

            result.rejected.append(
                rejection
                or {
                    "reason": "unknown_pair_rejection",
                    "question": question,
                    "positive_chunk_id": chunk_id,
                    "positive_doc_id": doc_id,
                }
            )
            continue

        result.records.append(record)

        if settings["make_negatives"]:
            try:
                validator_options = jitter_options(
                    settings.get("validator_options") or {},
                    settings.get("validator_jitter") or {},
                    validator_rng,
                )
                hard_candidates = get_hard_negative_candidates(
                    retrieval,
                    positive,
                    pool_size=settings["negative_pool_size"],
                )

                hard_negatives = select_validated_negatives(
                    hard_candidates,
                    question=question,
                    reference_answer=reference_answer,
                    count=settings["hard_negative_count"],
                    ollama_url=settings["ollama_url"],
                    validator_model=settings["validator_model"],
                    min_confidence=settings[
                        "negative_min_confidence"
                    ],
                    timeout=settings["request_timeout"],
                    think=settings["validator_think"],
                    options=validator_options,
                )

                hard_doc_ids = {
                    int(candidate["doc_id"])
                    for candidate in hard_negatives
                }

                negative_conn = sqlite3.connect(
                    f"file:{settings['db_path']}?mode=ro",
                    uri=True,
                )
                negative_conn.row_factory = sqlite3.Row

                try:
                    easy_candidates = find_easy_negative_candidates(
                        negative_conn,
                        positive=positive,
                        question=question,
                        count=max(
                            settings["easy_negative_count"] * 4,
                            8,
                        ),
                        excluded_doc_ids=hard_doc_ids,
                        seed=settings["seed"],
                    )
                finally:
                    negative_conn.close()

                easy_negatives = select_validated_negatives(
                    easy_candidates,
                    question=question,
                    reference_answer=reference_answer,
                    count=settings["easy_negative_count"],
                    ollama_url=settings["ollama_url"],
                    validator_model=settings["validator_model"],
                    min_confidence=settings[
                        "negative_min_confidence"
                    ],
                    timeout= settings["request_timeout"],
                    think=settings["validator_think"],
                    options=validator_options,
                )

                if hard_negatives or easy_negatives:
                    pair_record = make_retrieval_pair_record(
                        base_id=record["id"],
                        question=question,
                        positive=positive,
                        hard_negatives=hard_negatives,
                        easy_negatives=easy_negatives,
                        max_chars=settings["negative_text_chars"],
                    )
                    result.retrieval_pairs.append(pair_record)

                double_record = make_double_negative_record(
                    base_id=record["id"],
                    question=question,
                    positive=positive,
                    hard_negatives=hard_negatives,
                    easy_negatives=easy_negatives,
                    max_chars=settings["negative_text_chars"],
                )

                if double_record is not None:
                    result.double_negative_records.append(
                        double_record
                    )

                selected_negatives = (
                    hard_negatives + easy_negatives
                )[: settings["negative_sft_per_positive"]]

                for negative in selected_negatives:
                    negative_type = (
                        "hard"
                        if int(negative["doc_id"]) in hard_doc_ids
                        else "easy"
                    )

                    negative_sft = make_negative_sft_record(
                        base_id=record["id"],
                        question=question,
                        negative=negative,
                        negative_type=negative_type,
                        max_chars=settings["negative_text_chars"],
                    )

                    result.negative_sft_records.append(
                        negative_sft
                    )
            except Exception as exc:
                traceback_text = traceback.format_exc()
                log.warning(
                "[NEGATIVE] generation failed "
                "chunk_id=%d question=%r err=%s: %s", chunk_id, question, type(exc).__name__, exc)

                result.rejected.append(
                    {
                        "reason": "negative_generation_failed",
                        "question": question,
                        "positive_chunk_id": chunk_id,
                        "positive_doc_id": doc_id,
                        "origin_record_id": record["id"],
                        "error_type": type(exc).__name__,
                        "traceback": traceback_text,
                        "error": str(exc),
                    }
                )

    if settings["sleep"] > 0:
        time.sleep(settings["sleep"])

    return result

def run_bounded_workers(rows: list[dict], *, workers: int, max_inflight: int, cfg: dict, settings: dict[str, Any]):
    if workers <= 0:
        raise ValueError(
            f"workers must be positive, got {workers}"
        )

    if max_inflight < workers:
        max_inflight = workers

    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="dataset",
    ) as executor:
        pending: dict[Future, int] = {}
        next_submit = 0

        while next_submit < len(rows) or pending:
            while (
                next_submit < len(rows)
                and len(pending) < max_inflight
            ):
                task_index = next_submit

                future = executor.submit(
                    process_source_row,
                    task_index,
                    rows[task_index],
                    cfg=cfg,
                    settings=settings,
                )

                pending[future] = task_index
                next_submit += 1

            completed, _ = wait(pending, timeout=60.0, return_when=FIRST_COMPLETED,)
            if not completed:
                log.warning("[DATASET] no worker completed in 60s; pending=%d " "(a worker may be stuck on an Ollama HTTP call)", len(pending),)
                completed = [f for f in pending if f.done()]

            for future in completed:
                task_index = pending.pop(future)

                try:
                    result = future.result()

                except Exception as exc:
                    traceback_text = traceback.format_exc()
                    result = ChunkTaskResult(
                        task_index=task_index,
                        chunk_id=int(
                            rows[task_index]["chunk_id"]
                        ),
                        skipped=1,
                        rejected=[
                            {
                                "reason": "worker_crashed",
                                "task_index": task_index,
                                "positive_chunk_id": int(
                                    rows[task_index]["chunk_id"]
                                ),
                                "error_type": type(exc).__name__,
                                "traceback": traceback_text,
                                "error": str(exc),
                            }
                        ],
                    )

                yield result

def extract_json_array(text: str) -> list[dict]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()

    start = text.find("[")
    end = text.rfind("]")

    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON array found in model output")

    data = json.loads(text[start:end + 1])

    if not isinstance(data, list):
        raise ValueError("Model output is not a JSON array")
    return data

def find_document_rank(chunks: list[dict], doc_id: int) -> int | None:
    for rank, chunk in enumerate(chunks, start=1):
        if int(chunk["doc_id"]) == int(doc_id):
            return rank
    return None

def compact_chunk(row: dict | sqlite3.Row, max_chars: int = 1400) -> dict:
    data = dict(row)

    return {
        "chunk_id": int(data["chunk_id"]),
        "doc_id": int(data["doc_id"]),
        "source": data.get("source"),
        "title": data.get("title"),
        "url": data.get("url"),
        "text": clean_text(data.get("text") or "")[:max_chars],
    }

def extract_json_object(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()

    start = text.find("{")
    end = text.rfind("}")

    if start < 0 or end <= start:
        raise ValueError("No JSON object found")

    data = json.loads(text[start:end + 1])

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")

    return data

def validate_negative_candidate(*, question: str, reference_answer: str, candidate: dict, ollama_url: str, validator_model: str, min_confidence: float, timeout: int, think: bool | str | None, options: dict[str, Any] | None = None) -> tuple[bool, dict]:
    candidate_text = clean_text(candidate.get("text") or "")
    if candidate_contains_reference(reference_answer, candidate_text,):
        return False, {
            "answerable_from_candidate": True,
            "confidence": 1.0,
            "reason": (
                "The candidate contains the "
                "reference-answer phrase."
            ),
            "deterministic_rejection": True,
        }
    candidate_context = f"Title: {candidate.get('title')}\nSource: {candidate.get('source')}\nURL: {candidate.get('url')}\n\nText:\n{clean_text(candidate.get('text') or '')[:1800]}"
    prompt = f"""
    Determine whether the candidate passage alone contains enough
    information to answer the question.

    Question:
    {question}

    Known factual answer:
    {reference_answer}

    Candidate passage:
    {candidate_context}

    Rules:
    - Judge only the candidate passage.
    - Do not treat an abstention such as "not enough information" as
    supporting the factual answer.
    - answerable_from_candidate must be true only when the passage
    contains the requested factual information.
    - Keep reason below 40 words.
    - Return only the required JSON object.
    """.strip()
    last_error: Exception | None = None
    for attempt in range(5):
        raw = ollama_generate(ollama_url, validator_model, prompt, timeout=timeout, response_format=NEGATIVE_VALIDATION_SCHEMA, temperature=0.0, thinking=think, options=options)
        try:
            result = json.loads(raw)
            break
        except json.JSONDecodeError as exc:
            last_error = exc
            log.warning("[NEGATIVE] malformed validator JSON attempt=%d/5 chunk_id=%s raw=%r", attempt + 1, candidate.get("chunk_id"), raw[:500])
    else:
        raise ValueError(f"Validator returned invalid JSON after 5 attempts: {last_error}")
    confidence = float(result["confidence"])
    answerable_from_candidate = bool(result["answerable_from_candidate"])
    valid_negative = (not answerable_from_candidate and confidence >= min_confidence)
    return valid_negative, result

def get_hard_negative_candidates(retrieval: RetrievalResult, positive: dict, *, pool_size: int) -> list[dict]:
    positive_doc_id = int(positive["doc_id"])

    output: list[dict] = []
    seen_docs = {positive_doc_id}

    for candidate in retrieval.candidate_chunks:
        candidate = dict(candidate)
        doc_id = int(candidate["doc_id"])

        if doc_id in seen_docs:
            continue

        text = clean_text(candidate.get("text") or "")
        title = candidate.get("title") or ""
        source = candidate.get("source") or ""

        if not is_good_chunk(text, title, source):
            continue

        seen_docs.add(doc_id)
        output.append(candidate)

        if len(output) >= pool_size:
            break

    return output

def select_validated_negatives(candidates: list[dict], *, question: str, reference_answer: str, count: int, ollama_url: str, validator_model: str, min_confidence: float, timeout: int, think: bool | str | None, options: dict[str, Any] | None = None,) -> list[dict]:
    accepted: list[dict] = []

    for candidate in candidates:
        try:
            valid, validation = validate_negative_candidate(
                question=question,
                reference_answer=reference_answer,
                candidate=candidate,
                ollama_url=ollama_url,
                validator_model=validator_model,
                min_confidence=min_confidence,
                timeout=timeout,
                think=think,
                options=options
            )
        except Exception as exc:
            log.warning(
                "[NEGATIVE] validation failed chunk_id=%s: %s",
                candidate.get("chunk_id"),
                exc,
            )
            continue

        if not valid:
            continue

        candidate = dict(candidate)
        candidate["negative_validation"] = validation
        accepted.append(candidate)

        if len(accepted) >= count:
            break

    return accepted

def find_easy_negative_candidates(conn: sqlite3.Connection, *, positive: dict, question: str, count: int, excluded_doc_ids: set[int], seed: int, max_attempts: int = 100) -> list[dict]:
    cur = conn.cursor()
    cur.execute("SELECT MAX(chunk_id) FROM chunks")
    max_chunk_id = int(cur.fetchone()[0] or 0)

    if max_chunk_id <= 0:
        return []

    entity_terms = [
        term.lower()
        for term in extract_entity_terms(question)
        if len(term) >= 3
    ]

    rng = random.Random(
        seed + int(positive["chunk_id"])
    )

    output: list[dict] = []
    seen_docs = {
        int(positive["doc_id"]),
        *excluded_doc_ids,
    }

    for _ in range(max_attempts):
        if len(output) >= count:
            break

        start_id = rng.randint(1, max_chunk_id)

        cur.execute(
            """
            SELECT
                c.chunk_id,
                c.doc_id,
                c.text,
                d.source,
                d.url,
                d.title
            FROM chunks c
            JOIN docs d ON d.doc_id = c.doc_id
            WHERE c.chunk_id >= ?
              AND c.is_active = 1
              AND COALESCE(d.status, 1) = 1
            ORDER BY c.chunk_id
            LIMIT 16
            """,
            (start_id,),
        )

        for row in cur.fetchall():
            candidate = dict(row)
            doc_id = int(candidate["doc_id"])

            if doc_id in seen_docs:
                continue

            text = clean_text(candidate.get("text") or "")
            title = candidate.get("title") or ""
            combined = f"{title}\n{text}".lower()

            if len(text) < 350:
                continue

            if any(term in combined for term in entity_terms):
                continue

            if not is_good_chunk(
                text,
                title,
                candidate.get("source") or "",
            ):
                continue

            seen_docs.add(doc_id)
            output.append(candidate)

            if len(output) >= count:
                break

    return output

def make_prompt(title: str, source: str, url: str, text: str, n: int) -> str:
    return f"""
You are generating candidate supervised fine-tuning examples
for a retrieval-grounded Genshin Impact assistant.

Use ONLY the source context below.

Generate {n} high-quality question and reference-answer pairs.

Return format:
- Return valid JSON only.
- Return a JSON array.
- Each item must have exactly:
  - question
  - reference_answer

Hard rules:
- The reference_answer must be directly supported by the source context.
- Do not use external knowledge.
- Do not ask questions requiring information absent from the source.
- Do not generate questions about page metadata, comments, navigation, ads, membership prompts, unrelated links, or boilerplate.
- The source has already passed a programmatic usefulness filter.
- Even if the text is fragmentary, extract the clearest explicit factual claim that can support a useful question.
- Do not return an empty array merely because the source is imperfectly formatted.
- Do not generate questions where the answer is only identical to the page title.
- Do not generate vague questions like "What is this page about?"
- Keep reference answers concise but complete.

Retrieval-friendly question rules:
- Every question must include the main entity name from the Source title when applicable.
- Prefer questions that a real player would ask.
- Prefer gameplay, build, material, location, quest, lore, event, enemy, item-use, or mechanic questions.
- Avoid alternate-language-name questions unless the source context is clearly a language table.
- Avoid asking about Japanese, Korean, Spanish, French, Thai, German, Portuguese, Chinese, or pronunciation unless the source is specifically about names/translations.
- Avoid questions about lists of unrelated names unless the source clearly explains the relationship between them.
- Avoid questions whose answer depends only on one isolated title line.

Quality rules:
- Each question should be answerable from the source context alone.
- Each reference_answer should use the same entity names and terminology found in the source.
- Do not over-explain.
- Do not invent recommendations, rankings, locations, versions, materials, or mechanics.
- If only one good question can be made, return only one item.
- Return [] only when the source contains no explicit factual claim from which any directly supported question can be formed.

Good example:
[
  {{
    "question": "What materials are needed to ascend Zhongli?",
    "reference_answer": "Zhongli's ascension materials include ... "
  }}
]

Bad examples:
[
  {{
    "question": "What is the official English name?",
    "reference_answer": "The official English name is Brightwood Room Doors."
  }},
  {{
    "question": "What are the Japanese and Korean names?",
    "reference_answer": "..."
  }},
  {{
    "question": "What is this page about?",
    "reference_answer": "..."
  }}
]

Source title:
{title}

Source name:
{source}

Source URL:
{url}

Source context:
{text}
""".strip()

def fetch_chunks(conn: sqlite3.Connection, *, sources: list[str], limit: int, min_chars: int, max_chars: int, seed: int) -> list[sqlite3.Row]:
    source_placeholders = ",".join("?" for _ in sources)

    cur = conn.cursor()
    cur.execute(
        f"""
        SELECT
            c.chunk_id,
            c.doc_id,
            c.text,
            d.source,
            d.url,
            d.title
        FROM chunks c
        JOIN docs d ON d.doc_id = c.doc_id
        WHERE c.is_active = 1
        AND COALESCE(d.status, 1) = 1
        AND d.source IN ({source_placeholders})
        AND LENGTH(c.text) BETWEEN ? AND ?
        ORDER BY (
            (c.chunk_id * 1103515245 + ?) % 2147483647
        )
        LIMIT ?
        """,
        (
            *sources,
            min_chars,
            max_chars,
            seed,
            limit,
        ),
    )

    return cur.fetchall()

def has_answer_style_artifact(answer: str) -> bool:
    lowered = answer.lower()
    if any(marker in lowered for marker in ANSWER_STYLE_MARKERS):
        return True
    return bool(re.search(r"(?mi)^\s*\*{0,2}answer\*{0,2}\s*:", answer))

def process_generated_pair(cfg: dict, *, question: str, reference_answer: str, positive: dict, retriever_name: str, direct_top_k: int, backend: str | None, require_positive_document: bool,answer_model: str = "llama3.2:3b", answer_think: bool | str | None = None, answer_options: dict[str, Any] | None = None, retrieval: RetrievalResult | None = None) -> tuple[dict | None, dict | None, RetrievalResult]:
    if retrieval is None:
        retrieval = retrieve_question_context(cfg, question, retriever_name = retriever_name, direct_top_k = direct_top_k, backend = backend)

    candidate_doc_rank = find_document_rank(retrieval.candidate_chunks, int(positive["doc_id"]))
    selected_doc_rank = find_document_rank(retrieval.selected_chunks, int(positive["doc_id"]))

    if (require_positive_document and selected_doc_rank is None):
        return None, {
            "reason": "positive_document_not_retrieved",
            "question": question,
            "reference_answer": reference_answer,
            "positive_chunk_id": int(
                positive["chunk_id"]
            ),
            "positive_doc_id": int(
                positive["doc_id"]
            ),
            "candidate_doc_rank": candidate_doc_rank,
            "selected_chunk_ids": retrieval.diagnostics.get(
                "selected_chunk_ids",
                [],
            ),
        }, retrieval

    if not retrieval.context.strip():
        return None, {
            "reason": "empty_retrieved_context",
            "question": question,
            "positive_chunk_id": int(
                positive["chunk_id"]
            ),
            "positive_doc_id": int(
                positive["doc_id"]
            ),
        }, retrieval

    answer_style_cfg = cfg.get("answer_style", {}) or {}
    answer_prompt = build_grounded_answer_prompt(question, retrieval.context, intent=retrieval.intent, build_subtypes=retrieval.build_subtypes, max_recommendations=int(answer_style_cfg.get("max_build_recommendations", 5)))
    answer_prompt += """
Dataset response rules:
- Return only the direct answer.
- Keep the answer concise and complete.
- Do not include chunk IDs.
- Do not include source citations.
- Do not include a Supporting Evidence section.
- Do not include an Answer: label.
- Do not repeat the answer.
""".rstrip()
    final_answer = str(generate(cfg, answer_prompt, model_override=answer_model, think_override=answer_think, options_override=answer_options)).strip()

    if has_answer_style_artifact(final_answer):
        return None, {
            "reason": "answer_style_artifact",
            "question": question,
            "final_answer": final_answer,
            "positive_chunk_id": int(
                positive["chunk_id"]
            ),
        }, retrieval

    if not final_answer:
        return None, {
            "reason": "empty_generated_answer",
            "question": question,
            "positive_chunk_id": int(
                positive["chunk_id"]
            ),
        }, retrieval

    if is_refusal(final_answer):
        return None, {
            "reason": "generator_refused",
            "question": question,
            "reference_answer": reference_answer,
            "final_answer": final_answer,
            "positive_chunk_id": int(
                positive["chunk_id"]
            ),
            "selected_chunk_ids": retrieval.diagnostics.get(
                "selected_chunk_ids",
                [],
            ),
        }, retrieval

    intent = retrieval.intent
    subtypes = sorted(retrieval.build_subtypes)
    entity_terms = extract_entity_terms(question)
    record_id = make_record_id(int(positive["chunk_id"]), question)

    user_content = (
        f"Question:\n{question}\n\n"
        f"Context:\n{retrieval.context}")

    record = {
        "id": record_id,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_content,
            },
            {
                "role": "assistant",
                "content": final_answer,
            },
        ],
        "metadata": {
            "type": "retrieval_grounded_sft",
            "question": question,
            "reference_answer": reference_answer,
            "source": positive["source"],
            "url": positive["url"],
            "title": positive["title"],
            "positive_chunk_id": int(
                positive["chunk_id"]
            ),
            "positive_doc_id": int(
                positive["doc_id"]
            ),
            "intent": intent,
            "build_subtypes": subtypes,
            "entity_terms": entity_terms,
            "retriever": retriever_name,
            "candidate_doc_rank": candidate_doc_rank,
            "selected_doc_rank": selected_doc_rank,
            "retrieved_chunk_ids": (retrieval.diagnostics.get("selected_chunk_ids", [])),
            "query_decomposition_used": bool(retrieval.diagnostics.get("query_decomposition_used", False)),
            "decomposition_subqueries": list(retrieval.diagnostics.get("decomposition_subqueries", [])),
            "multi_hop_used": bool(retrieval.diagnostics.get("multi_hop_used", False)),
            "multi_hop_queries": list(retrieval.diagnostics.get("multi_hop_queries", [])),
            "strict_fts_query": (retrieval.strict_fts_query),
            "retrieval_validated": selected_doc_rank is not None,
            "answer_support_validated": False,
            "human_verified": False,
        },
    }

    return record, None, retrieval

def make_negative_sft_record(*, base_id: str, question: str, negative: dict, negative_type: str, max_chars: int) -> dict:
    context = (
        f"[chunk_id={negative['chunk_id']}] "
        f"[source_name={negative.get('source')}]\n"
        f"Title: {negative.get('title')}\n"
        f"URL: {negative.get('url')}\n\n"
        f"{clean_text(negative.get('text') or '')[:max_chars]}"
    )
    validation = (negative.get("negative_validation") or {})

    return {
        "id": (
            f"{base_id}_negative_"
            f"{negative_type}_{negative['chunk_id']}"
        ),
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\n"
                    f"Context:\n{context}"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "I don't have enough evidence in the "
                    "provided context to answer that."
                ),
            },
        ],
        "metadata": {
            "type": "negative_answerability",
            "negative_type": negative_type,
            "origin_record_id": base_id,
            "negative_chunk_id": int(
                negative["chunk_id"]
            ),
            "negative_doc_id": int(
                negative["doc_id"]
            ),
            "source": negative.get("source"),
            "title": negative.get("title"),
            "url": negative.get("url"),
            "retrieval_validated": True,
            "negative_answerability_validated": (not bool(validation.get("answerable_from_candidate", True))),
            "negative_validation_confidence": float(validation.get("confidence", 0.0)),
            "negative_validation_reason": str(validation.get("reason", "")),
            "human_verified": False,
        },
    }

def make_retrieval_pair_record(*, base_id: str, question: str, positive: dict, hard_negatives: list[dict], easy_negatives: list[dict], max_chars: int) -> dict:
    return {
        "id": f"{base_id}_retrieval",
        "origin_record_id": base_id,
        "query": question,
        "positive": compact_chunk(
            positive,
            max_chars,
        ),
        "hard_negatives": [
            compact_chunk(row, max_chars)
            for row in hard_negatives
        ],
        "easy_negatives": [
            compact_chunk(row, max_chars)
            for row in easy_negatives
        ],
    }

def make_double_negative_record(*, base_id: str, question: str, positive: dict, hard_negatives: list[dict], easy_negatives: list[dict], max_chars: int) -> dict | None:
    negative_items: list[tuple[str, dict]] = []

    if hard_negatives:
        negative_items.append(
            ("hard", hard_negatives[0])
        )

    if easy_negatives:
        negative_items.append(
            ("easy", easy_negatives[0])
        )

    if len(negative_items) < 2 and len(hard_negatives) > 1:
        negative_items.append(
            ("hard", hard_negatives[1])
        )

    if len(negative_items) < 2:
        return None

    first_type, first = negative_items[0]
    second_type, second = negative_items[1]

    return {
        "id": f"{base_id}_double_negative",
        "origin_record_id": base_id,
        "query": question,
        "positive": compact_chunk(
            positive,
            max_chars,
        ),
        "negative_1": {
            "type": first_type,
            **compact_chunk(first, max_chars),
        },
        "negative_2": {
            "type": second_type,
            **compact_chunk(second, max_chars),
        },
    }

def normalize_document_title(title: str) -> str:
    return normalize_for_match(unquote(str(title or "")).replace("_", " "))

def normalize_document_url(url: str) -> str:
    return unquote(str(url or "")).strip().rstrip("/").casefold()

def load_test_exclusions(paths: list[str]) -> dict:
    titles, urls, questions = set(), set(), set()

    def add_document(title, url):
        if title:
            titles.add(normalize_document_title(title))
        if url:
            urls.add(normalize_document_url(url))

    for raw_path in paths:
        path = resolve_user_path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                metadata = row.get("metadata") or {}
                question = row.get("question") or row.get("query") or metadata.get("question")
                if question:
                    questions.add(normalize_for_match(question))
                add_document(metadata.get("title"), metadata.get("url"))
                add_document(row.get("title"), row.get("url"))

                for key in ("positive", "negative_1", "negative_2"):
                    passage = row.get(key) or {}
                    if isinstance(passage, dict):
                        add_document(passage.get("title"), passage.get("url"))

                for message in row.get("messages", []):
                    if message.get("role") != "user":
                        continue
                    content = message.get("content", "")
                    headers = re.findall(
                        r"(?m)^\[chunk_id=\d+\]\s*title=(.*?)\s*\|\s*source=.*?\s*\|\s*url=([^\n]*)",
                        content,
                    )
                    for title, url in headers:
                        add_document(title, url)

    if not titles and not urls:
        raise RuntimeError("No historical document identities found in exclusion datasets")

    log.info("[TEST_EXCLUSION] titles=%d urls=%d questions=%d", len(titles), len(urls), len(questions))
    return {"titles": titles, "urls": urls, "questions": questions}

def is_excluded_test_document(row: dict, exclusions: dict) -> bool:
    title = normalize_document_title(row.get("title"))
    url = normalize_document_url(row.get("url"))
    return (
        (bool(title) and title in exclusions["titles"]) or (bool(url) and url in exclusions["urls"])
    )

def corpus_fingerprint(db_path: Path) -> dict:
    digest = hashlib.sha256()
    count = 0
    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        rows = conn.execute("""
            SELECT c.chunk_id, c.doc_id, c.text, d.title, d.source, d.url
            FROM chunks c
            JOIN docs d ON d.doc_id = c.doc_id
            WHERE c.is_active = 1 AND COALESCE(d.status, 1) = 1
            ORDER BY c.chunk_id
        """)
        for row in rows:
            digest.update(json.dumps(list(row), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            digest.update(b"\n")
            count += 1

    if count == 0:
        raise RuntimeError("Active corpus is empty")
    return {"sha256": digest.hexdigest(), "chunks": count}

def validate_test_question(
    *, question: str, reference_answer: str, source_text: str,
    title: str, ollama_url: str, validator_model: str,
    timeout: int, think, options: dict, min_confidence: float = 0.90,
) -> tuple[bool, dict]:
    prompt = f"""
Evaluate the following question and reference answer for a semantic retrieval benchmark.
Use ONLY the supplied source passage.

Source title: {title}
Source passage:
{source_text}

Question: {question}
Reference answer: {reference_answer}

Rules:
- answer_supported: true only if the passage directly supports the complete reference answer.
- question_unambiguous: true only if the question has a clear intended meaning.
- question_self_contained: true only if the question is understandable without seeing the passage.
- Reject questions requiring external information or referring to an unspecified entity.
- Reject unsupported, incomplete, misleading, or contradictory answers.
- Return a JSON object matching the requested schema.
""".strip()

    raw = ollama_generate(
        ollama_url, validator_model, prompt,
        timeout=timeout,
        response_format=RETRIEVAL_TEST_VALIDATION_SCHEMA,
        temperature=0.0, thinking=think, options=options,
    )
    result = extract_json_object(raw)
    confidence = float(result["confidence"])
    valid = (
        result["answer_supported"] is True
        and result["question_unambiguous"] is True
        and result["question_self_contained"] is True
        and min_confidence <= confidence <= 1.0
    )
    return valid, result

def generate_retrieval_test(cfg: dict, args) -> None:
    ds_cfg = cfg.get("dataset_creation", {}) or {}
    test_cfg = cfg.get("retrieval_test_creation", {}) or {}
    ollama_cfg = cfg.get("ollama", {}) or {}

    db_path = resolve_db_path(cfg)
    output_path = resolve_user_path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    target = int(args.limit or test_cfg.get("target_questions", 1000))
    seed = int(args.seed if args.seed is not None else test_cfg.get("seed", 7027))
    min_chars = int(args.min_chars or test_cfg.get("min_chars", 350))
    max_chars = int(args.max_chars or test_cfg.get("max_chars", 2500))
    candidate_limit = int(args.candidate_limit or max(target * 10, 1000))
    min_confidence = float(test_cfg.get("minimum_validation_confidence", 0.90))
    timeout = int(ds_cfg.get("request_timeout", 600))
    sources = cfg_sources(args.sources, ds_cfg.get("sources", "genshin_wiki,kqm_tcl,kqm_news,honey,genshin_gg,game8"))

    if target < 1 or candidate_limit < target:
        raise ValueError("Invalid target or candidate limit")
    if not args.exclude_dataset:
        raise ValueError("Provide the original training and validation datasets using --exclude-dataset")
    if output_path.exists():
        raise FileExistsError(f"Completed benchmark already exists: {output_path}")

    ollama_url = args.ollama_url or ds_cfg.get("ollama_url") or ollama_cfg.get("base_url", "http://localhost:11434")
    draft_model = args.model or ds_cfg.get("draft_model") or ollama_cfg.get("qa_model")
    validator_model = test_cfg.get("validator_model") or ds_cfg.get("validator_model") or draft_model
    draft_options = cfg_options(test_cfg.get("draft_options"), {
        "temperature": 0.15, "top_p": 0.9, "num_predict": 512,
    })
    validator_options = cfg_options(test_cfg.get("validator_options"), {
        "temperature": 0.0, "top_p": 0.9, "num_predict": 256,
    })

    exclusions = load_test_exclusions(args.exclude_dataset)
    corpus = corpus_fingerprint(db_path)
    log.info("[TEST] corpus=%s chunks=%d", corpus["sha256"], corpus["chunks"])

    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        source_rows = fetch_chunks(
            conn, sources=sources, limit=candidate_limit,
            min_chars=min_chars, max_chars=max_chars, seed=seed,
        )

    candidates = [dict(row) for row in source_rows]
    candidates = [row for row in candidates if not is_excluded_test_document(row, exclusions)]
    log.info("[TEST] candidates after historical exclusion=%d", len(candidates))

    partial_path = output_path.with_suffix(output_path.suffix + ".partial")
    accepted, rejected, processed = 0, 0, 0
    seen_questions = set(exclusions["questions"])
    seen_docs = set()
    seen_ids = set()

    if partial_path.exists():
        if not args.append:
            raise FileExistsError(f"Partial benchmark exists. Resume using --append: {partial_path}")
        with partial_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record["corpus_sha256"] != corpus["sha256"] or record["generation_seed"] != seed:
                    raise RuntimeError("Partial benchmark corpus or seed mismatch")
                seen_questions.add(normalize_for_match(record["question"]))
                seen_docs.add(int(record["positive_doc_id"]))
                seen_ids.add(record["id"])
                accepted += 1

    with partial_path.open("a" if partial_path.exists() else "x", encoding="utf-8") as output:
        for row in candidates:
            if accepted >= target:
                break

            chunk_id, doc_id = int(row["chunk_id"]), int(row["doc_id"])
            title, source, url = str(row.get("title") or ""), str(row.get("source") or ""), str(row.get("url") or "")
            raw_text = str(row.get("text") or "")
            text = clean_text(raw_text)[:max_chars]

            if doc_id in seen_docs or not is_good_chunk(text, title, source):
                continue

            processed += 1
            prompt = make_prompt(title=title, source=source, url=url, text=text, n=1)

            try:
                raw = ollama_generate(
                    ollama_url, draft_model, prompt,
                    timeout=timeout, thinking=False,
                    options={**draft_options, "seed": stable_seed(seed, chunk_id, "test_draft") % (2**31 - 1)},
                )
                items = extract_json_array(raw)
                if not items or not isinstance(items[0], dict):
                    rejected += 1
                    continue

                item = items[0]
                question = str(item.get("question") or "").strip()
                reference_answer = str(item.get("reference_answer") or item.get("answer") or "").strip()
                question_key = normalize_for_match(question)

                if not question or not reference_answer or is_low_value_question(question):
                    rejected += 1
                    continue
                if question_key in seen_questions:
                    rejected += 1
                    continue

                valid, validation = validate_test_question(
                    question=question, reference_answer=reference_answer,
                    source_text=text, title=title, ollama_url=ollama_url,
                    validator_model=validator_model, timeout=timeout,
                    think=False, options=validator_options,
                    min_confidence=min_confidence,
                )
                if not valid:
                    rejected += 1
                    continue

            except (ValueError, KeyError, TypeError) as exc:
                log.warning("[TEST] Rejected chunk=%d: %s", chunk_id, exc)
                rejected += 1
                continue

            record_id = make_record_id(chunk_id, question)
            if record_id in seen_ids:
                continue

            record = {
                "id": record_id,
                "question": question,
                "reference_answer": reference_answer,
                "positive_chunk_id": chunk_id,
                "positive_doc_id": doc_id,
                "title": title,
                "source": source,
                "url": url,
                "source_text_sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
                "corpus_sha256": corpus["sha256"],
                "corpus_chunks": corpus["chunks"],
                "generation_seed": seed,
                "draft_model": draft_model,
                "validator_model": validator_model,
                "semantic_validated": True,
                "validation": validation,
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            seen_questions.add(question_key)
            seen_docs.add(doc_id)
            seen_ids.add(record_id)
            accepted += 1

            log.info("[TEST] accepted=%d/%d rejected=%d processed=%d", accepted, target, rejected, processed)

    if accepted < target:
        raise RuntimeError(f"Only {accepted}/{target} accepted. Increase --candidate-limit and resume with --append")

    if corpus_fingerprint(db_path) != corpus:
        raise RuntimeError("Corpus changed during test generation. Do not use this benchmark.")

    partial_path.replace(output_path)
    log.info("[TEST_COMPLETE] questions=%d rejected=%d output=%s", accepted, rejected, output_path)


def load_benchmark(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            metadata = row.get("metadata") or {}
            positive = row.get("positive") or {}
            question = (row.get("question") or metadata.get("question"))
            chunk_id = row.get("positive_chunk_id", metadata.get("positive_chunk_id", positive.get("chunk_id")))
            doc_id = row.get("positive_doc_id", metadata.get("positive_doc_id", positive.get("doc_id")))
            if not question:
                raise ValueError(f"Missing question on line {line_number}")
            if chunk_id is None or doc_id is None:
                raise ValueError(f"Missing relevance labels on line " f"{line_number}")
            rows.append({
                "id": str(row.get("id") or f"query_{line_number}"),
                "question": question,
                "positive_chunk_id": int(chunk_id),
                "positive_doc_id": int(doc_id),
                "corpus_sha256": row.get("corpus_sha256"),
                "source_text_sha256": row.get("source_text_sha256"),
            })
    if not rows:
        raise RuntimeError("Empty benchmark dataset")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate benchmark query identifiers")
    return rows

def configure_model(base_cfg: dict, model_dir: Path) -> dict:
    cfg = deepcopy(base_cfg)
    model_dir = model_dir.resolve()
    metadata_path = (model_dir / "quantum_config.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    mode = metadata["adapter_mode"]
    seed = metadata["seed"]
    regime = (
        "noise"
        if metadata.get("use_ibm_fake_noise")
        else (
            "ideal"
            if metadata.get("shots") is None
            else "ideal_shots"
        )
    )
    preset = (metadata.get("module_target_preset") or "pooled")
    model_id = (f"{regime}__{mode}__{preset}" f"__seed_{seed}")

    cfg.setdefault("runtime", {}).update({
        "embedding_provider": "quantum_peft",
        "faiss_expected_model": "runtime",
        "faiss_model_mismatch": "error",
    })

    cfg.setdefault("quantum_peft", {}).update({
        "model_dir": str(model_dir),
        "model_id": model_id,
        "weights_kind": "adapter",
        "auto_prepare": True,
        "query_max_length": int(metadata.get("query_max_length", 80)),
        "document_max_length": int(metadata.get("document_max_length", 320)),
        "include_document_title": True,
    })
    cfg.setdefault("embedding_workspace", {}).update({"enabled": True, "build_turbovec": False})
    cfg.setdefault("faiss", {}).update({"index_mode": "flat_ip", "metric": "cosine"})
    cfg.setdefault("retrieval_cache", {})["enabled"] = False
    return cfg

def configure_ollama_baseline(base_cfg: dict) -> dict:
    cfg = deepcopy(base_cfg)
    cfg.setdefault("runtime", {}).update({
        "embedding_provider": "ollama",
        "faiss_expected_model": "runtime",
        "faiss_model_mismatch": "error",
    })
    cfg.setdefault("embedding_workspace", {}).update({
        "enabled": False,
        "build_turbovec": False,
        "snapshot_mode": "minimal",
    })
    cfg.setdefault("quantum_peft", {}).update({
        "auto_prepare": False,
    })
    cfg.setdefault("retrieval_cache", {}).update({
        "enabled": False,
    })
    cfg.setdefault("faiss", {}).update({
        "index_mode": "flat_ip",
        "metric": "cosine",
    })
    cfg.setdefault("ollama", {}).update({
        "embed_keep_alive": "30m",
    })
    return cfg

def load_chunk_document_mapping(cfg: dict) -> dict:
    db_path = resolve_db_path(cfg)
    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        rows = conn.execute("""
            SELECT c.chunk_id, c.doc_id
            FROM chunks c
            JOIN docs d
                ON c.doc_id = d.doc_id
            WHERE c.is_active = 1
              AND COALESCE(d.status, 1) = 1
        """)
        return {int(chunk_id): int(doc_id) for chunk_id, doc_id in rows}


def validate_benchmark(benchmark: list[dict], chunk_to_doc: dict):
    for row in benchmark:
        actual_doc_id = chunk_to_doc.get(row["positive_chunk_id"])
        if actual_doc_id != row["positive_doc_id"]:
            raise RuntimeError(f"Invalid benchmark relevance label: " f"{row['id']}")


def benchmark_model(base_cfg: dict, model_dir: Path | None, benchmark: list[dict], output_root: Path, top_k: int = 100):
    is_baseline = model_dir is None
    if is_baseline:
        cfg = configure_ollama_baseline(base_cfg)
    else:
        cfg = configure_model(base_cfg, model_dir,)

    corpus_info = validate_test_corpus(benchmark, resolve_db_path(cfg))
    model_id = embedding_model_name(cfg)
    run_name = (f"baseline__ollama__{model_id.replace(':', '_')}" if is_baseline else model_id)
    output_dir = output_root / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 70)
    print("Benchmarking:", model_id)
    print("=" * 70)

    # Build or reuse model-specific embeddings and FAISS.
    prepare_started = time.perf_counter()
    if is_baseline:
        print("[BASELINE] Reusing existing Ollama FAISS index")
    else:
        print("[PEFT] Preparing model-specific workspace")
        cfg = activate_hq_workspace(cfg)
    prepare_seconds = (time.perf_counter() - prepare_started)

    # Load the same FAISS retriever used by production.
    retriever = FaissRetriever(resolve_faiss_dir(cfg), expected_model=model_id, mismatch_policy="error")
    if not isinstance(retriever.index, faiss.IndexFlat):
        raise RuntimeError("Benchmark requires an exact FAISS Flat index")
    if retriever.index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise RuntimeError("Benchmark requires inner-product search")
    if retriever.meta.get("metric") != "cosine":
        raise RuntimeError("FAISS index was not configured for cosine similarity")
    if retriever.meta.get("normalized") is not True:
        raise RuntimeError("FAISS index does not report normalized vectors")
    if retriever.index.ntotal != len(retriever.ids):
        raise RuntimeError("FAISS index and chunk ID count mismatch")
    if len(retriever.ids) != len(set(retriever.ids.tolist())):
        raise RuntimeError("Duplicate FAISS chunk IDs detected")

    print("[FAISS] Model:", retriever.model)
    print("[FAISS] Dimensions:", retriever.dims)
    print("[FAISS] Indexed vectors:", retriever.index.ntotal)
    print("[FAISS] Exact search verification: PASSED")
    chunk_to_doc = load_chunk_document_mapping(cfg)
    validate_benchmark(benchmark, chunk_to_doc)
    indexed_ids = {int(cid) for cid in retriever.ids}
    if indexed_ids != set(chunk_to_doc):
        raise RuntimeError("FAISS index does not match active corpus")
    actual_k = min(top_k, retriever.index.ntotal)
    metrics = DenseRetrievalMetrics(top_k=actual_k)

    # Exclude initial model-loading time from warm latency.
    embed(cfg, "Embedding benchmark warm-up", mode="query")

    for i, row in enumerate(benchmark, 1):
        query_started = time.perf_counter()
        blob, dims = embed(cfg, row["question"], mode="query")
        query_vector = normalize_query_vec(blob, dims)
        if not np.isfinite(query_vector).all():
            raise RuntimeError(f"Nonfinite query embedding: {row['id']}")

        if np.linalg.norm(query_vector) <= 1e-12:
            raise RuntimeError(f"Zero-norm query embedding: {row['id']}")
        
        embedding_ms = (time.perf_counter() - query_started) * 1000
        if dims != retriever.dims:
            raise RuntimeError("Query/index dimension mismatch")

        search_started = time.perf_counter()
        results = retriever.search(query_vector, actual_k)
        search_ms = (time.perf_counter() - search_started) * 1000

        retrieved_chunks = [int(chunk_id) for chunk_id, score in results]
        retrieved_docs = [chunk_to_doc[chunk_id] for chunk_id in retrieved_chunks]

        record = make_dense_metric_record(
            query_id=row["id"],
            question=row["question"],
            positive_chunk_id=(row["positive_chunk_id"]),
            positive_doc_id=(row["positive_doc_id"]),
            retrieved_chunk_ids=retrieved_chunks,
            retrieved_doc_ids=retrieved_docs,
            embedding_latency_ms=embedding_ms,
            search_latency_ms=search_ms,
        )
        metrics.add(record)
        if i % 25 == 0:
            print(f"[{model_id}] " f"{i}/{len(benchmark)} queries")

    assert len(metrics) == len(benchmark)

    metadata = {
        "model": model_id,
        "run_name": run_name,
        "architecture": ("frozen_snowflake" if is_baseline else cfg["quantum_peft"]["model_id"]),
        "embedding_backend": (cfg["runtime"]["embedding_provider"]),
        "model_dir": (str(model_dir) if model_dir is not None else None),
        "is_unadapted_baseline": is_baseline,
        "corpus_chunks": int(retriever.index.ntotal),
        "benchmark_queries": len(benchmark),
        "workspace_prepare_seconds": prepare_seconds,
        "index_type": type(retriever.index).__name__,
        "metric": "cosine",
        "search_k": actual_k,
        "embedding_dimension": retriever.dims,
        "database": str(resolve_db_path(cfg)),
        "benchmark_sha256": hashlib.sha256(json.dumps(benchmark, sort_keys=True, ensure_ascii=False,).encode("utf-8")).hexdigest(),
        "corpus_chunk_ids_sha256": hashlib.sha256(np.asarray(sorted(chunk_to_doc), dtype="<i8",).tobytes()).hexdigest(),
        "corpus_sha256": corpus_info["sha256"],
    }
    metrics.save(output_dir, run_id="embedding_benchmark", metadata=metadata)
    metrics.print()
    result = {**metadata, **metrics.summary(), "status": "completed"}
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

def discover_models(models_root: Path, seed: int = 42) -> list[Path]:
    models = []
    for config_path in sorted(models_root.rglob("quantum_config.json")):
        model_dir = config_path.parent
        meta = json.loads(config_path.read_text(encoding="utf-8"))
        if int(meta["seed"]) != seed:
            continue
        if meta.get("use_ibm_fake_noise", False):
            continue
        if not (model_dir / "adapter.safetensors").is_file():
            print("[SKIP] Missing adapter:", model_dir)
            continue
        if meta.get("reconstructed_frozen_parameters", False):
            print("[SKIP] Reconstructed adapter:", model_dir)
            continue
        models.append(model_dir)
    if not models:
        raise RuntimeError("No eligible exported models found")
    return models

def validate_test_corpus(benchmark: list[dict], db_path: Path) -> dict:
    expected_hashes = {row.get("corpus_sha256") for row in benchmark}
    if len(expected_hashes) != 1 or None in expected_hashes:
        raise RuntimeError("Benchmark has missing or inconsistent corpus fingerprints")

    actual = corpus_fingerprint(db_path)
    expected = next(iter(expected_hashes))
    if actual["sha256"] != expected:
        raise RuntimeError(
            f"Benchmark corpus mismatch: expected={expected}, actual={actual['sha256']}"
        )
    log.info("[BENCHMARK] Corpus verification PASSED: %d chunks", actual["chunks"])
    return actual

def run_fixed_benchmark(cfg: dict, args) -> None:
    if not args.benchmark:
        raise ValueError("--benchmark is required")
    if not args.out:
        raise ValueError("--out is required")
    if args.top_k < 1:
        raise ValueError("--top-k must be positive")

    benchmark_path = resolve_user_path(args.benchmark)
    output_root = resolve_user_path(args.out)
    seed = int(args.seed if args.seed is not None else 42)
    benchmark = load_benchmark(benchmark_path)

    if args.limit_queries > 0:
        benchmark = benchmark[:args.limit_queries]

    validate_test_corpus(benchmark, resolve_db_path(cfg))
    configurations = []

    if args.baseline_only or args.include_baseline:
        configurations.append(None)

    if not args.baseline_only:
        if not args.models:
            raise ValueError("--models is required for PEFT benchmarking")
        models = discover_models(resolve_user_path(args.models), seed=seed)
        for model_dir in models:
            meta = json.loads((model_dir / "quantum_config.json").read_text(encoding="utf-8"))
            if args.select and meta["adapter_mode"] not in args.select:
                continue
            configurations.append(model_dir)

    if not configurations:
        raise RuntimeError("No benchmark configurations selected")

    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "benchmark_summary.csv"
    if summary_path.exists():
        raise FileExistsError(f"Use a new output directory: {summary_path}")

    results = []
    for model_dir in configurations:
        try:
            result = benchmark_model(
                base_cfg=cfg, model_dir=model_dir, benchmark=benchmark,
                output_root=output_root, top_k=args.top_k,
            )
            results.append(result)
        except Exception as exc:
            log.exception("[BENCHMARK_FAILED] model=%s", model_dir)
            results.append({
                "model_dir": str(model_dir) if model_dir else None,
                "status": "failed", "error": repr(exc),
            })
        finally:
            faiss_retriever_cache.clear()
            gc.collect()

        pd.json_normalize(results).to_csv(summary_path, index=False)

    completed = sum(row["status"] == "completed" for row in results)
    log.info("[BENCHMARK_COMPLETE] completed=%d/%d output=%s", completed, len(results), output_root)
    if completed != len(results):
        raise RuntimeError("One or more benchmark configurations failed")

def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--config", default="rag/config.yaml")
    ap.add_argument("--db", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ollama-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--qa-per-chunk", type=int, default=None)
    ap.add_argument("--min-chars", type=int, default=None)
    ap.add_argument("--max-chars", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--sources", default=None)
    ap.add_argument("--sleep", type=float, default=None)
    ap.add_argument("--make-negatives", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--retrieval-pairs-out", default=None)
    ap.add_argument("--double-negative-out", default=None)
    ap.add_argument("--sft-negative-out", default=None)
    ap.add_argument("--hard-negatives", type=int, default=None)
    ap.add_argument("--easy-negatives", type=int, default=None)
    ap.add_argument("--negative-pool-size", type=int, default=None)
    ap.add_argument("--negative-text-chars", type=int, default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--append", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--flush-every", type=int, default=None)
    ap.add_argument("--mode", choices=["sft", "generate-test", "benchmark"], default="sft")
    ap.add_argument("--benchmark", default=None)
    ap.add_argument("--models", default=None)
    ap.add_argument("--exclude-dataset", nargs="+", default=None)
    ap.add_argument("--candidate-limit", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=100)
    ap.add_argument("--limit-queries", type=int, default=0)
    ap.add_argument("--select", nargs="+", default=None)

    baseline_group = ap.add_mutually_exclusive_group()
    baseline_group.add_argument("--baseline-only", action="store_true")
    baseline_group.add_argument("--include-baseline", action="store_true")

    args = ap.parse_args()

    cfg = load_cfg(args.config)
    setup_logging(
        cfg.get("logging", {}).get("file"),
        cfg.get("logging", {}).get("level", "INFO")
    )
    if args.mode in {"generate-test", "benchmark"} and args.db:
        ap.error("For retrieval experiments, configure the database in YAML to keep database and index paths consistent")

    if args.mode == "generate-test":
        if not args.out:
            ap.error("--out must specify the test JSONL file")
        generate_retrieval_test(cfg, args)
        return

    if args.mode == "benchmark":
        run_fixed_benchmark(cfg, args)
        return
    
    ds_cfg = cfg.get("dataset_creation", {}) or {}
    retriever_name = str(ds_cfg.get("retriever", "hybrid")).strip().lower()
    backend = str(args.backend or ds_cfg.get("backend") or cfg.get("runtime", {}).get("embedding_provider", "ollama")).strip().lower()
    append_outputs = cfg_bool(args.append, cfg_bool(ds_cfg.get("append", True)))
    flush_every = cfg_int(args.flush_every, cfg_int(ds_cfg.get("flush_every", 25), 25))
    direct_top_k = cfg_int(ds_cfg.get("direct_top_k"), 10)
    require_positive_document = cfg_bool(ds_cfg.get("require_positive_document"), True)
    ollama_cfg = cfg.get("ollama", {}) or {}

    args.ollama_url = args.ollama_url or ds_cfg.get("ollama_url") or ollama_cfg.get("base_url", "http://localhost:11434")
    default_model = str(args.model or ds_cfg.get("model") or ollama_cfg.get("qa_model") or "llama3.2:3b").strip()
    
    args.limit = cfg_int(args.limit, cfg_int(ds_cfg.get("limit"), 1000))
    args.qa_per_chunk = cfg_int(args.qa_per_chunk, cfg_int(ds_cfg.get("qa_per_chunk"), 2))
    args.min_chars = cfg_int(args.min_chars, cfg_int(ds_cfg.get("min_chars"), 500))
    args.max_chars = cfg_int(args.max_chars, cfg_int(ds_cfg.get("max_chars"), 2500))
    args.seed = cfg_int(args.seed, cfg_int(ds_cfg.get("seed"), 1337))
    args.sleep = cfg_float(args.sleep, cfg_float(ds_cfg.get("sleep"), 0.0))

    make_negatives = cfg_bool(args.make_negatives, cfg_bool(ds_cfg.get("make_negatives"), False))
    hard_negative_count = cfg_int(args.hard_negatives, cfg_int(ds_cfg.get("hard_negatives"), 2))
    easy_negative_count = cfg_int(args.easy_negatives, cfg_int(ds_cfg.get("easy_negatives"), 2))
    negative_pool_size = cfg_int(args.negative_pool_size, cfg_int(ds_cfg.get("negative_pool_size"), 20))
    negative_text_chars = cfg_int(args.negative_text_chars, cfg_int(ds_cfg.get("negative_text_chars"), 1400))
    draft_model = str(ds_cfg.get("draft_model") or default_model).strip()
    answer_model = str(ds_cfg.get("answer_model") or default_model).strip()
    validator_model = str(ds_cfg.get("validator_model") or answer_model).strip()
    negative_min_confidence = cfg_float(ds_cfg.get("negative_validation_confidence"),0.80)
    negative_sft_per_positive = cfg_int(ds_cfg.get("negative_sft_per_positive"),1)
    workers = cfg_int(ds_cfg.get("workers"), 2)
    max_inflight = cfg_int(ds_cfg.get("max_inflight"), workers * 2)
    preserve_output_order = cfg_bool(ds_cfg.get("preserve_output_order"), True)
    request_timeout = cfg_int(ds_cfg.get("request_timeout"), 600)

    draft_think = ds_cfg.get("draft_think", False)
    answer_think = ds_cfg.get("answer_think", False)
    validator_think = ds_cfg.get("validator_think", False)

    draft_options = cfg_options(
        ds_cfg.get("draft_options"),
        {
            "temperature": 0.25,
            "top_p": 0.9,
            "top_k": 50,
            "min_p": 0.05,
            "repeat_penalty": 1.05,
            "num_predict": 1024,
            "num_ctx": (ollama_cfg.get("qa_num_ctx", 16384))
        }
    )

    answer_options = cfg_options(
        ds_cfg.get("answer_options"),
        {
            "temperature": 0.0,
            "top_p": 0.9,
            "top_k": 40,
            "min_p": 0.05,
            "repeat_penalty": 1.08,
            "num_predict": 1024,
            "num_ctx": (ollama_cfg.get("qa_num_ctx", 16384))
        },
    )

    validator_options = cfg_options(
        ds_cfg.get("validator_options"),
        {
            "temperature": 0.0,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.05,
            "repeat_penalty": 1.0,
            "num_predict": 256,
            "num_ctx": (ollama_cfg.get("qa_num_ctx", 16384))
        },
    )

    draft_jitter = dict(ds_cfg.get("draft_jitter") or {})
    answer_jitter = dict(ds_cfg.get("answer_jitter") or {})
    validator_jitter = dict(ds_cfg.get("validator_jitter") or {})

    db_override = (args.db or ds_cfg.get("db_path"))
    if db_override:
        raw_db_path = expand_path(db_override)
        if raw_db_path.is_absolute():
            db_path = raw_db_path.resolve()
        else:
            db_path = resolve_output_path(str(raw_db_path), cfg,)
    else:
        db_path = resolve_db_path_from_cfg(cfg).resolve()
    default_filename = str(ds_cfg.get("sft_out", ds_cfg.get("lora_out", "genshin_rag_sft_candidates.jsonl")))

    if args.out:
        out_arg = resolve_user_path(args.out)
        if out_arg.suffix:
            out_path = out_arg
            out_dir = out_path.parent
        else:
            out_dir = out_arg
            out_path = out_dir / default_filename
    else:
        configured_out_dir = ds_cfg.get("out_dir")
        if configured_out_dir:
            out_dir = resolve_user_path(configured_out_dir)
        else:
            out_dir = db_path.parent / "training"
        out_path = out_dir / default_filename

    rejected_path = out_dir / str(ds_cfg.get("rejected_out", "genshin_rejected.jsonl"))
    retrieval_pairs_path = out_dir / str(ds_cfg.get("retrieval_pairs_out", "genshin_retrieval_pairs.jsonl"))
    double_negative_path = out_dir / str(ds_cfg.get("double_negative_out", "genshin_double_negative.jsonl"))
    sft_negative_path = out_dir / str(ds_cfg.get("sft_negative_out", "genshin_sft_negative_answerability.jsonl"))

    retrieval_pairs_arg = getattr(args, "retrieval_pairs_out", None)
    double_negative_arg = getattr(args, "double_negative_out", None)
    sft_negative_arg = getattr(args, "sft_negative_out", None)

    if retrieval_pairs_arg:
        retrieval_pairs_path = resolve_user_path(retrieval_pairs_arg)

    if double_negative_arg:
        double_negative_path = resolve_user_path(double_negative_arg)

    if sft_negative_arg:
        sft_negative_path = resolve_user_path(sft_negative_arg)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_path.parent.mkdir(parents=True, exist_ok=True)
    retrieval_pairs_path.parent.mkdir(parents=True, exist_ok=True)
    double_negative_path.parent.mkdir(parents=True, exist_ok=True)
    sft_negative_path.parent.mkdir(parents=True, exist_ok=True)

    sources = cfg_sources(args.sources, ds_cfg.get("sources", "genshin_wiki, kqm_tcl, kqm_news, honey, genshin_gg, game8"))

    worker_settings = {
        "db_path": str(db_path),
        "ollama_url": args.ollama_url,
        "draft_model": draft_model,
        "answer_model": answer_model,
        "request_timeout": request_timeout,
        "qa_per_chunk": args.qa_per_chunk,
        "max_chars": args.max_chars,
        "sleep": args.sleep,
        "retriever_name": retriever_name,
        "direct_top_k": direct_top_k,
        "backend": backend,
        "require_positive_document": require_positive_document,

        "draft_think": draft_think,
        "answer_think": answer_think,
        "validator_think": validator_think,

        "draft_options": draft_options,
        "answer_options": answer_options,
        "validator_options": validator_options,

        "draft_jitter": draft_jitter,
        "answer_jitter": answer_jitter,
        "validator_jitter": validator_jitter,

        "make_negatives": make_negatives,
        "hard_negative_count": hard_negative_count,
        "easy_negative_count": easy_negative_count,
        "negative_pool_size": negative_pool_size,
        "negative_text_chars": negative_text_chars,
        "validator_model": validator_model,
        "negative_min_confidence": negative_min_confidence,
        "negative_sft_per_positive": negative_sft_per_positive,
        "seed": args.seed,
    }

    retrieval_metadata={
        "experiment":"baseline",
        "dataset":{
            "seed":worker_settings["seed"],
            "retriever":worker_settings["retriever_name"],
            "direct_top_k":worker_settings["direct_top_k"],
        },
        "retrieval":{
            "candidate_k":int((cfg.get("retrieval",{}) or {}).get("candidate_k",0)),
            "rrf_k":int((cfg.get("retrieval",{}) or {}).get("rrf_k",60)),
            "deep_candidate_multiplier":int((cfg.get("retrieval",{}) or {}).get("deep_candidate_multiplier",0)),
        },
        "reranker":{
            "mode":str((cfg.get("reranker",{}) or {}).get("mode","")),
            "top_n":int((cfg.get("reranker",{}) or {}).get("top_n",0)),
        },
        "lambdamart":{
            "enabled":bool((cfg.get("lambdamart",{}) or {}).get("enabled",False)),
            "model_path":str((cfg.get("lambdamart",{}) or {}).get("model_path","")),
            "top_n":int((cfg.get("lambdamart",{}) or {}).get("top_n",0)),
        },
        "query_expansion":{
            "enabled":bool((cfg.get("query_expansion",{}) or {}).get("enabled",False)),
            "model":str((cfg.get("query_expansion",{}) or {}).get("model","")),
        },
        "query_decomposition":{
            "enabled":bool((cfg.get("query_decomposition",{}) or {}).get("enabled",False)),
            "model":str((cfg.get("query_decomposition",{}) or {}).get("model","")),
        },
        "multi_hop":{
            "enabled":bool((cfg.get("multi_hop",{}) or {}).get("enabled",False)),
            "model":str((cfg.get("multi_hop",{}) or {}).get("model","")),
        },
        "hyde":{
            "enabled":bool((cfg.get("hyde",{}) or {}).get("enabled",False)),
            "model":str((cfg.get("hyde",{}) or {}).get("model","")),
        },
        "cross_encoder":{
            "model":str((cfg.get("cross_encoder",{}) or {}).get("model","")),
            "top_n":int((cfg.get("cross_encoder",{}) or {}).get("top_n",0)),
        },
        "models":{
            "qa_model":str((cfg.get("ollama",{}) or {}).get("qa_model","")),
            "embedding_model":str((cfg.get("ollama",{}) or {}).get("embedding_model","")),
        },
        "cache":{
            "retrieval_cache_enabled":bool((cfg.get("retrieval_cache",{}) or {}).get("enabled",False)),
        },
    }

    if not sources:
        raise RuntimeError("[LORA_DATASET] No dataset sources configured.")

    log.info(f"[LORA_CONFIG] db={db_path}")
    log.info(f"[LORA_CONFIG] out={out_path}")
    log.info("[LORA_CONFIG] draft_model=%s answer_model=%s validator_model=%s", draft_model, answer_model, validator_model)
    log.info(f"[LORA_CONFIG] sources={sources}")
    log.info("[LORA_CONFIG] append=%s flush_every=%d out=%s", append_outputs, flush_every, out_path)

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    try:
        source_rows = fetch_chunks(
            conn,
            sources=sources,
            limit=args.limit,
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            seed=args.seed,
        )
    finally:
        conn.close()

    rows = [dict(row)for row in source_rows]
    log.info(f"[LORA_DATASET] Loaded candidate chunks: {len(rows)}")

    with ExitStack() as stack:
        file_mode = "a" if append_outputs else "w"
        buffer_size = int(ds_cfg.get("file_buffer_size", 1024 * 1024))

        output_f = stack.enter_context(out_path.open(file_mode, encoding="utf-8", buffering=buffer_size))
        rejected_f = stack.enter_context(rejected_path.open(file_mode, encoding="utf-8", buffering=buffer_size))

        pair_f = None
        double_negative_f = None
        negative_sft_f = None

        if make_negatives:
            pair_f = stack.enter_context(retrieval_pairs_path.open(file_mode, encoding="utf-8", buffering=buffer_size))
            double_negative_f = stack.enter_context(double_negative_path.open(file_mode, encoding="utf-8", buffering=buffer_size))
            negative_sft_f = stack.enter_context(sft_negative_path.open(file_mode, encoding="utf-8", buffering=buffer_size))
        
        completed_tasks = 0
        written = 0
        skipped = 0

        written_pairs = 0
        written_double_negatives = 0
        written_negative_sft = 0

        retrieval_metrics = RetrievalMetrics()
        metrics_print_every = int((cfg.get("retrieval_metrics", {}) or {}).get("print_every", 250))
        last_metrics_print = 0

        seen_record_ids, seen_questions = load_existing_sft_keys(out_path) if append_outputs else (set(), set())

        result_buffer: dict[int, ChunkTaskResult] = {}
        next_write_index = 0

        if retriever_name in {
            "faiss",
            "splade",
            "hybrid",
            "turbovec",
            "hybrid_hyde",
            "hybrid_splade",
            "hybrid_turbovec",
            "hybrid_faiss_turbovec",
            "hybrid_hyde_turbovec",
            "hybrid_splade_turbovec",
            "hybrid_hyde_splade_turbovec",
            "hybrid_all",
        }:
            log.info("[DATASET] Warming retrieval index")

            try:
                retrieve_question_context(
                    cfg,
                    "Who is Venti?",
                    retriever_name=retriever_name,
                    direct_top_k=50,
                    backend=backend,
                )
            except Exception as exc:
                log.warning("[DATASET] Retrieval warm-up failed: %s", exc)

        for result in run_bounded_workers(rows, workers=workers, max_inflight=max_inflight, cfg=cfg, settings=worker_settings):
            if preserve_output_order:
                result_buffer[result.task_index] = result
                ready_results: list[ChunkTaskResult] = []

                while next_write_index in result_buffer:
                    ready_results.append(result_buffer.pop(next_write_index))
                    next_write_index += 1
            else:
                ready_results = [result]

            for ready in ready_results:
                accepted_record_ids: set[str] = set()
                completed_tasks += 1
                skipped += ready.skipped

                retrieval_metrics.extend(ready.retrieval_metric_records)
                retrieval_metrics.add_error(ready.retrieval_metric_error)

                if metrics_print_every > 0 and len(retrieval_metrics) >= last_metrics_print + metrics_print_every:
                    retrieval_metrics.print()
                    last_metrics_print=len(retrieval_metrics)

                for rejection in ready.rejected:
                    rejected_f.write(
                        json.dumps(
                            rejection,
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                for record in ready.records:
                    record_id = str(
                        record.get("id") or ""
                    ).strip()

                    metadata = record.get("metadata") or {}
                    question = str(
                        metadata.get("question") or ""
                    ).strip()

                    question_key = re.sub(
                        r"\s+",
                        " ",
                        question.lower(),
                    ).strip()

                    if not record_id:
                        skipped += 1
                        rejected_f.write(
                            json.dumps(
                                {
                                    "reason": "record_missing_id",
                                    "task_index": ready.task_index,
                                    "positive_chunk_id": ready.chunk_id,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        continue

                    if record_id in seen_record_ids:
                        skipped += 1
                        continue

                    if (question_key and question_key in seen_questions):
                        skipped += 1
                        continue

                    output_f.write(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    accepted_record_ids.add(record_id)
                    seen_record_ids.add(record_id)

                    if question_key:
                        seen_questions.add(question_key)

                    written += 1

                if pair_f is not None:
                    for pair_record in ready.retrieval_pairs:
                        origin_id = pair_record.get(
                            "origin_record_id"
                        )

                        if origin_id not in accepted_record_ids:
                            continue

                        pair_f.write(
                            json.dumps(
                                pair_record,
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        written_pairs += 1

                if double_negative_f is not None:
                    for double_record in ready.double_negative_records:
                        origin_id = double_record.get(
                            "origin_record_id"
                        )

                        if origin_id not in accepted_record_ids:
                            continue

                        double_negative_f.write(
                            json.dumps(
                                double_record,
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        written_double_negatives += 1

                if negative_sft_f is not None:
                    for negative_record in ready.negative_sft_records:
                        origin_id = (
                            negative_record
                            .get("metadata", {})
                            .get("origin_record_id")
                        )

                        if origin_id not in accepted_record_ids:
                            continue

                        negative_sft_f.write(
                            json.dumps(
                                negative_record,
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        written_negative_sft += 1

                if completed_tasks % flush_every == 0 or completed_tasks == len(rows):
                    log.info(
                        "[DATASET] tasks=%d/%d written=%d "
                        "skipped=%d retrieval_pairs=%d "
                        "double_negatives=%d negative_sft=%d",
                        completed_tasks,
                        len(rows),
                        written,
                        skipped,
                        written_pairs,
                        written_double_negatives,
                        written_negative_sft,
                    )

                    output_f.flush()
                    rejected_f.flush()

                    if pair_f is not None:
                        pair_f.flush()

                    if double_negative_f is not None:
                        double_negative_f.flush()

                    if negative_sft_f is not None:
                        negative_sft_f.flush()

    log.info(f"[LORA_DATASET] Done. written={written} skipped={skipped} out={out_path}")
    retrieval_metrics.print()
    retrieval_metrics.save("rag/retrieval_metrics", metadata = retrieval_metadata)

if __name__ == "__main__":
    main()