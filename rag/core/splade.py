from __future__ import annotations

from functools import lru_cache
from sentence_transformers import SparseEncoder
from pathlib import Path
from scipy import sparse
from contextlib import closing
from tempfile import TemporaryDirectory
from filelock import FileLock

import numpy as np
import logging
import torch
import json
import shutil
import os
import sqlite3
import hashlib

from utils.io import write_json_atomic
from utils.hashing import sha256_text
from .db import connect, connect_splade_cache
from .paths import resolve_db_path, resolve_splade_dir, resolve_cache_folder

log = logging.getLogger(__name__)

@lru_cache(maxsize=2)
def load_splade_model(model_name: str, *, device: str, max_length: int, max_active_dims: int | None, cache_folder: str | None = None, precision: str = "fp32") -> SparseEncoder:
    try:
        model = SparseEncoder(model_name, device=device, cache_folder=cache_folder, max_active_dims=max_active_dims, local_files_only=True,)
        log.info("[SPLADE] Loaded model from local cache: %s", model_name)
    except OSError:
        log.warning("[SPLADE] Model not cached; downloading once: %s", model_name)
        model = SparseEncoder(model_name, device=device, cache_folder=cache_folder, max_active_dims=max_active_dims, local_files_only=False,)

    model.max_seq_length = max_length

    if device.startswith("cuda"):
        if precision == "fp16":
            model.half()
        elif precision == "bf16":
            model.bfloat16()

    model.eval()
    return model

def resolve_splade_device(requested_device: str | None) -> str:
    device = str(requested_device or "auto").strip().lower()
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        device = "cuda:0"

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"SPLADE requested device={device!r}, but CUDA is unavailable in the current PyTorch environment. torch={torch.__version__} cuda_build={torch.version.cuda!r}")
    try:
        torch.device(device)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid SPLADE device: {requested_device!r}") from exc

    return device

def mark_splade_dirty_doc(conn, doc_id: int, reason: str = "chunks_changed") -> None:
    conn.execute(
        """
        INSERT INTO splade_dirty_docs(doc_id, reason, marked_at)
        VALUES (?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(doc_id) DO UPDATE SET
            reason=excluded.reason,
            marked_at=CURRENT_TIMESTAMP
        """,
        (int(doc_id), reason),
    )

def get_splade_output_dimension(model: SparseEncoder) -> int:
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is not None:
        return int(len(tokenizer))

    transformer = getattr(model, "transformers_model", None)
    config = getattr(transformer, "config", None)
    vocab_size = getattr(config, "vocab_size", None)
    if vocab_size is not None:
        return int(vocab_size)

    probe = model.encode_document(["dimension probe"], batch_size=1, show_progress_bar=False, convert_to_tensor=True, convert_to_sparse_tensor=True, save_to_cpu=True)
    return int(probe.shape[-1])

def encode_documents_to_csc(model: SparseEncoder, texts: list[str], *, batch_size: int, max_active_dims: int | None) -> sparse.csc_matrix:
    embeddings = model.encode_document(texts, batch_size=batch_size, show_progress_bar=False, convert_to_tensor=True, convert_to_sparse_tensor=True, save_to_cpu=True, max_active_dims=max_active_dims)
    if embeddings.layout != torch.sparse_coo:
        raise RuntimeError(f"Expected sparse COO embeddings, got layout={embeddings.layout}")

    coordinates = embeddings._indices().cpu().numpy()
    values = embeddings._values().float().cpu().numpy().astype(np.float32, copy=False)
    matrix = sparse.coo_matrix((values, (coordinates[0], coordinates[1])), shape=tuple(embeddings.shape), dtype=np.float32).tocsc()
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix

def encode_documents_to_csr(model: SparseEncoder, texts: list[str], *, batch_size: int, max_active_dims: int | None) -> sparse.csr_matrix:
    embeddings = model.encode_document(texts, batch_size=batch_size, show_progress_bar=False, convert_to_tensor=True, convert_to_sparse_tensor=True, save_to_cpu=True, max_active_dims=max_active_dims)

    if embeddings.layout != torch.sparse_coo:
        raise RuntimeError(f"Expected sparse COO embeddings, got layout={embeddings.layout}")

    coordinates = embeddings._indices().cpu().numpy()
    values = embeddings._values().float().cpu().numpy().astype(np.float32, copy=False)

    matrix = sparse.coo_matrix((values, (coordinates[0], coordinates[1])), shape=tuple(embeddings.shape), dtype=np.float32).tocsr()
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix

def encode_query_sparse(model: SparseEncoder, query: str, *, max_active_dims: int | None) -> tuple[np.ndarray, np.ndarray, int]:
    embedding = model.encode_query(query, show_progress_bar=False, convert_to_tensor=True, convert_to_sparse_tensor=True, save_to_cpu=True, max_active_dims=max_active_dims)

    if embedding.layout != torch.sparse_coo:
        raise RuntimeError(f"Expected sparse COO query, got layout={embedding.layout}")

    if embedding.ndim != 1:
        raise ValueError(f"Expected one-dimensional SPLADE query vector, got shape={tuple(embedding.shape)}")

    raw_indices = embedding._indices()[0].cpu().numpy().astype(np.int32, copy=False)
    raw_values = embedding._values().float().cpu().numpy().astype(np.float32, copy=False)
    dimension = int(embedding.shape[0])
    query_matrix = sparse.coo_matrix((raw_values, (np.zeros(raw_indices.size, dtype=np.int32), raw_indices)), shape=(1, dimension), dtype=np.float32).tocsr()
    query_matrix.sum_duplicates()
    return query_matrix.indices.astype(np.int32, copy=False), query_matrix.data.astype(np.float32, copy=False), dimension

def save_csc_shard(shard_dir: Path, matrix: sparse.spmatrix, chunk_ids: np.ndarray) -> None:
    shard_dir.mkdir(parents=True, exist_ok=True)

    if not sparse.isspmatrix_csc(matrix):
        matrix = matrix.tocsc()

    matrix = matrix.astype(np.float32, copy=False)
    matrix.sum_duplicates()
    matrix.sort_indices()

    chunk_ids = np.asarray(chunk_ids, dtype=np.int64)

    if matrix.shape[0] != chunk_ids.size:
        raise ValueError(f"SPLADE shard row count does not match chunk ID count: rows={matrix.shape[0]} ids={chunk_ids.size}")

    if matrix.indptr.size != matrix.shape[1] + 1:
        raise RuntimeError(f"Invalid CSC indptr length: got={matrix.indptr.size} expected={matrix.shape[1] + 1}")

    np.save(shard_dir / "data.npy", matrix.data.astype(np.float32, copy=False), allow_pickle=False,)
    np.save(shard_dir / "indices.npy", matrix.indices, allow_pickle=False,)
    np.save(shard_dir / "indptr.npy", matrix.indptr, allow_pickle=False,)
    np.save(shard_dir / "chunk_ids.npy", chunk_ids, allow_pickle=False,)

    metadata = {
        "format": "csc",
        "rows": int(matrix.shape[0]),
        "columns": int(matrix.shape[1]),
        "nnz": int(matrix.nnz),
    }

    (shard_dir / "meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8",)

    log.info("[SPLADE] saved CSC files path=%s rows=%d columns=%d nnz=%d",shard_dir, matrix.shape[0], matrix.shape[1], matrix.nnz,)

def load_csc_shard(shard_dir: Path) -> tuple[sparse.csc_matrix, np.ndarray, dict]:
    metadata = json.loads((shard_dir / "meta.json").read_text(encoding="utf-8"))
    if metadata.get("format", "csc") != "csc":
        raise RuntimeError(f"Unsupported SPLADE shard format: {metadata.get('format')!r}")

    data = np.load(shard_dir / "data.npy", mmap_mode="r", allow_pickle=False)
    indices = np.load(shard_dir / "indices.npy", mmap_mode="r", allow_pickle=False)
    indptr = np.load(shard_dir / "indptr.npy", mmap_mode="r", allow_pickle=False)
    chunk_ids = np.load(shard_dir / "chunk_ids.npy", mmap_mode="r", allow_pickle=False)
    matrix = sparse.csc_matrix((data, indices, indptr), shape=(int(metadata["rows"]), int(metadata["columns"])), copy=False)

    return matrix, chunk_ids, metadata

def search_csc_shard(matrix: sparse.csc_matrix, chunk_ids: np.ndarray, query_indices: np.ndarray, query_values: np.ndarray, *, k: int) -> list[tuple[int, float]]:
    if k <= 0 or query_indices.size == 0:
        return []
    valid = ((query_indices >= 0) & (query_indices < matrix.shape[1]))

    query_indices = query_indices[valid]
    query_values = query_values[valid]

    if query_indices.size == 0:
        return []
    
    selected_columns = matrix[:, query_indices]
    scores = np.asarray(selected_columns @ query_values, dtype=np.float32).reshape(-1)
    positive_rows = np.flatnonzero(scores > 0.0)
    if positive_rows.size == 0:
        return []

    effective_k = min(k, positive_rows.size)

    if positive_rows.size > effective_k:
        selected = positive_rows[np.argpartition(scores[positive_rows], -effective_k)[-effective_k:]]
    else:
        selected = positive_rows

    selected = selected[np.argsort(scores[selected])[::-1]]

    return [(int(chunk_ids[row_index]), float(scores[row_index])) for row_index in selected]

def build_splade_from_sqlite(cfg: dict, *, overwrite: bool = False, limit: int | None = None) -> dict:
    splade_cfg = cfg.get("splade", {}) or {}

    if not splade_cfg.get("enabled", False):
        raise RuntimeError("SPLADE is disabled in config")

    db_path = resolve_db_path(cfg)
    splade_dir = resolve_splade_dir(cfg)
    current_dir = splade_dir / "current"
    manifest_path = current_dir / "manifest.json"
    model_name = str(splade_cfg["model"])
    device = resolve_splade_device(splade_cfg.get("device", "auto"))
    batch_size = int(splade_cfg.get("batch_size", 4))
    shard_size = int(splade_cfg.get("shard_size", 50_000))
    max_length = int(splade_cfg.get("max_length", 256))
    raw_active_dims = splade_cfg.get("max_active_dims", 128)
    matrix_method = str(splade_cfg.get("matrix_method", "csr")).strip().lower()

    if matrix_method not in {"csr", "csc"}:
        raise ValueError(f"Unsupported SPLADE matrix_method: {matrix_method!r}. Expected 'csr' or 'csc'.")
    
    precision = str(splade_cfg.get("precision", "fp32")).strip().lower()
    max_active_dims = (int(raw_active_dims) if raw_active_dims is not None else None)
    encode_block_size = max(batch_size, int(splade_cfg.get("encode_block_size", 512)))

    model = load_splade_model(model_name, device=device, max_length=max_length, max_active_dims=max_active_dims, cache_folder=resolve_cache_folder(cfg), precision=precision)
    vocabulary_size = get_splade_output_dimension(model)
    parameter = next(model.parameters())
    log.info("[SPLADE] vocabulary=%d hidden=%s device=%s dtype=%s batch=%d block=%d", vocabulary_size, getattr(model.transformers_model.config, "hidden_size", None), parameter.device, parameter.dtype, batch_size, encode_block_size)
    
    if min(batch_size, shard_size, vocabulary_size) < 1:
        raise ValueError("SPLADE sizes must be positive")

    if limit is not None and limit < 1:
        raise ValueError("SPLADE limit must be positive")

    spec = {
        "model": model_name,
        "vocabulary_size": vocabulary_size,
        "max_length": max_length,
        "max_active_dims": max_active_dims,
        "precision": str(parameter.dtype),
        "matrix_method": matrix_method,
        "shard_size": shard_size,
        "revision": splade_cfg.get("index_revision", 1),
    }

    encode = (encode_documents_to_csr if matrix_method == "csr" else encode_documents_to_csc)
    with (FileLock(str(splade_dir / "build.lock"), timeout=0), closing(connect(str(db_path))) as conn, closing(connect_splade_cache(splade_dir / "vectors.sqlite3")) as cache):
        previous = splade_dir / "current.old"
        if previous.exists() and not current_dir.exists():
            log.warning("[SPLADE] Recovering previous index")
            previous.rename(current_dir)

        cache.execute("""
            CREATE TABLE IF NOT EXISTS vectors (
                id INTEGER PRIMARY KEY,
                sig TEXT,
                cols BLOB,
                vals BLOB
            )""")

        cache.execute("""
            CREATE TEMP TABLE active (
                id INTEGER PRIMARY KEY
            )""")

        generation = cache.execute("PRAGMA user_version").fetchone()[0]
        if overwrite:
            generation += 1
            with cache:
                cache.execute("DELETE FROM vectors")
                cache.execute(f"PRAGMA user_version = {generation}")

        prefix = json.dumps([spec, generation], sort_keys=True,)
        version = conn.execute("PRAGMA data_version").fetchone()[0]
        hashes = {}
        last = 0
        total = 0
        built = 0
        while rows := _fetch_active_chunks(conn, after_chunk_id=last, limit=encode_block_size,):
            last = rows[-1]["chunk_id"]
            known = dict(
                cache.execute(
                    """
                    SELECT id, sig
                    FROM vectors
                    WHERE id BETWEEN ? AND ?
                    """, (rows[0]["chunk_id"], last)))

            todo = []
            for row in rows:
                cid = row["chunk_id"]
                text = (
                    f"{row['title'] or ''}\n"
                    f"{row['text'] or ''}"
                ).strip() or "[empty chunk]"

                sig = sha256_text(f"{prefix}\n{cid}\n{text}")
                name = f"shard_{(cid - 1) // shard_size:05d}"
                if name not in hashes:
                    hashes[name] = hashlib.sha256()

                hashes[name].update(sig.encode())
                if known.get(cid) != sig:
                    todo.append((cid, sig, text))

            batch = (todo if limit is None else todo[:limit - built])
            with cache:
                cache.executemany(
                    "INSERT INTO active VALUES (?)",
                    ((r["chunk_id"],) for r in rows))

                if batch:
                    m = encode(model, [r[2] for r in batch], batch_size=batch_size, max_active_dims=max_active_dims,).tocsr()
                    if (m.shape != (len(batch), vocabulary_size) or not np.isfinite(m.data).all()):
                        raise RuntimeError("[SPLADE] Invalid encoder output")

                    for i, (cid, sig, _) in enumerate(batch):
                        a, b = m.indptr[i:i + 2]
                        cache.execute(
                            """
                            INSERT OR REPLACE INTO vectors
                            VALUES (?, ?, ?, ?)
                            """,
                            (cid, sig, m.indices[a:b].astype("<i4").tobytes(), m.data[a:b].astype("<f4").tobytes()))

            built += len(batch)
            total += len(rows)
            if batch:
                log.info("[SPLADE] checkpoint scanned=%d encoded=%d", total, built,)

            if len(batch) < len(todo):
                log.info("[SPLADE] Limit reached, current index unchanged")
                return {
                    "chunk_count": built,
                    "shard_count": 0,
                    "completed": False,
                }

        if not total:
            raise RuntimeError("[SPLADE] Empty corpus, current index unchanged")

        with cache:
            cache.execute("""
                DELETE FROM vectors
                WHERE id NOT IN (SELECT id FROM active)
            """)

        manifest = {
            **spec,
            "format": "scipy_csc_memmap_v1",
            "last_chunk_id": last,
            "chunk_count": total,
            "shard_count": len(hashes),
            "completed": True,
            "fingerprints": {k: v.hexdigest() for k, v in hashes.items()},
        }

        old = {}
        if manifest_path.exists() and not overwrite:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))

        with TemporaryDirectory(dir=splade_dir, prefix="build_",) as tmp:
            stage = Path(tmp)
            changed = (old != manifest or {p.name for p in current_dir.glob("shard_*")} != set(hashes))
            required_files = (
                "meta.json",
                "data.npy",
                "indices.npy",
                "indptr.npy",
                "chunk_ids.npy",
            )
            for name, digest in manifest["fingerprints"].items():
                src = current_dir / name
                if (old.get("fingerprints", {}).get(name) == digest and all((src / f).is_file() for f in required_files)):
                    continue

                changed = True
                start = int(name.split("_")[1]) * shard_size
                log.info("[SPLADE] Rebuilding %s", name)
                _write_range(cache, stage / name, start, shard_size, vocabulary_size,)

            if changed:
                for name in hashes:
                    if not (stage / name).exists():
                        shutil.copytree(current_dir / name, stage / name, copy_function=_link_or_copy,)

                write_json_atomic(stage / "manifest.json", manifest,)
                if previous.exists():
                    shutil.rmtree(previous)

            with conn:
                conn.execute("BEGIN IMMEDIATE")
                if conn.execute("PRAGMA data_version").fetchone()[0] != version:
                    raise RuntimeError("[SPLADE] SQLite changed during build. Retry without overwrite.")

                if changed:
                    if current_dir.exists():
                        current_dir.rename(previous)

                    try:
                        stage.rename(current_dir)
                    except OSError:
                        if (previous.exists() and not current_dir.exists()):
                            previous.rename(current_dir)
                        raise
                conn.execute("DELETE FROM splade_dirty_docs")

        log.info("[SPLADE] active=%d encoded=%d published=%s", total, built, changed,)
        return manifest

def _link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)

def _write_range(cache, path, start, size, dims):
    ids = []
    ptr = [0]

    cols = bytearray()
    vals = bytearray()

    rows = cache.execute(
        """
        SELECT id, cols, vals
        FROM vectors
        WHERE id > ?
          AND id <= ?
        ORDER BY id
        """,
        (start, start + size))

    for cid, c, v in rows:
        if len(c) != len(v) or len(c) % 4:
            raise RuntimeError(f"[SPLADE] Invalid SPLADE cache row {cid}")

        ids.append(cid)
        cols.extend(c)
        vals.extend(v)
        ptr.append(len(cols) // 4)

    matrix = sparse.csr_matrix((np.frombuffer(vals, "<f4"), np.frombuffer(cols, "<i4"), ptr), shape=(len(ids), dims))
    matrix.check_format(full_check=True)
    if not ids or not np.isfinite(matrix.data).all():
        raise RuntimeError("[SPLADE] Invalid shard")

    save_csc_shard(path, matrix, np.asarray(ids, dtype=np.int64),)
    check, saved, _ = load_csc_shard(path)
    if (not np.array_equal(saved, ids) or check.shape != matrix.shape or check.nnz != matrix.nnz):
        raise RuntimeError(f"[SPLADE] Invalid saved shard {path}")

def _fetch_active_chunks(conn, *, after_chunk_id: int, limit: int):
    return conn.execute(
        """
        SELECT
            c.chunk_id,
            d.title,
            c.text
        FROM chunks c
        JOIN docs d ON d.doc_id = c.doc_id
        WHERE c.is_active = 1
          AND COALESCE(d.status, 1) = 1
          AND c.chunk_id > ?
        ORDER BY c.chunk_id
        LIMIT ?
        """,
        (int(after_chunk_id), int(limit))).fetchall()