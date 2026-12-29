from __future__ import annotations

from pathlib import Path
import json
import logging
import shutil
import time

import numpy as np

from turbovec import IdMapIndex
from tempfile import TemporaryDirectory
from core.db import read_only_connect

from core.paths import resolve_db_path, resolve_turbovec_dir

log = logging.getLogger(__name__)

def normalize_model_name(x) -> str:
    if x is None:
        return ""
    
    if isinstance(x, (list, tuple, set)):
        x = next(iter(x), "")
    elif isinstance(x, dict):
        x = x.get("name") or x.get("model") or x.get("embedding_model") or ""

    s = str(x).strip().lower().replace("\\", "/")

    if s.endswith(":latest"):
        s = s[:-7]

    if s.startswith("/") or s.count("/") > 1:
        s = s.split("/")[-1]

    return s

def normalize_vector_batch(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)

    if vectors.ndim != 2:
        raise ValueError(f"Expected a 2D vector batch, got shape={vectors.shape}")

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 1.0e-12).any():
        raise RuntimeError("[TURBOVEC] Invalid or zero vector in batch")

    return np.ascontiguousarray(vectors / norms, dtype=np.float32)

def embedding_model_from_cfg(cfg: dict, *, backend: str | None = None, source: str = "runtime") -> str:
    source = str(source or "runtime").strip().lower()
    runtime = cfg.get("runtime", {}) or {}
    provider = (backend or runtime.get("embedding_provider", "ollama")).strip().lower()
    if provider == "llama.cpp":
        provider = "llamacpp"

    if source == "kaggle":
        return str(cfg.get("kaggle", {}).get("embedding_model", ""))

    if source == "ollama":
        return str(cfg.get("ollama", {}).get("embedding_model", ""))

    if source in ("llamacpp", "llama.cpp"):
        return str(cfg.get("llamacpp", {}).get("embedding_model", ""))

    if provider == "llamacpp":
        return str(cfg.get("llamacpp", {}).get("embedding_model", ""))

    if source == "runtime" and provider == "quantum_peft":
        qcfg = cfg.get("quantum_peft", {})
        return str(qcfg.get("model_id") or qcfg.get("model_dir", ""))

    return str(cfg.get("ollama", {}).get("embedding_model", ""))

def build_turbovec_from_sqlite(cfg: dict, *, overwrite: bool = False, backend: str | None = None) -> dict:
    db_path = resolve_db_path(cfg)
    tv_cfg = cfg.get("turbovec", {}) or {}
    
    out_dir = resolve_turbovec_dir(cfg)
    current = out_dir / "current"
    previous = out_dir / "current.old"

    if previous.exists() and not current.exists():
        log.warning("[TURBOVEC] Recovering previous index")
        previous.rename(current)

    index_path = current / "index.tvim"
    ids_path = current / "ids.npy"

    if index_path.exists() and not overwrite:
        raise FileExistsError(f"TurboVec index already exists: {index_path}")
    
    bit_width = int(tv_cfg.get("bit_width", 4))
    batch_size = int(tv_cfg.get("batch_size", 4096))
    calibration_size = max(batch_size, int(tv_cfg.get("calibration_size", 50000)))

    if batch_size <= 0:
        raise ValueError("TurboVec batch_size must be positive")

    conn = read_only_connect(str(db_path))
    try:
        conn.execute("BEGIN")
        cur = conn.cursor()
        cur.execute("""
            SELECT
                COUNT(*) AS total,
                COUNT(e.chunk_id) AS embedded,
                MIN(e.dims) AS dims,
                MAX(e.dims) AS max_dims,
                SUM(
                    CASE WHEN
                        typeof(e.dims) != 'integer'
                        OR e.dims <= 0
                        OR typeof(e.vector) != 'blob'
                        OR length(e.vector) != 4 * e.dims
                    THEN 1 ELSE 0 END
                ) AS invalid
            FROM chunks c
            JOIN docs d ON d.doc_id = c.doc_id
            LEFT JOIN embeddings e ON e.chunk_id = c.chunk_id
            WHERE c.is_active = 1
            AND COALESCE(d.status, 1) = 1
        """)

        row = cur.fetchone()
        total = row["total"]

        if (not total or total != row["embedded"] or row["invalid"] or row["dims"] != row["max_dims"]):
            raise RuntimeError(f"[TURBOVEC] Invalid corpus: {dict(row)}")

        dims = row["dims"]
        log.info("[TURBOVEC] Build starting total=%d, dims=%d, bit_width=%d, batch_size=%d", total, dims, bit_width, batch_size)
        index = IdMapIndex(dim=dims, bit_width=bit_width)
        cur.execute("""
            SELECT e.chunk_id, e.dims, e.vector
            FROM embeddings e
            JOIN chunks c ON c.chunk_id = e.chunk_id
            JOIN docs d ON d.doc_id = c.doc_id
            WHERE c.is_active = 1
            AND COALESCE(d.status, 1) = 1
            ORDER BY ((e.chunk_id * 1103515245 + 12345) & 2147483647)
        """)

        ids_batch: list[int] = []
        vecs_batch: list[np.ndarray] = []

        added = 0
        added_id_batches: list[np.ndarray] = []

        def flush_batch() -> None:
            nonlocal added, ids_batch, vecs_batch
            if not ids_batch:
                return

            vectors = normalize_vector_batch(np.stack(vecs_batch, axis=0))
            ids = np.ascontiguousarray(ids_batch, dtype=np.uint64)

            index.add_with_ids(vectors, ids)
            added_id_batches.append(ids.copy())
            added += int(ids.size)

            if added % (batch_size * 10) == 0 or added == total:
                log.info("[TURBOVEC] added=%d/%d", added, total)

            ids_batch = []
            vecs_batch = []

        for row in cur:
            cid = int(row["chunk_id"])
            d = int(row["dims"])
            if d != dims:
                raise RuntimeError(f"mixed embedding dims: expected={dims}, got={d}, chunk_id={cid}")

            v = np.frombuffer(row["vector"], dtype=np.float32)
            if v.size != dims:
                raise RuntimeError(f"bad vector size chunk_id={cid}: expected={dims}, got={v.size}")

            ids_batch.append(cid)
            vecs_batch.append(v)

            target_batch_size = calibration_size if added == 0 else batch_size
            if len(ids_batch) >= target_batch_size:
                flush_batch()

        flush_batch()
    finally:
        conn.close()
        
    indexed_ids = np.concatenate(added_id_batches)

    if added != total or indexed_ids.size != total or len(index) != total:
        raise RuntimeError(f"[TURBOVEC] Incomplete index: expected={total}, added={added}, ids={indexed_ids.size}, indexed={len(index)}")

    model_source = str(tv_cfg.get("model_source", "runtime"))
    embedding_model = embedding_model_from_cfg(cfg, backend=backend, source=model_source)

    meta = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "index_type": "turbovec_idmap",
        "path": str(index_path),
        "ids_path": str(ids_path),
        "dims": int(dims),
        "count": int(added),
        "bit_width": int(bit_width),
        "calibration_size": int(calibration_size),
        "embedding_model": embedding_model,
        "model_source": model_source,
        "normalized": True,
        "metric": "cosine",
        "db_path": str(db_path),
    }

    with TemporaryDirectory(prefix="tmp_build_", dir=out_dir) as tmp:
        build_dir = Path(tmp)
        log.info("[TURBOVEC] Saving temporary index to %s", build_dir)
        index.write(str(build_dir / "index.tvim"))
        del index

        np.save(build_dir / "ids.npy", indexed_ids)
        meta_path = build_dir / "meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8",)
        if json.loads(meta_path.read_text(encoding="utf-8")) != meta:
            raise RuntimeError("[TURBOVEC] Metadata verification failed")

        log.info("[TURBOVEC] Verifying serialized index")
        check = IdMapIndex.load(str(build_dir / "index.tvim"))
        saved_ids = np.load(build_dir / "ids.npy", allow_pickle=False)

        if (len(check) != total or check.dim != dims or check.bit_width != bit_width or not np.array_equal(saved_ids, indexed_ids) or any(int(cid) not in check for cid in saved_ids)):
            raise RuntimeError("[TURBOVEC] Saved index verification failed")

        del check
        log.info("[TURBOVEC] Verification passed")
        if current.exists():
            if previous.exists():
                shutil.rmtree(previous)

            current.rename(previous)

        try:
            build_dir.rename(current)
        except OSError:
            if previous.exists() and not current.exists():
                previous.rename(current)
            raise

    log.info("[TURBOVEC] build done added=%d path=%s model=%s", added, index_path, embedding_model)
    return meta    