from __future__ import annotations

import json, time, logging, shutil, os, faiss

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from core.paths import resolve_db_path, resolve_faiss_dir
from core.db import read_only_connect
from core.embed import embedding_model_name
from core.config import resolve_thread_count
from utils.audit import audit_faiss_against_sqlite

log = logging.getLogger(__name__)

def atomic_promote(build_dir: Path, current_dir: Path):
    old = current_dir.with_name(current_dir.name + ".old")
    if old.exists():
        shutil.rmtree(old)

    if current_dir.exists():
        current_dir.rename(old)
    build_dir.rename(current_dir)

def build_faiss_from_sqlite(cfg: dict, *, batch: int = 5000, add_batch: int = 2000, log_every: int = 20000, threads: int | None = None, overwrite: bool = False) -> Path:
    db_path = resolve_db_path(cfg)
    faiss_root = resolve_faiss_dir(cfg)
    current_dir = faiss_root / "current"
    
    if current_dir.exists() and not overwrite:
        raise RuntimeError(f"[FAISS] {current_dir} exists; pass overwrite=True to rebuild")
    
    log.info("[FAISS] Building from db=%s", db_path)

    conn = read_only_connect(str(db_path))
    conn.execute("BEGIN")
    cur = conn.cursor()
    cur.execute("""
        SELECT
            COUNT(*) AS n,
            MIN(e.dims) AS dims,
            MAX(e.dims) AS max_dims,

            COUNT(*) FILTER (
                WHERE e.chunk_id IS NULL
            ) AS missing,

            COUNT(*) FILTER (
                WHERE e.chunk_id IS NOT NULL
                AND (
                    typeof(e.dims) != 'integer'
                    OR e.dims <= 0
                    OR typeof(e.vector) != 'blob'
                    OR length(e.vector) != 4 * e.dims
                )
            ) AS invalid

        FROM chunks c
        JOIN docs d ON d.doc_id = c.doc_id
        LEFT JOIN embeddings e ON e.chunk_id = c.chunk_id

        WHERE c.is_active = 1
        AND COALESCE(d.status, 1) = 1
    """)

    row = cur.fetchone()
    if (not row["n"] or row["missing"] or row["invalid"] or row["dims"] != row["max_dims"]):
        conn.close()
        raise RuntimeError(f"[FAISS] Incomplete or inconsistent corpus: {dict(row)}")

    nrows = int(row["n"])
    d = int(row["dims"])
    log.info("[FAISS] vectors=%d dims=%d", nrows, d)
    
    faiss_cfg = cfg.get("faiss", {}) or {}
    index_mode = str(faiss_cfg.get("index_mode", "flat_ip")).strip().lower()
    metric_name = str(faiss_cfg.get("metric", "cosine")).strip().lower()
    batch = int(faiss_cfg.get("batch_size", batch))
    add_batch = int(faiss_cfg.get("add_batch_size", add_batch))

    if threads is None:
        cpu_limit = resolve_thread_count(cfg.get("runtime", {}).get("cpu_threads", "auto"))
        threads = resolve_thread_count(faiss_cfg.get("threads", "auto"), limit=cpu_limit)

    if min(batch, add_batch, threads) < 1:
        raise ValueError("Invalid FAISS build configuration")

    if metric_name == "cosine":
        metric_type = faiss.METRIC_INNER_PRODUCT
        normalize = True
    elif metric_name == "ip":
        metric_type = faiss.METRIC_INNER_PRODUCT
        normalize = False
    elif metric_name == "l2":
        metric_type = faiss.METRIC_L2
        normalize = False
    else:
        raise RuntimeError(f"[FAISS] unsupported metric={metric_name}")
    
    if index_mode == "flat_ip":
        if metric_type == faiss.METRIC_INNER_PRODUCT:
            index = faiss.IndexFlatIP(d)
        else:
            index = faiss.IndexFlatL2(d)
    elif index_mode == "flat_l2":
        index = faiss.IndexFlatL2(d)
    elif index_mode == "hnsw":
        hnsw_m = int(faiss_cfg.get("hnsw_m", 32))
        index = faiss.IndexHNSWFlat(d, hnsw_m, metric_type)
        index.hnsw.efConstruction = int(faiss_cfg.get("hnsw_ef_construction", 200))
        index.hnsw.efSearch = int(faiss_cfg.get("hnsw_ef_search", 64))
    elif index_mode in {"ivf_flat", "ivf_sq", "ivf_sqfp16"}:
        nlist = int(faiss_cfg.get("nlist", 256))
        if not 1 <= nlist <= nrows:
            raise ValueError(f"[FAISS] Invalid nlist={nlist} for {nrows} vectors")

        quantizer = faiss.IndexFlat(d, metric_type)
        if index_mode == "ivf_flat":
            index = faiss.IndexIVFFlat(quantizer, d, nlist, metric_type)
        else:
            sq_type = ("sqfp16" if index_mode == "ivf_sqfp16" else str(faiss_cfg.get("sq_type", "sq8")).lower())
            sq = faiss.ScalarQuantizer
            types = {
                "sq4": sq.QT_4bit,
                "sq6": sq.QT_6bit,
                "sq8": sq.QT_8bit,
                "sqfp16": sq.QT_fp16,
            }

            if sq_type not in types:
                raise ValueError(f"Unsupported sq_type={sq_type}")

            index = faiss.IndexIVFScalarQuantizer(quantizer, d, nlist, types[sq_type], metric_type)
    elif index_mode == "cagra":
        if not hasattr(faiss, "GpuIndexCagra") or not hasattr(faiss, "Dataset"):
            raise RuntimeError("[FAISS] CAGRA requires FAISS with cuVS and Dataset support")

        cc = faiss.GpuIndexCagraConfig()
        cc.device = int(faiss_cfg.get("cagra_device", 0))
        if not 0 <= cc.device < faiss.get_num_gpus():
            raise RuntimeError("[FAISS] Requested CUDA device is unavailable")

        cc.graph_degree = int(faiss_cfg.get("cagra_graph_degree", 64))
        cc.intermediate_graph_degree = int(faiss_cfg.get("cagra_intermediate_graph_degree", 128))

        if not 0 < cc.graph_degree <= cc.intermediate_graph_degree < nrows:
            raise ValueError("[FAISS] Invalid CAGRA graph degrees")

        if cc.graph_degree % 2:
            raise ValueError("[FAISS] Use an even graph degree for HNSW export")

        algo = str(faiss_cfg.get("cagra_build_algo", "nn_descent")).lower()
        if algo not in {"nn_descent", "ivf_pq", "iterative_search", "brute_force"}:
            raise ValueError(f"Unsupported CAGRA algorithm: {algo}")

        cc.build_algo = getattr(faiss, "graph_build_algo_" + algo.upper())
        Xall = np.empty((nrows, d), dtype=np.float32)
        index = None
        log.info("[CAGRA] GPU=%d algorithm=%s host_memory=%.2f GiB", cc.device, algo, Xall.nbytes / 1024**3)
    else:
        raise RuntimeError(f"[FAISS] unsupported index_mode={index_mode}")

    max_threads = faiss.omp_get_max_threads()
    
    if threads is None:
        physical = os.cpu_count() or 1
        use_threads = min(physical, max_threads)
    else:
        use_threads = min(threads, max_threads)
    
    try:
        faiss.omp_set_num_threads(use_threads)
        log.info("[FAISS] OMP threads=%d (max_available=%d)", use_threads, max_threads)
    except Exception:
        log.warning("[FAISS] Could not set OMP threads")

    ids: list[int] = []
    total = 0
    t0 = time.time()
    offset = 0

    train_vecs: list[np.ndarray] = []
    train_ids: list[list[int]] = []
    trained = not isinstance(index, faiss.IndexIVF)

    while True:
        cur.execute("""
            SELECT
                e.chunk_id AS chunk_id,
                e.dims AS dims,
                e.vector AS vector
            FROM embeddings e
            JOIN chunks c ON c.chunk_id = e.chunk_id
            JOIN docs d ON d.doc_id = c.doc_id
            WHERE c.is_active = 1
            AND COALESCE(d.status, 1) = 1
            ORDER BY e.chunk_id
            LIMIT ? OFFSET ?
        """, (batch, offset))
        rows = cur.fetchall()
        if not rows:
            break

        batch_ids: list[int] = []
        vecs: list[np.ndarray] = []

        for r in rows:
            cid = int(r["chunk_id"])
            dims = int(r["dims"])
            blob = r["vector"]

            if dims != d:
                raise RuntimeError(f"[FAISS] dims mismatch chunk_id={cid}: {dims} != {d}")
            
            v = np.frombuffer(blob, dtype=np.float32)
            if v.size != d:
                raise RuntimeError(f"[FAISS] vector size mismatch chunk_id={cid}: {v.size} != {d}")

            batch_ids.append(cid)
            vecs.append(v)
        
        X = np.ascontiguousarray(np.stack(vecs, axis=0), dtype=np.float32,)
        if not np.isfinite(X).all():
            invalid_rows = np.where(~np.isfinite(X).all(axis=1))[0]
            invalid_ids = [batch_ids[i] for i in invalid_rows]
            raise RuntimeError(f"[FAISS] NaN or Inf detected in chunks: {invalid_ids}")

        if normalize:
            norms = np.linalg.norm(X, axis=1)
            if np.any(norms <= 1e-12):
                invalid_rows = np.where(norms <= 1e-12)[0]
                invalid_ids = [batch_ids[i] for i in invalid_rows]
                raise RuntimeError(f"[FAISS] Zero-norm embeddings: {invalid_ids}")
            faiss.normalize_L2(X)

        if index_mode == "cagra":
            Xall[offset:offset + len(rows)] = X
            ids.extend(batch_ids)
            offset += len(rows)
            total += len(rows)
            if total % log_every == 0:
                log.info("[CAGRA] loaded=%d/%d", total, nrows)

            continue

        if isinstance(index, faiss.IndexIVF) and not trained:
            train_vecs.append(X)
            train_ids.append(batch_ids)
            total_train = sum(arr.shape[0] for arr in train_vecs)
            nlist = int(faiss_cfg.get("nlist", 256))
            if total_train >= min(nrows, max(10000, nlist * 40)):
                Xtrain = np.vstack(train_vecs)
                log.info("[FAISS] training IVF index on %d vectors", Xtrain.shape[0])
                index.train(Xtrain)
                trained = True
                for buffered_X, buffered_ids in zip(train_vecs, train_ids):
                    bn = buffered_X.shape[0]
                    start = 0
                    while start < bn:
                        end = min(start + add_batch, bn)
                        index.add(buffered_X[start:end])
                        ids.extend(buffered_ids[start:end])
                        total += (end - start)
                        start = end

                train_vecs.clear()
                train_ids.clear()
                offset += len(rows)
                continue

            offset += len(rows)
            continue

        n = X.shape[0]
        start = 0
        while start < n:
            end = min(start + add_batch, n)
            index.add(X[start:end])
            ids.extend(batch_ids[start:end])
            total += (end - start)
            start = end

        offset += len(rows)
        if total and total % log_every == 0:
            dt = time.time() - t0
            rate = total / max(dt, 1e-9)
            log.info("[FAISS] indexed=%d rate=%.0f vec/s", total, rate)
    
    conn.close()
    if index_mode == "cagra":
        if total != nrows:
            raise RuntimeError("[CAGRA] Incomplete dataset")

        log.info("[CAGRA] Building GPU graph")
        res = faiss.StandardGpuResources()
        gpu = faiss.GpuIndexCagra(res, d, metric_type, cc)
        gpu.train(faiss.Dataset.viewHost(Xall))
        log.info("[CAGRA] Exporting to CPU HNSW")
        index = faiss.IndexHNSWCagra(d, cc.graph_degree // 2, metric_type)
        index.base_level_only = True
        gpu.copyTo(index)
        index.hnsw.efSearch = int(faiss_cfg.get("hnsw_ef_search", 128))
        if (index.ntotal != nrows or index.d != d or index.metric_type != metric_type):
            raise RuntimeError("[CAGRA] Export integrity failure")

        del gpu, res, Xall
        log.info("[CAGRA] Export complete vectors=%d", index.ntotal)

    if isinstance(index, faiss.IndexIVF):
        if not trained:
            raise RuntimeError("[FAISS] IVF index never got enough training vectors")
        index.nprobe = min(index.nlist, max(1, int(faiss_cfg.get("nprobe", 16))))
        index.make_direct_map()
    
    with TemporaryDirectory(prefix="tmp_build_", dir=faiss_root) as tmp:
        build_dir = Path(tmp)
        index_path = build_dir / "index.faiss"
        ids_path = build_dir / "ids.npy"
        meta_path = build_dir / "meta.json"    
        faiss.write_index(index, str(index_path))
        log.info("[FAISS] Index written at %s", str(index_path))
        if index.ntotal == 0:
            raise RuntimeError("[FAISS] Empty index")

        if index.ntotal != len(ids):
            raise RuntimeError(f"[FAISS] Index/ID count mismatch: {index.ntotal} != {len(ids)}")

        if len(ids) != len(set(ids)):
            raise RuntimeError("[FAISS] Duplicate chunk IDs detected")

        log.info("[FAISS] Index integrity PASSED: %d vectors", index.ntotal)
        np.save(str(ids_path), np.asarray(ids, dtype=np.int64))
        log.info("[FAISS] Index ids written at %s", str(ids_path))
        meta = {
            "stored_type": type(index).__name__,
            "faiss_version": faiss.__version__,
            "sq_type": (sq_type if index_mode in {"ivf_sq", "ivf_sqfp16"} else None),
            "nlist": getattr(index, "nlist", None),
            "nprobe": getattr(index, "nprobe", None),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "dims": d,
            "count": int(index.ntotal),
            "metric": metric_name,
            "faiss_index": index_mode,
            "normalized": normalize,
            "db_path": str(db_path),
            "cagra_build_algo": (algo if index_mode == "cagra" else None),
            "cagra_graph_degree": (cc.graph_degree if index_mode == "cagra" else None),
            "build_device": (f"cuda:{cc.device}" if index_mode == "cagra" else "cpu"),
            "search_device": "cpu",
            "embedding_backend": cfg.get("runtime", {}).get("embedding_provider", "unknown"),
            "embedding_model": embedding_model_name(cfg),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        log.info("[FAISS] JSON written at %s", str(meta_path))
        if index.ntotal > 0:
            pick = min(123, index.ntotal - 1)
            q = np.zeros((1, d), dtype=np.float32)
            index.reconstruct(pick, q[0])
            D, I = index.search(q, 5)
            log.info("[FAISS] self-test pick=%d top=%d score=%.4f", pick, int(I[0,0]), float(D[0,0]))

        if (index.ntotal != nrows or index.d != d or index.metric_type != metric_type):
            raise RuntimeError("[FAISS] Index count, dimension or metric mismatch")

        # Release the in-memory build before loading the audit copy.
        del index, ids
        log.info("[FAISS] Auditing staged index")
        report = audit_faiss_against_sqlite(cfg, index_dir=str(build_dir), sample_self_test=0,)
        if report.failures:
            raise RuntimeError(f"[FAISS] Staged index rejected: {report.failures[:5]}")

        log.info("[FAISS] Staged index audit passed vectors=%d dims=%d", report.index_total, report.dims,)
        atomic_promote(build_dir, current_dir)
        
    log.info("[FAISS] promoted -> %s", current_dir)
    return current_dir