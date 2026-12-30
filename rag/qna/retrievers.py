from __future__ import annotations
import json
import sqlite3
import faiss
import logging
import threading
import re

import numpy as np

from pathlib import Path
from turbovec import IdMapIndex

from .utils import normalize_vec_from_blob, make_fts5_query, normalize_model_name, check_faiss_model_match, extract_entity_terms
from core.splade import encode_query_sparse, load_csc_shard, load_splade_model, search_csc_shard, resolve_splade_device
from graph.neo4j_client import Neo4jClient
from graph.utils_graph import entity_key

log = logging.getLogger(__name__)

splade_model_locks = {}
splade_model_locks_guard = threading.Lock()

class FaissRetriever:
    def __init__(self, faiss_dir: Path, *, expected_model: str | None = None, mismatch_policy: str = "error"):
        current = faiss_dir / "current"
        self.index_path = current / "index.faiss"
        self.ids_path = current / "ids.npy"
        self.meta_path = current / "meta.json"

        if not (self.index_path.exists() and self.ids_path.exists() and self.meta_path.exists()):
            raise FileNotFoundError(f"FAISS bundle missing under {current}")

        self.index = faiss.read_index(str(self.index_path))
        self.ids = np.load(str(self.ids_path))
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.dims = int(self.meta["dims"])
        self.model = self.meta.get("embedding_model", "unknown")
        if expected_model:
            check_faiss_model_match(actual_model=self.model, expected_model=expected_model, policy=mismatch_policy)
        log.info("[FAISS] loaded index dims=%d model=%s ntotal=%d",
             self.dims, self.model, self.index.ntotal)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        k = min(k, self.index.ntotal)
        if k == 0:
            return []
        dists, indices = self.index.search(query_vec, k)
        out = []
        for i, score in zip(indices[0], dists[0]):
            if i < 0:
                continue
            out.append((int(self.ids[i]), float(score)))
        return out

class SqliteEmbeddingRetriever:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        cur = conn.cursor()
        cur.execute("""
            SELECT e.dims
            FROM embeddings e
            JOIN chunks c ON c.chunk_id = e.chunk_id
            WHERE c.is_active=1
            LIMIT 1
        """)
        row = cur.fetchone()
        if row is None:
            raise RuntimeError("No active embeddings found in SQLite")
        self.dims = int(row["dims"])

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        cur = self.conn.cursor()
        cur.execute("""
            SELECT e.chunk_id, e.dims, e.vector
            FROM embeddings e
            JOIN chunks c ON c.chunk_id = e.chunk_id
            WHERE c.is_active=1
        """)

        scores: list[tuple[float, int]] = []
        q = query_vec[0]

        for row in cur:
            chunk_id = int(row["chunk_id"])
            dims = int(row["dims"])
            blob = row["vector"]
            v = normalize_vec_from_blob(blob, dims)
            score = float(np.dot(q, v))
            scores.append((score, chunk_id))

        scores.sort(key=lambda x: x[0], reverse=True)
        k = min(k, len(scores))
        return [(cid, score) for score, cid in scores[:k]]
    
class BM25Retriever:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.dims = None

    def _search_fts(self, fts_query: str, top_k: int, *, weights: tuple[float, float, float, float, float]):
        if not fts_query:
            return []
        
        chunk_id_w, doc_id_w, source_w, title_w, text_w = weights
        cur = self.conn.cursor()
        cur.execute("""
            SELECT
                chunk_id,
                -bm25(chunks_fts, ?, ?, ?, ?, ?) as score
            FROM chunks_fts
            WHERE chunks_fts MATCH ?
            ORDER BY score DESC
            LIMIT ?
        """, (chunk_id_w, doc_id_w, source_w, title_w, text_w, fts_query, top_k))
        return [(int(row[0]), float(row[1])) for row in cur.fetchall()]
    
    def search(self, query: str, top_k: int, *, weights: tuple[float, float, float, float, float] | None = None):
        if weights is None:
            weights = (0.0, 0.0, 0.0, 4.0, 1.0)
        return self.search_fts(make_fts5_query(query), top_k, weights=weights)
    
    def search_fts(self, fts_query: str, top_k: int, *, weights: tuple[float, float, float, float, float] | None = None):
        return self._search_fts(fts_query, top_k, weights=weights)
    
class TurboVecRetriever:
    def __init__(self, turbovec_dir: Path, *, expected_model: str | None = None, mismatch_policy: str = "error"):
        current = turbovec_dir / "current"
        self.index_path = current / "index.tvim"
        self.meta_path = current / "meta.json"

        if not (self.index_path.exists() and self.meta_path.exists()):
            raise FileNotFoundError(f"TurboVec bundle missing under {current}")

        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.dims = int(self.meta["dims"])
        self.model = self.meta.get("embedding_model", "unknown")
        self.count = int(self.meta.get("count", 0))

        if expected_model:
            actual = normalize_model_name(self.model)
            expected = normalize_model_name(expected_model)

            if actual and expected and actual != expected:
                msg = (f"[TURBOVEC] embedding model mismatch: meta.json={self.model!r} config_expected={expected_model!r}")

                policy = str(mismatch_policy or "error").strip().lower()
                if policy == "error":
                    raise RuntimeError(msg)
                if policy == "warn":
                    log.warning(msg)
                elif policy == "ignore":
                    log.warning("[TURBOVEC] ignoring model mismatch: %s", msg)
                else:
                    raise RuntimeError(f"Unknown TurboVec mismatch policy: {policy}")

        self.index = IdMapIndex.load(str(self.index_path))
        self._search_lock = threading.Lock()
        log.info("[TURBOVEC] loaded index dims=%d model=%s count=%d path=%s", self.dims, self.model, self.count, self.index_path)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        if k <= 0 or self.count <= 0:
            return []

        q = np.asarray(query_vec, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)

        if q.ndim != 2 or q.shape[0] != 1:
            raise ValueError(f"TurboVecRetriever expects one query with shape (1, dims), got {q.shape}")

        if q.shape[1] != self.dims:
            raise ValueError(f"TurboVec query dimension mismatch: expected {self.dims}, got {q.shape[1]}")

        norm = np.linalg.norm(q, axis=1, keepdims=True)
        q = np.ascontiguousarray(q / np.maximum(norm, 1.0e-12), dtype=np.float32)
        k = min(int(k), self.count)
        with self._search_lock:
            try:
                scores, ids = self.index.search(q, k=k)
            except (TypeError, ValueError):
                scores, ids = self.index.search(q[0], k=k)

        scores = np.asarray(scores)
        ids = np.asarray(ids)
        if scores.ndim == 2:
            scores = scores[0]

        if ids.ndim == 2:
            ids = ids[0]

        return [(int(cid), float(score)) for cid, score in zip(ids, scores) if int(cid) >= 0]
    
class SpladeRetriever:
    def __init__(self, index_dir: Path, *, model_name: str, device: str, max_length: int, max_active_dims: int | None, cache_folder: str | None = None, precision: str = "fp32"):
        current = index_dir / "current"
        manifest_path = current / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"SPLADE manifest missing: {manifest_path}")

        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("completed") is not True:
            raise RuntimeError("[SPLADE] Incomplete index")
        expected = {
            "model": model_name,
            "max_length": max_length,
            "max_active_dims": max_active_dims,
        }

        for key, expected_value in expected.items():
            actual_value = self.manifest.get(key)
            if actual_value != expected_value:
                raise RuntimeError(f"[SPLADE] configuration mismatch: {key}={actual_value!r}, expected={expected_value!r}")

        model_key = (model_name, device, max_length, max_active_dims, cache_folder, precision)
        resolved_device = resolve_splade_device(device)
        self.model = load_splade_model(model_name, device=resolved_device, max_length=max_length, max_active_dims=max_active_dims, cache_folder=cache_folder, precision=precision)
        with splade_model_locks_guard:
            self.query_lock = splade_model_locks.setdefault(model_key, threading.Lock())

        self.max_active_dims = max_active_dims
        self.vocabulary_size = int(self.manifest["vocabulary_size"])
        shard_directories = sorted(path for path in current.glob("shard_*") if path.is_dir())
        if len(shard_directories) != self.manifest["shard_count"]:
            raise RuntimeError(f"[SPLADE] Shard count mismatch: expected={self.manifest['shard_count']} actual={len(shard_directories)}")
        
        if not shard_directories:
            raise RuntimeError(f"[SPLADE] No SPLADE shards found under {current}")

        self.shards = [load_csc_shard(path) for path in shard_directories]
        log.info("[SPLADE] loaded shards=%d chunks=%d model=%s", len(self.shards), int(self.manifest["chunk_count"]), model_name,)

    def search(self, query: str, k: int,) -> list[tuple[int, float]]:
        if k <= 0:
            return []

        with self.query_lock:
            (query_indices, query_values, dimensions,) = encode_query_sparse(self.model, query, max_active_dims=self.max_active_dims,)

        if dimensions != self.vocabulary_size:
            raise RuntimeError(f"[SPLADE] query dimension mismatch: query={dimensions} index={self.vocabulary_size}")

        candidates: list[tuple[int, float]] = []
        for matrix, chunk_ids, _ in self.shards:
            candidates.extend(search_csc_shard(matrix, chunk_ids, query_indices, query_values, k=k))
        candidates.sort(key=lambda item: item[1], reverse=True)
        results = candidates[:k]
        log.info("[SPLADE] query_dims=%d candidates=%d returned=%d", query_indices.size, len(candidates), len(results))
        return results

class Neo4jGraphRetriever:
    def __init__(self,cfg:dict):
        self.cfg=cfg
        self.client=Neo4jClient(cfg)
        ncfg=cfg.get("neo4j",{}) or {}
        self.max_hops=max(1, min(3, int(ncfg.get("max_hops", 2))))
        self.exact_entity_boost=float(ncfg.get("exact_entity_boost", 2.0))
        npmi_cfg = ncfg.get("npmi", {}) or {}
        rcfg = npmi_cfg.get("retrieval", {}) or {}
        self.npmi_enabled = bool(rcfg.get("enabled", False))
        self.npmi_min_support = int(rcfg.get("min_support", 5))
        self.npmi_min_score = float(rcfg.get("min_npmi", 0.45))
        self.npmi_weight = float(rcfg.get("weight", 0.30))
        self.npmi_max_neighbors = int(rcfg.get("max_neighbors", 10))

        if not 0 <= self.npmi_min_score <= 1:
            raise ValueError("Invalid retrieval NPMI threshold")

        if not 0 <= self.npmi_weight <= 1:
            raise ValueError("Invalid retrieval NPMI weight")

        if self.npmi_min_support < 1:
            raise ValueError("Invalid retrieval NPMI support")

        if self.npmi_max_neighbors < 1:
            raise ValueError("Invalid retrieval neighbor count")

    @staticmethod
    def _normalize(value:str)->str:
        return " ".join(str(value or "").replace("’", "'").casefold().split())

    @classmethod
    def _contains_phrase(cls,text:str,phrase:str)->bool:
        text=cls._normalize(text)
        phrase=cls._normalize(phrase)
        if not phrase:
            return False
        return re.search(r"(?<!\w)"+re.escape(phrase)+r"(?!\w)",text) is not None

    def _seed_keys(self, question:str)->list[str]:
        term_keys=[]
        for term in extract_entity_terms(question):
            key=entity_key(term)
            if key and key not in term_keys:
                term_keys.append(key)

        rows=[]
        if term_keys:
            rows.extend(self.client.query("""
                MATCH (e:Entity)
                WHERE e.key IN $keys
                RETURN e.key AS key, e.name AS name, coalesce(e.aliases,[]) AS aliases
            """, keys=term_keys))

        rows.extend(self.client.query("""
            MATCH (e:Entity)
            WHERE size(trim(coalesce(e.name,'')))>=2
              AND (
                toLower($question) CONTAINS toLower(e.name)
                OR any(alias IN coalesce(e.aliases, [])
                    WHERE size(trim(alias)) >= 2
                    AND toLower($question) CONTAINS toLower(alias))
              )
            RETURN e.key AS key, e.name AS name, coalesce(e.aliases, []) AS aliases
            LIMIT 100
        """, question=question))

        out=[]
        seen=set()
        for row in rows:
            key=str(row.get("key") or "").strip()
            name=str(row.get("name") or "").strip()
            aliases=[str(x).strip() for x in row.get("aliases", []) if str(x).strip()]
            if not key or key in seen:
                continue

            matched=(key in term_keys or self._contains_phrase(question, name))
            if not matched:
                matched=any(self._contains_phrase(question, alias) for alias in aliases)
            if not matched:
                continue

            seen.add(key)
            out.append(key)

        return out[:8]

    def _npmi_scores(self, seed_keys: list[str], k: int,) -> dict[int, float]:
        if not self.npmi_enabled or not seed_keys:
            return {}

        rows = self.client.query("""
            MATCH (seed:Entity)
            WHERE seed.key IN $seed_keys

            CALL (seed) {
                MATCH (seed)-[r:CO_OCCURS_WITH]-(other:Entity)

                WHERE r.method = 'npmi'
                  AND r.source = 'genshin_wiki'
                  AND r.npmi >= $min_npmi
                  AND r.support >= $min_support

                RETURN other, r
                ORDER BY r.npmi DESC, r.support DESC, other.key
                LIMIT $max_neighbors
            }

            MATCH (seed)-[:MENTIONED_IN]->(c:Chunk)
                  <-[:MENTIONED_IN]-(other)

            WHERE c.source = 'genshin_wiki'

            RETURN
                c.chunk_id AS chunk_id,
                max(r.npmi) AS score

            ORDER BY score DESC, chunk_id
            LIMIT $k
        """, seed_keys=seed_keys, min_npmi=self.npmi_min_score, min_support=self.npmi_min_support, max_neighbors=self.npmi_max_neighbors, k=int(k),)

        return {int(row["chunk_id"]): float(row["score"]) for row in rows if row.get("chunk_id") is not None}

    def reaction_options(self, *, party: list[str], aura: str, trigger: str, game_version: str,) -> list[dict]:
        party_keys = sorted({entity_key(name) for name in party if entity_key(name)})
        if not party_keys:
            return []

        return self.client.query("""
            MATCH (r:ReactionRule)
                -[:VALID_IN]->(v:GameVersion)

            WHERE v.key=$version
              AND toLower(r.aura)=toLower($aura)
              AND toLower(r.trigger)=toLower($trigger)
              AND any(
                  character IN $party
                  WHERE character IN r.enablers
              )

            RETURN
                r.name AS reaction,
                r.family AS family,
                r.base AS base_reaction,
                r.aura AS aura,
                r.trigger AS trigger,
                v.key AS game_version,
                [
                    character IN $party
                    WHERE character IN r.enablers
                ] AS enabling_characters

            ORDER BY reaction
        """, party=party_keys, aura=aura, trigger=trigger, version=str(game_version),)

    def search(self, question:str, k:int)->list[tuple[int,float]]:
        if k<=0:
            return []

        seed_keys=self._seed_keys(question)
        if not seed_keys:
            log.info("[GRAPH] query=%r no entity seeds", question)
            return []

        hops=self.max_hops
        candidate_k = k * 3 if self.npmi_enabled else k
        rows=self.client.query(f"""
            MATCH (seed:Entity)
            WHERE seed.key IN $seed_keys

            CALL (seed) {{
                MATCH (seed)-[:MENTIONED_IN]->(c:Chunk)<-[:HAS_CHUNK]-(d:Document)
                RETURN
                    c.chunk_id AS chunk_id,
                    CASE
                        WHEN toLower(d.title)=toLower(seed.name)
                          OR toLower(d.title) STARTS WITH toLower(seed.name)
                        THEN $exact_boost
                        ELSE 1.0
                    END AS score

                UNION ALL

                MATCH p=(seed)-[:RELATION*1..{hops}]-(other:Entity)
                UNWIND relationships(p) AS rel
                MATCH (c:Chunk)
                WHERE c.chunk_id=rel.evidence_chunk_id
                WITH c, other, rel, length(p) AS distance
                RETURN
                    c.chunk_id AS chunk_id,
                    $exact_boost
                    * CASE WHEN other.key IN $seed_keys THEN 1.5 ELSE 1.0 END
                    * coalesce(rel.confidence, 0.5)
                    / toFloat(distance) AS score
            }}

            RETURN chunk_id,max(score) AS score
            ORDER BY score DESC,chunk_id
            LIMIT $k
        """, seed_keys=seed_keys, exact_boost=self.exact_entity_boost, k=int(candidate_k))

        scores = {int(row["chunk_id"]): float(row["score"]) for row in rows if row.get("chunk_id") is not None}
        npmi_scores = self._npmi_scores(seed_keys, candidate_k,)
        for chunk_id, association in npmi_scores.items():
            base_score = scores.get(chunk_id, 1.0)
            scores[chunk_id] = (base_score + self.npmi_weight * association)

        results = sorted(scores.items(), key=lambda item: (-item[1], item[0]),)[:k]
        log.info("[GRAPH] query=%r seeds=%s hops=%d npmi=%s associations=%d candidates=%d returned=%d", question, seed_keys, hops, self.npmi_enabled, len(npmi_scores), len(scores), len(results),)
        return results

    def close(self):
        self.client.close()