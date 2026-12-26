import time
import logging
import queue
import threading
import argparse
import sys
import traceback

from dotenv import load_dotenv
from copy import deepcopy
from pathlib import Path

from core.db import connect, ensure_db
from core.config import load_config, configure_runtime
from core.embed import embed, normalize_backend_name
from core.embedding_workspace import activate_hq_workspace
from core.paths import resolve_db_path
from core.faiss import build_faiss_from_sqlite
from core.fts import sync_dirty_chunks_fts, mark_all_active_docs_dirty, rebuild_chunks_fts
from core.parent import rebuild_parent_map, sync_dirty_parent_docs, mark_all_active_docs_parent_dirty
from core.turbovec import build_turbovec_from_sqlite
from core.splade import build_splade_from_sqlite

from graph.build_graph import build_graph
from graph.build_entity_catalog import build_entity_catalog
from graph.neo4j_client import Neo4jClient
from graph.schema import ensure_schema

from utils.filters import Filters
from utils.audit import audit_integrity, audit_faiss_against_sqlite, audit_turbovec_against_sqlite
from utils.logging_setup import setup_logging
from utils.thread import producer, ingest_consumer
from utils.repair import repair_database
from utils.browser_fallback import BrowserFallback

from adapters.kqm import load_kqm_tcl_docs
from adapters.wiki import load_fandom_docs
from adapters.html import crawl_site, crawl_with_browser

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

STOP = object()

from fine_tune.train_embed import train_embedding, configure_finetune_embedding, normalize_mode    

def parse_bool(x: str) -> bool:
    return str(x).strip().lower() in ("1", "true", "yes", "y", "on")

def merge_regex(global_pat: str | None, source_pat: str | None) -> str | None:
    g = (global_pat or "").strip()
    s = (source_pat or "").strip()

    if g and s:
        return f"(?:{g})|(?:{s})"
    if g:
        return g
    if s:
        return s
    return None

def main():
    try:
        load_dotenv(project_root / ".env")

        ap = argparse.ArgumentParser()
        ap.add_argument("--DB_CRAWL", default="True")
        ap.add_argument("--DB_AUDIT", default="True")
        ap.add_argument("--DB_REPAIR", default="True")
        ap.add_argument("--PROFILE", default=None, choices=["hpc", "rpi5", "default"])
        ap.add_argument("--CONFIG", default=None)
        ap.add_argument("--EMBED_ONLY", default="False")
        ap.add_argument("--FAISS_MIGRATE", default="False")
        ap.add_argument("--FAISS_AUDIT", default="False")
        ap.add_argument("--FAISS_OVERWRITE", default="False")
        ap.add_argument("--TURBOVEC_MIGRATE", default="False")
        ap.add_argument("--TURBOVEC_AUDIT", default="False")
        ap.add_argument("--TURBOVEC_OVERWRITE", default="False")
        ap.add_argument("--SPLADE_MIGRATE", default="False",)
        ap.add_argument("--SPLADE_OVERWRITE", default="False")
        ap.add_argument("--SPLADE_LIMIT", type=int, default=None)
        ap.add_argument("--FTS_SYNC", default="False")
        ap.add_argument("--FTS_INIT", default="False")
        ap.add_argument("--FTS_REBUILD", default="False")
        ap.add_argument("--PARENT_REBUILD", default="False")
        ap.add_argument("--PARENT_SYNC", default="False")
        ap.add_argument("--PARENT_INIT", default="False")
        ap.add_argument("--GRAPH_SYNC", default="False")
        ap.add_argument("--GRAPH_FORCE", default="False")
        ap.add_argument("--GRAPH_PRUNE", default="True")
        ap.add_argument("--GRAPH_LIMIT", type=int, default=None)
        ap.add_argument("--FINETUNE_MODE", type=str.lower, choices=["lora", "dvora"], default=None,)
        ap.add_argument("--FINETUNE_EMBED", default="False",)
        ap.add_argument("--USE_FINETUNE_MODEL", default="False",)
        ap.add_argument("--BACKEND", default=None, choices=["ollama", "llamacpp", "llama.cpp", "quantum_peft"])
        args = ap.parse_args()

        do_crawl = parse_bool(args.DB_CRAWL)
        do_db_audit = parse_bool(args.DB_AUDIT)
        do_embed_only = parse_bool(args.EMBED_ONLY)
        do_faiss_migrate = parse_bool(args.FAISS_MIGRATE)
        do_faiss_audit = parse_bool(args.FAISS_AUDIT)
        do_turbovec_migrate = parse_bool(args.TURBOVEC_MIGRATE)
        turbovec_overwrite = parse_bool(args.TURBOVEC_OVERWRITE)
        do_turbovec_audit = parse_bool(args.TURBOVEC_AUDIT)
        do_db_repair = parse_bool(args.DB_REPAIR)
        faiss_overwrite = parse_bool(args.FAISS_OVERWRITE)
        do_fts_sync = parse_bool(args.FTS_SYNC)
        do_fts_init = parse_bool(args.FTS_INIT)
        do_fts_rebuild = parse_bool(args.FTS_REBUILD)
        do_parent_sync = parse_bool(args.PARENT_SYNC)
        do_parent_init = parse_bool(args.PARENT_INIT)
        do_parent_rebuild = parse_bool(args.PARENT_REBUILD)
        do_splade_migrate = parse_bool(args.SPLADE_MIGRATE)
        splade_overwrite = parse_bool(args.SPLADE_OVERWRITE)
        do_graph_sync = parse_bool(args.GRAPH_SYNC)
        graph_force = parse_bool(args.GRAPH_FORCE)
        graph_prune = parse_bool(args.GRAPH_PRUNE)
        do_finetune_embed = parse_bool(args.FINETUNE_EMBED)
        use_finetune_model = parse_bool(args.USE_FINETUNE_MODEL)

        cfg = load_config(profile=args.PROFILE, config_path=args.CONFIG)
        configure_runtime(cfg)
        setup_logging(
            cfg.get("logging", {}).get("file"),
            cfg.get("logging", {}).get("level", "INFO")
        )

        log = logging.getLogger(__name__)
        log.info("[INFO] Logging initialized")
        db_path = resolve_db_path(cfg)
        ensure_db(str(db_path))
        log.info("[INFO] Database init at %s", db_path)

        canonical_db_path = db_path
        graph_base_cfg = deepcopy(cfg)

        if do_finetune_embed or use_finetune_model:
            if args.BACKEND is not None:
                raise ValueError("Do not combine BACKEND with fine-tuned embeddings")

            if do_embed_only:
                raise ValueError("Do not combine EMBED_ONLY with FINETUNE flags")

            mode = normalize_mode(args.FINETUNE_MODE or cfg.get("peft", {}).get("mode", "lora"))

            if do_finetune_embed:
                log.info("[FINETUNE] Training embedding mode=%s", mode,)
                train_embedding(cfg, mode)

            if use_finetune_model:
                log.info("[FINETUNE] Activating mode=%s", mode,)
                finetune_cfg = configure_finetune_embedding(cfg, mode,)
                workspace_cfg = activate_hq_workspace(finetune_cfg)
                log.info("[FINETUNE] Workspace=%s", workspace_cfg["db_path"],)

            log.info("[FINETUNE] Completed")
            return

        if do_embed_only:
            runtime = cfg.setdefault("runtime", {})
            provider = normalize_backend_name(args.BACKEND or runtime.get("embedding_provider", "ollama"))
            runtime["embedding_provider"] = provider
            log.info("[EMBED_ONLY] Starting")
            log.info("[EMBED_ONLY] Backend: %s", provider)
            workspace_cfg = activate_hq_workspace(cfg, embed_only=True,)
            log.info("[EMBED_ONLY] Database: %s", workspace_cfg["db_path"],)
            log.info("[EMBED_ONLY] Completed successfully")
            return
        
        if cfg.get("runtime", {}).get("embedding_provider") == "quantum_peft":
            if args.BACKEND is not None:
                raise RuntimeError("For HQ-PEFT, select the provider using config.yaml and omit the --BACKEND override.")

            if do_crawl:
                logging.getLogger(__name__).warning("[Custom_Embedding] Disabling crawl for the embedding snapshot. Crawl into the canonical database separately.")
                do_crawl = False

        graph_only = do_graph_sync and not any((
            do_crawl,
            do_db_audit,
            do_db_repair,
            do_embed_only,
            do_faiss_migrate,
            do_faiss_audit,
            do_turbovec_migrate,
            do_turbovec_audit,
            do_splade_migrate,
            do_fts_sync,
            do_fts_init,
            do_fts_rebuild,
            do_parent_sync,
            do_parent_init,
            do_parent_rebuild,
        ))
        
        if not graph_only:
            cfg = activate_hq_workspace(cfg)
            log.info("[INFO] Embedding workspace activation completed")
        else:
            log.info("[GRAPH] Graph-only execution; skipping embedding workspace")

        if cfg.get("_hq_workspace_active"):
            log.info("[INFO] Hybrid Quantum Workspace enabled, turning off auto crawl and database repairs")
            db_path = resolve_db_path(cfg)
            do_crawl = False
            do_db_repair = False

        def embed_fn(text_or_texts, mode: str = "passage", title=None):
            return embed(cfg, text_or_texts, backend=args.BACKEND, mode=mode, title=title)
        
        def make_source_filters(s: dict) -> Filters:
            merged_deny_url = merge_regex(cfg.get("filters", {}).get("deny_url_regex"), s.get("deny_url_regex"))
            merged_deny_text = merge_regex(cfg.get("filters", {}).get("deny_text_regex"), s.get("deny_text_regex"))
            allow_url = s.get("allow_url_regex")
            return Filters(deny_url_regex=merged_deny_url, deny_text_regex=merged_deny_text, allow_url_regex=allow_url)
        
        filters = Filters(cfg.get("filters", {}).get("deny_url_regex"), cfg.get("filters", {}).get("deny_text_regex"))
        threading_cfg = cfg.get("threading", {})
        embed_queue_size = int(threading_cfg.get("embed_queue_size", 200))
        embed_workers = int(threading_cfg.get("embed_workers", 2))
        embed_batch_size = int(threading_cfg.get("embed_batch_size", 32))
        embed_batch_wait_ms = int(threading_cfg.get("embed_batch_wait_ms", 250))
        document_queue_size = int(threading_cfg.get("document_queue_size", 200))
        crawler_cfg=cfg.get("crawler", {}) or {}
        crawler_default_workers=max(1, int(crawler_cfg.get("default_workers", 2)))
        crawler_max_concurrent=max(1, int(crawler_cfg.get("max_concurrent_requests", 8)))
        crawl_semaphore=threading.BoundedSemaphore(crawler_max_concurrent)
        fts_cfg = cfg.get("fts5", {})
        fts_batch_size = int(fts_cfg.get("batch_size", 1500))

        log.info("[INFO] Threading embed_queue=%d document_queue=%d embed_workers=%d embed_batch=%d batch_wait_ms=%d",embed_queue_size, document_queue_size, embed_workers, embed_batch_size, embed_batch_wait_ms)
        log.info("[INFO] Crawler default_workers=%d max_concurrent_requests=%d", crawler_default_workers, crawler_max_concurrent)
        log.info("[INFO] runtime embedding_provider=%s qa_provider=%s accelerator=%s", cfg.get("runtime", {}).get("embedding_provider", "ollama"), cfg.get("runtime", {}).get("qa_provider", "ollama"), cfg.get("runtime", {}).get("accelerator", "auto"))
        
        if do_crawl:
            q = queue.Queue(maxsize=document_queue_size)
            producers = []
            tier_map = {}
            weight_map = {}

            for s in cfg["sources"]:
                if not s.get("enabled", True):
                    continue

                docs_iter = None
                source_filters = make_source_filters(s)
                name = s["name"]
                kind = s["kind"]
                tier_map[name] = s.get("tier", "primary")
                weight_map[name] = s.get("weight", 1.0)
                crawl_workers = max(1, int(s.get("crawl_workers", crawler_default_workers)))

                if kind == "github":
                    docs_iter = load_kqm_tcl_docs(s)

                elif kind == "fandom_api":
                    raw_max = s.get("max_pages", 200)
                    max_pages = int(raw_max) if raw_max is not None else None
                    rate = float(s.get("rate_limit_s", 1.0))
                    s_resolved = {**s, "state_file": str(db_path.parent / "fandom_last_run.txt")}
                    docs_iter = load_fandom_docs(s_resolved, rate_limit_s=rate, max_pages=max_pages, workers=crawl_workers, request_semaphore=crawl_semaphore)
                
                elif kind == "honey_html":
                    seeds=s.get("seeds", [])
                    if not seeds:
                        log.warning("[WARN] No seed for %s, skipping", name)
                        continue

                    base_url=s["base_url"]
                    rate=float(s.get("rate_limit_s",1.0))
                    raw_max=s.get("max_pages",200)
                    max_pages=int(raw_max) if raw_max is not None else None
                    workers=int(s.get("crawl_workers",2))
                    browser_cfg=s.get("browser_fallback",{}) or {}
                    honey_browser=None

                    if browser_cfg.get("enabled",False):
                        honey_browser=BrowserFallback(browser_path=browser_cfg.get("browser_path"), user_data_path=str(browser_cfg.get("user_data_path", "data/browser/honey",)), port=int(browser_cfg.get("port",9334)))
                    docs_iter=crawl_with_browser(base_url, seeds, source_filters.deny_url, source_filters.allow_url, rate_limit_s=rate, max_pages=max_pages, workers=workers, request_semaphore=crawl_semaphore, browser_fallback=honey_browser)

                elif kind in {"game8_html", "genshingg_html"}:
                    seeds = s.get("seeds", [])
                    if not seeds:
                        log.warning(f"[WARN] No seed for {name}, skipping")
                        continue

                    base_url = s["base_url"]
                    rate = float(s.get("rate_limit_s", 1.0))
                    raw_max = s.get("max_pages", 200)
                    max_pages = int(raw_max) if raw_max is not None else None
                    source_filters = make_source_filters(s)
                    for seed in seeds:
                        if not source_filters.url_allowed(seed):
                            raise RuntimeError(f"[CRAWLER_CONFIG] source={name} seed rejected by its own filters: {seed}")
                    docs_iter=crawl_site(base_url, seeds, source_filters.deny_url, source_filters.allow_url, rate_limit_s=rate, max_pages=max_pages, allowed_langs="EN", workers=crawl_workers, request_semaphore=crawl_semaphore)
                else:
                    log.warning(f"[WARN] Not implemented kind={kind}, skipping")

                if docs_iter is None:
                    continue

                log.info("[CRAWLER] source=%s kind=%s workers=%d rate_limit_s=%s", name, kind, 1 if kind=="github" else crawl_workers, s.get("rate_limit_s","n/a"))
                t = threading.Thread(target=producer, args=(name, docs_iter, q, source_filters), name=f"[THREAD_SOURCE: {name}]")
                producers.append(t)

            t_ingest = threading.Thread(target=ingest_consumer, args=(len(producers), q, str(db_path), embed_fn, cfg, filters, tier_map, weight_map, embed_workers, embed_queue_size))
            t_ingest.start()
            for t in producers:
                t.start()

            JOIN_TIMEOUT_S = 900
            stuck = []
            join_deadline = time.monotonic() + JOIN_TIMEOUT_S
            for t in producers:
                remaining = join_deadline - time.monotonic()
                if remaining <= 0:
                    if t.is_alive():
                        stuck.append(t)
                        log.error("[CRAWLER] STUCK source=%s (shared 900s deadline exhausted)", t.name)
                        try:
                            frames = sys._current_frames()
                            log.error("[CRAWLER] Stack for %s:\n%s", t.name, "".join(traceback.format_stack(frames[t.ident])))
                        except Exception:
                            log.exception("[CRAWLER] Couldn't dump stack for %s", t.name)
                    continue
                t.join(timeout=remaining)
                if t.is_alive():
                    stuck.append(t)
                    log.error("[CRAWLER] STUCK source=%s after shared deadline — thread still alive", t.name)
                    try:
                        frames = sys._current_frames()
                        log.error("[CRAWLER] Stack for %s:\n%s", t.name, "".join(traceback.format_stack(frames[t.ident])))
                    except Exception:
                        log.exception("[CRAWLER] Couldn't dump stack for %s", t.name)
            
            if stuck:
                log.error("[CRAWLER] %d stuck producer(s): %s — signaling ingest to exit", len(stuck), [t.name for t in stuck])
                for _ in stuck:
                    try:
                        q.put(("__ABORT__", STOP, STOP, STOP, STOP, STOP), timeout=30)
                    except queue.Full:
                        log.error("[CRAWLER] queue full for 30s; cannot push abort sentinel — ingest thread may hang")
                        break

            q.join()
            t_ingest.join(timeout=120)
            if t_ingest.is_alive():
                log.error("[CRAWLER] ingest thread still alive after 120s; aborting pipeline to avoid concurrent SQLite access")
                raise RuntimeError("ingest thread did not terminate; aborting to avoid DB corruption")

        if do_db_repair:
            conn = connect(str(db_path))
            log.info("[INFO] DB repair starting")
            try:
                rep = repair_database(conn, embed_fn, cfg)
                log.info("[REPAIR] docs_no_active_chunks: found=%d repaired=%d | missing_embeddings: found=%d repaired=%d", rep["docs_no_active_chunks_found"], rep["docs_no_active_chunks_repaired"], rep["chunks_missing_embeddings_found"], rep["chunks_missing_embeddings_repaired"])
            except Exception:
                log.exception("[REPAIR] Database repair failed")
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

        if do_fts_rebuild:
            conn = connect(str(db_path))
            try:
                log.info("[FTS5] full rebuild starting")
                rep = rebuild_chunks_fts(conn)
                log.info("[FTS5] full rebuild done rows=%d", rep["fts_rows_inserted"])
            finally:
                conn.close()

        elif do_fts_init or do_fts_sync or do_crawl or do_db_repair:
            conn = connect(str(db_path))
            try:
                cur = conn.cursor()
                cur.execute("SELECT COUNT(*) FROM fts_dirty_docs")
                dirty_before = int(cur.fetchone()[0] or 0)
                cur.execute("SELECT COUNT(*) FROM chunks_fts")
                fts_before = int(cur.fetchone()[0] or 0)
                log.info("[FTS5] before sync dirty_docs=%d fts_rows=%d batch_size=%d", dirty_before, fts_before, fts_batch_size)

                if do_fts_init:
                    n = mark_all_active_docs_dirty(conn, reason="initial")
                    log.info("[FTS5] marked active docs dirty count=%d", n)

                log.info("[FTS5] Start to syncing dirty chunks")
                rep = sync_dirty_chunks_fts(conn, batch_size=fts_batch_size)

                cur.execute("SELECT COUNT(*) FROM fts_dirty_docs")
                dirty_after = int(cur.fetchone()[0] or 0)

                cur.execute("SELECT COUNT(*) FROM chunks_fts")
                fts_after = int(cur.fetchone()[0] or 0)

                log.info("[FTS5] sync done dirty_docs_synced=%d inserted_rows=%d dirty_after=%d fts_rows_after=%d", rep["dirty_docs_synced"], rep["fts_rows_inserted"], dirty_after, fts_after)
            finally:
                conn.close()

        if do_db_audit:
            conn = connect(str(db_path))
            log.info("[INFO] Audit starting")

            try:
                report = audit_integrity(conn, sample_chunks=1000, sample_docs=1500, max_orphan_failures=2500, max_missing_embedding_failures=2500)

                if report.failures:
                    log.error("[AUDIT] Audit failed with %d problems", len(report.failures))

                    by_reason = {}
                    for f in report.failures:
                        by_reason[f.reason] = by_reason.get(f.reason, 0) + 1

                    for reason, n in sorted(by_reason.items(), key=lambda kv: kv[1], reverse=True):
                        log.error("  %s: %d", reason, n)

                    for f in report.failures[:10]:
                        log.error("[AUDIT] Example failure: %s", f)

                    raise RuntimeError(f"[AUDIT] Audit failed: {len(report.failures)} problems")
                log.info("[AUDIT] SQLite integrity OK, all requested stages completed successfully")
            except Exception:
                log.exception("[AUDIT] terminated due to audit/migrate failures")
                raise
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

        if do_parent_rebuild:
            conn = connect(str(db_path))
            try:
                parent_cfg = cfg.get("parent_child", {}) or {}
                children_per_parent = int(parent_cfg.get("children_per_parent", 4))
                rep = rebuild_parent_map(conn, children_per_parent=children_per_parent)
                log.info("[PARENT] rebuild done parents=%d mapped_chunks=%d children_per_parent=%d", rep["parents"], rep["mapped_chunks"], rep["children_per_parent"])
            finally:
                conn.close()
        elif do_parent_init or do_parent_sync or do_crawl or do_db_repair:
            conn = connect(str(db_path))
            try:
                parent_cfg = cfg.get("parent_child", {}) or {}
                if do_parent_init:
                    n = mark_all_active_docs_parent_dirty(conn, reason="initial_parent_build")

                rep = sync_dirty_parent_docs(conn, children_per_parent=int(parent_cfg.get("children_per_parent", 4)), batch_size=int(parent_cfg.get("batch_size", 500)))
                log.info("[PARENT] sync done dirty_docs=%d parents=%d mapped_chunks=%d",rep["dirty_docs_synced"], rep["parents_inserted"], rep["mapped_chunks"])
            finally:
                conn.close()
        
        if do_faiss_migrate:
            log.info("[MIGRATE] FAISS migrate from SQLite3 starting")
            build_faiss_from_sqlite(cfg, overwrite=faiss_overwrite)

        if do_turbovec_migrate:
            log.info("[TURBOVEC] migrate from SQLite3 starting")
            meta = build_turbovec_from_sqlite(cfg, overwrite=turbovec_overwrite, backend=args.BACKEND)
            log.info("[TURBOVEC] migrate done count=%d dims=%d bit_width=%d model=%s", meta["count"], meta["dims"], meta["bit_width"], meta["embedding_model"])

        if do_splade_migrate:
            log.info("[SPLADE] migrate from SQLite starting")
            meta = build_splade_from_sqlite(cfg, overwrite=splade_overwrite, limit=args.SPLADE_LIMIT)
            log.info("[SPLADE] migrate done chunks=%d shards=%d completed=%s", meta["chunk_count"], meta["shard_count"], meta["completed"],)

        if do_faiss_audit:
            log.info("[FAISS_AUDIT] FAISS audit starting")
            frep = audit_faiss_against_sqlite(cfg, sample_self_test=200)
            if frep.failures:
                log.error("[FAISS_AUDIT] failed with %d problems", len(frep.failures))
                by_reason = {}
                for msg in frep.failures:
                    reason = msg.split(":", 1)[0].strip()
                    by_reason[reason] = by_reason.get(reason, 0) + 1

                for reason, n in sorted(by_reason.items(), key=lambda kv: kv[1], reverse=True):
                    log.error("  %s: %d", reason, n)

                for msg in frep.failures[:20]:
                    log.error("[FAISS_AUDIT] Example failure: %s", msg)

                raise RuntimeError(f"[FAISS_AUDIT] failed: {len(frep.failures)} problems")
            log.info("[FAISS_AUDIT] FAISS integrity OK, index_total=%d ids_total=%d sqlite_active=%d dims=%d", frep.index_total, frep.ids_total, frep.sqlite_active_embeds, frep.dims)

        if do_turbovec_audit:
            log.info("[TURBOVEC_AUDIT] TurboVec audit starting")
            trep = audit_turbovec_against_sqlite(cfg, sample_self_test=200, backend=args.BACKEND)
            if trep.failures:
                log.error("[TURBOVEC_AUDIT] failed with %d problems", len(trep.failures))

                by_reason = {}
                for msg in trep.failures:
                    reason = msg.split(":", 1)[0].strip()
                    by_reason[reason] = by_reason.get(reason, 0) + 1

                for reason, n in sorted(by_reason.items(), key=lambda kv: kv[1], reverse=True):
                    log.error("  %s: %d", reason, n)

                for msg in trep.failures[:20]:
                    log.error("[TURBOVEC_AUDIT] Example failure: %s", msg)

                raise RuntimeError(f"[TURBOVEC_AUDIT] failed: {len(trep.failures)} problems")
            log.info("[TURBOVEC_AUDIT] TurboVec integrity OK, index_total=%d sqlite_active=%d dims=%d", trep.index_total, trep.sqlite_active_embeds, trep.dims)

        if do_graph_sync:
            graph_cfg = graph_base_cfg.get("neo4j", {}) or {}
            catalog_cfg = graph_cfg.get("entity_catalog", {}) or {}
            if not parse_bool(graph_cfg.get("enabled", False)):
                log.warning("[GRAPH] GRAPH_SYNC requested but neo4j.enabled=False; skipping")

            else:
                log.info("[GRAPH] synchronization starting force=%s prune=%s limit=%s", graph_force, graph_prune, args.GRAPH_LIMIT,)
                conn = connect(str(canonical_db_path))
                client = None
                try:
                    if parse_bool(catalog_cfg.get("auto_build", False)):
                        log.info("[CATALOG] Entity catalog generation starting")
                        catalog_summary = build_entity_catalog(graph_base_cfg, conn,)
                        log.info("[CATALOG] seeds=%d new=%d total=%d", catalog_summary["seed_entities"], catalog_summary["new_entities"], catalog_summary["total_entities"],)

                    client = Neo4jClient(graph_base_cfg)
                    ensure_schema(client)
                    build_graph(graph_base_cfg, conn, client, limit=args.GRAPH_LIMIT, force=graph_force, prune=graph_prune,)
                    log.info("[GRAPH] synchronization completed")
                except Exception:
                    log.exception("[GRAPH] synchronization failed")
                    raise
                finally:
                    try:
                        if client is not None:
                            client.close()
                    finally:
                        conn.close()

        log.info("[ALL] DONE!")
    except KeyboardInterrupt:
        logging.getLogger(__name__).error("[ALL] Ctrl+C received, shutting down...")
        raise SystemExit(-1)

if __name__ == "__main__":
    main()