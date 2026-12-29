import threading, queue, logging, time
from dataclasses import dataclass
from typing import Callable
from core.pipeline import process_document, defang_tables
from core.db import connect
from core.embed import NonRetryableEmbedError

log = logging.getLogger(__name__)
STOP = object()

@dataclass(frozen=True)
class EmbedJob:
    chunk_id: int
    text: str
    title: str | None = None

@dataclass(frozen=True)
class EmbedResult:
    chunk_id: int
    dims: int | None
    vec: bytes | None

def embed_batch_resilient(embed_fn, prepared_jobs, min_chars, worker_id):
    if not prepared_jobs:
        return []

    texts = [txt for _, txt in prepared_jobs]
    titles = [job.title for job, _ in prepared_jobs]

    try:
        batch_results = embed_fn(texts, title=titles)
        if len(batch_results) != len(prepared_jobs):
            raise RuntimeError(f"Batch result count mismatch: got={len(batch_results)} expected={len(prepared_jobs)}")

        out = []
        for (job, _), (vec, dims) in zip(prepared_jobs, batch_results):
            out.append(EmbedResult(chunk_id=job.chunk_id, dims=dims, vec=vec))
        return out

    except NonRetryableEmbedError as e:
        if len(prepared_jobs) == 1:
            job, cur_txt = prepared_jobs[0]
            last_err = e

            for attempt in range(8):
                try:
                    vec, dims = embed_fn(cur_txt, title = job.title)
                    return [EmbedResult(chunk_id=job.chunk_id, dims=dims, vec=vec)]
                except NonRetryableEmbedError as ex:
                    last_err = ex
                    log.warning(
                        "[EMBED-%d] shrink retry %d/8 chunk_id=%s len=%d err=%s",
                        worker_id, attempt + 1, job.chunk_id, len(cur_txt), type(ex).__name__
                    )
                    if len(cur_txt) <= min_chars:
                        break
                    cur_txt = cur_txt[:max(min_chars, len(cur_txt) // 2)]
                except Exception as ex:
                    last_err = ex
                    log.warning(
                        "[EMBED-%d] single retry %d/8 chunk_id=%s len=%d err=%s",
                        worker_id, attempt + 1, job.chunk_id, len(cur_txt), type(ex).__name__
                    )
                    if len(cur_txt) <= min_chars:
                        break
                    cur_txt = cur_txt[:max(min_chars, len(cur_txt) // 2)]

            return [EmbedResult(chunk_id=job.chunk_id, dims=None, vec=None)]

        mid = len(prepared_jobs) // 2
        left = embed_batch_resilient(embed_fn, prepared_jobs[:mid], min_chars, worker_id)
        right = embed_batch_resilient(embed_fn, prepared_jobs[mid:], min_chars, worker_id)
        return left + right

    except Exception as e:
        if len(prepared_jobs) == 1:
            job, cur_txt = prepared_jobs[0]
            log.warning("[EMBED-%d] non-retryable failure chunk_id=%s err=%s", worker_id, job.chunk_id, e)
            return [EmbedResult(chunk_id=job.chunk_id, dims=None, vec=None)]

        mid = len(prepared_jobs) // 2
        left = embed_batch_resilient(embed_fn, prepared_jobs[:mid], min_chars, worker_id)
        right = embed_batch_resilient(embed_fn, prepared_jobs[mid:], min_chars, worker_id)
        return left + right

def producer(source_name: str, docs_iter, out_q: queue.Queue, source_filters=None, cancel: threading.Event | None = None,):
    def send(item) -> bool:
        while cancel is None or not cancel.is_set():
            try:
                out_q.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue

        return False

    produced = 0
    try:
        for item in docs_iter:
            if cancel is not None and cancel.is_set():
                return
            if len(item) == 5:
                url, title, text, last_modified, etag = item
            elif len(item) == 3:
                url, title, text = item
                last_modified = etag = None
            else:
                log.warning("[PRODUCER] [%s] unexpected item shape %d, skipping", source_name, len(item))
                continue

            if source_filters and not source_filters.url_allowed(url):
                continue

            if not text or not text.strip():
                log.warning(
                    "[PRODUCER] [%s] skipped empty text url=%s", source_name, url)
                continue

            minimum_chars = (800 if source_name == "game8" else 100)
            if len(text.strip()) < minimum_chars:
                log.warning("[PRODUCER] [%s] skipped short text url=%s chars=%d", source_name, url, len(text.strip()),)
                continue

            if not send((source_name, url, title, text, last_modified, etag,)):
                return

            produced += 1
            if out_q.maxsize > 0 and produced % out_q.maxsize == 0:
                log.info("[PRODUCER] [%s] produced=%d q=%d", source_name, produced, out_q.qsize(),)

    except Exception:
        log.exception("[PRODUCER] [%s] crashed", source_name,)
        raise

    finally:
        send((source_name, STOP, STOP, STOP, STOP, STOP))
        log.info("[PRODUCER] [%s] finished produced=%d", source_name, produced,)

def embed_worker(embed_fn: Callable, embed_q: queue.Queue, res_q: queue.Queue, cfg: dict, worker_id: int):
    max_chars = int(cfg.get("pipeline", {}).get("max_embed_chars", 1800))
    min_chars = int(cfg.get("pipeline", {}).get("min_embed_chars", 800))
    thread_cfg = cfg.get("threading", {}) or {}
    batch_size = max(1, int(thread_cfg.get("embed_batch_size", 32)))
    batch_wait_s = max(0.0, float(thread_cfg.get("embed_batch_wait_ms", 250)) / 1000.0)

    while True:
        first_job = embed_q.get()
        if first_job is STOP:
            embed_q.task_done()
            return

        jobs = [first_job]
        stop_after_batch = False
        deadline = time.monotonic() + batch_wait_s
        while len(jobs) < batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break

            try:
                next = embed_q.get(timeout=remaining)
            except queue.Empty:
                break

            if next is STOP:
                embed_q.task_done()
                stop_after_batch = True
                break

            jobs.append(next)

        try:
            prepared_jobs: list[tuple[EmbedJob, str]] = []
            emitted: set[int] = set()
            for job in jobs:
                assert isinstance(job, EmbedJob)
                txt = job.text or ""
                safe_txt = txt[:max_chars] if len(txt) > max_chars else txt
                safe_txt = defang_tables(safe_txt)
                if not safe_txt:
                    res_q.put(EmbedResult(chunk_id=job.chunk_id, dims=None, vec=None))
                    emitted.add(job.chunk_id)
                    continue

                prepared_jobs.append((job, safe_txt))

            if not prepared_jobs:
                if stop_after_batch:
                    return
                continue

            started = time.perf_counter()
            try:
                results = embed_batch_resilient(embed_fn, prepared_jobs, min_chars, worker_id)
                if len(results) != len(prepared_jobs):
                    log.warning("[EMBED-%d] batch result count mismatch: got=%d expected=%d", worker_id, len(results), len(prepared_jobs),)
                    for i in range(len(results), len(prepared_jobs)):
                        results.append(EmbedResult(chunk_id=prepared_jobs[i][0].chunk_id, dims=None, vec=None,))
                for result in results:
                    res_q.put(result)
                    emitted.add(result.chunk_id)
            except Exception as exc:
                log.exception("[EMBED-%d] unexpected fatal error in batch", worker_id)
                for job, _ in prepared_jobs:
                    if job.chunk_id not in emitted:
                        res_q.put(EmbedResult(chunk_id=job.chunk_id, dims=None, vec=None))
                        emitted.add(job.chunk_id)
                raise

            elapsed = time.perf_counter() - started
            success = sum(1 for r in results if r.vec is not None and r.dims is not None)
            failed = len(results) - success
            rate = len(prepared_jobs) / elapsed if elapsed > 0 else 0.0
            log.info("[EMBED-%d] batch=%d ok=%d failed=%d elapsed=%.3fs rate=%.1f chunks/s q=%d", worker_id, len(prepared_jobs), success, failed, elapsed, rate, embed_q.qsize())

        finally:
            for _ in jobs:
                embed_q.task_done()

        if stop_after_batch:
            return

def ingest_consumer(num_producers: int, doc_q: queue.Queue, db_path: str, embed_fn: Callable[[str], tuple[bytes, int]], cfg: dict, filters, tier_map: dict, weight_map: dict, embed_workers: int = 2, embed_queue_size: int = 200):
    log.info("[INGEST] start db_path=%s producers=%d embed_workers=%d",db_path, num_producers, embed_workers)
    wiki_sources = {s["name"] for s in cfg["sources"] if s["kind"] == "fandom_api"}
    conn = connect(db_path)
    embed_q: queue.Queue = queue.Queue(maxsize=embed_queue_size)
    embed_res_q: queue.Queue = queue.Queue()

    workers = []
    for wid in range(embed_workers):
        t = threading.Thread(target=embed_worker, args=(embed_fn, embed_q, embed_res_q, cfg, wid), daemon=False,)
        t.start()
        workers.append(t)

    finished = 0
    processed = skipped = failed = 0
    pending_embeds = 0
    last_commit = time.monotonic()
    inserted_since_commit = 0

    def drain_results(max_n: int = 200) -> int:
        nonlocal pending_embeds, last_commit
        nonlocal inserted_since_commit, failed
        drained = 0
        batch = []

        while drained < max_n:
            try:
                res = embed_res_q.get_nowait()
            except queue.Empty:
                break
            try:
                if (res.vec is not None and res.dims is not None and res.dims > 0 and len(res.vec) == res.dims * 4):
                    batch.append((res.chunk_id, res.dims, res.vec))
                    inserted_since_commit += 1
                else:
                    failed += 1
                    log.error("[INGEST] Invalid embedding chunk_id=%s dims=%s bytes=%s", res.chunk_id, res.dims, len(res.vec) if res.vec is not None else None,)

                pending_embeds -= 1
            finally:
                embed_res_q.task_done()
            drained += 1

        if batch:
            cur = conn.cursor()
            cur.executemany("INSERT OR REPLACE INTO embeddings(chunk_id, dims, vector) VALUES(?, ?, ?)", batch)

        now = time.monotonic()
        if inserted_since_commit >= 2500 or (inserted_since_commit > 0 and now - last_commit >= 3.0):
            conn.commit()
            last_commit = now
            inserted_since_commit = 0

        return drained
    
    try:
        while finished < num_producers:
            drain_results(256)
            try:
                src, url, title, text, last_modified, etag = doc_q.get(timeout=1.0)
            except queue.Empty:
                log.info("[INGEST] idle finished=%d/%d doc_q=%d pending=%d embed_q=%d res_q=%d", finished, num_producers, doc_q.qsize(), pending_embeds, embed_q.qsize(), embed_res_q.qsize())
                drain_results(2048)
                continue
            try:
                if url is STOP:
                    finished += 1
                    continue

                if not filters.url_allowed(url):
                    skipped += 1
                    continue
                if not text or not text.strip():
                    skipped += 1
                    continue

                tier = tier_map.get(src, "primary")
                weight = weight_map.get(src, 1.0)
                chunks_to_embed = process_document(conn, embed_fn, cfg, src, url, title, text, tier=tier, weight=weight, do_embed=False, last_modified=last_modified, etag=etag,) or []
                if src in wiki_sources:
                    conn.execute(
                        """
                        UPDATE wiki_todo
                        SET staged=1
                        WHERE source=? AND url=?
                        """, (src, url))

                processed += 1
                for chunk_id, chunk_text in chunks_to_embed:
                    if embed_q.full():
                        log.warning("[INGEST] embed queue FULL; waiting chunk_id=%s", chunk_id)
                    while True:
                        try:
                            embed_q.put(EmbedJob(chunk_id=chunk_id, text=chunk_text, title=title), timeout=1.0)
                            pending_embeds += 1
                            break
                        except queue.Full:
                            drain_results(max_n=100)
                            time.sleep(0.01)

                drain_results(600)
                total = processed + skipped + failed
                if total and total % embed_queue_size == 0:
                    log.info("[INGEST] processed=%d skipped=%d failed=%d doc_q=%d pending=%d embed_q=%d res_q=%d", processed, skipped, failed, doc_q.qsize(), pending_embeds, embed_q.qsize(), embed_res_q.qsize())

                if processed and processed % 650 == 0:
                    conn.commit()

            except Exception:
                failed += 1
                log.exception("[INGEST] failed src=%s url=%s", src, url)

            finally:
                doc_q.task_done()

        log.info("[INGEST] producers finished; waiting embed jobs pending=%d", pending_embeds)
        embed_q.join()
        while pending_embeds>0:
            drained=drain_results(5000)
            if drained==0:
                time.sleep(0.01)

        embed_res_q.join()
        conn.commit()

    finally:
        for _ in workers:
            embed_q.put(STOP)
        for t in workers:
            t.join()

        try:
            conn.close()
        except Exception:
            pass

    log.info("[INGEST] DONE processed=%d skipped=%d failed=%d", processed, skipped, failed,)
    if failed:
        raise RuntimeError(f"[INGEST] {failed} document or embedding failures")