import time
import requests
import logging
import random
import re
import json
import threading

from urllib.parse import urlsplit, urlunsplit, parse_qs, urljoin, urlparse
from bs4 import BeautifulSoup
from contextlib import closing
from markdownify import markdownify as md
from requests.exceptions import RequestException, Timeout, ConnectionError
from concurrent.futures import ThreadPoolExecutor, as_completed

from core.db import connect
from utils.codec import zstd_compress_text, zstd_decompress_text
from utils.crawl import SharedRateLimiter, limited_get
from utils.browser_fallback import BrowserFallback

log = logging.getLogger(__name__)

_RETRY_STATUSES = {408, 425, 429, 500, 502, 503, 504}

SKIP_EXT = (".png", ".jpg", ".jpeg", ".gif", ".webp",
            ".svg", ".pdf", ".zip", ".mp4", ".mp3",
            ".ico", ".css", ".js", ".woff", ".woff2",
            ".avi", ".mkv", ".webm")

_GAME8_BLOCK_MARKERS = ("access denied", "temporarily blocked", "too many requests", "verify you are human",
    "checking your browser",  "just a moment",  "cf-chl-",  "enable javascript and cookies")
GAME8_NOISE_SELECTORS=(
    ".p-membershipModal__backdrop",
    ".p-membershipModal__container",
    ".p-membershipModal__scrollContainer",
    ".p-membershipModal__content",
    ".c-commentItem__container--padding-sp",
    ".c-commentItem__header",
    ".c-commentItem__body",
    "a[href*='/comments']",
    "[data-track-mario-keyword*='comment']",
    "#comments",
    ".comments",
    ".comment-list",
    ".comment-thread",
    ".reply",
    ".replies",
    ".discussion",
    ".message-board",
    "img[src^='data:image']",
    "dialog",
    "aside",
)
GAME8_DISCOVERY_PATHS={
    "/games/Genshin-Impact",
    "/games/Genshin-Impact/archives",
}

class CloudflareChallengeError(RuntimeError):
    pass

def is_cloudflare_challenge(response) -> bool:
    cf_mitigated=(response.headers.get("cf-mitigated") or "").lower()

    if cf_mitigated=="challenge":
        return True

    content_type=(response.headers.get("content-type") or "").lower()
    server=(response.headers.get("server") or "").lower()

    if "text/html" not in content_type:
        return False

    body=(response.text or "")[:20000].lower()
    return ("cloudflare" in server and "just a moment" in body and "challenges.cloudflare.com" in body)

def is_game8_discovery_url(url:str) -> bool:
    path = urlparse(url).path.rstrip("/")
    return path in GAME8_DISCOVERY_PATHS

def is_game8_article(url:str) -> bool:
    path = urlparse(url).path.rstrip("/")
    return bool(re.fullmatch(r"/games/Genshin-Impact/archives/\d+", path))

def is_allowed_game8_url(url:str)->bool:
    return is_game8_discovery_url(url) or is_game8_article(url)

def allow_lang(url: str, allowed_lang: str = "EN") -> bool:
    qs = parse_qs(urlsplit(url).query)
    langs = qs.get("lang")
    if not langs:
        return True
    return langs[0].upper() == allowed_lang.upper()

def drop_game8_noise(root) -> None:
    for selector in GAME8_NOISE_SELECTORS:
        for node in list(root.select(selector)):
            node.decompose()

    membership_markers = ("what can you do as a free member", "create your free account today", "article watchlist", "game bookmarks", "cross-device sync", "premium articles", "site interface", "game tools")

    for node in list(root.find_all(["section", "aside", "dialog"])):
        node_text = node.get_text(" ", strip=True).casefold()
        if len(node_text) > 12_000:
            continue

        hits = sum(marker in node_text for marker in membership_markers)

        if hits >= 2:
            node.decompose()

def find_game8_article_root(soup:BeautifulSoup):
    canonical=soup.select_one(".archive-style-wrapper")
    if canonical is not None:
        text=canonical.get_text(" ",strip=True)
        if len(text) >= 800:
            return canonical

    selectors=(
        ".p-archiveContent__main",
        ".p-archiveContent__container",
        ".p-archiveBody__main",
    )
    reject_markers = ("membership", "modal", "login", "signup", "register", "premium", "comment")
    candidates=[]

    for selector in selectors:
        for candidate in soup.select(selector):
            classes=" ".join(candidate.get("class", [])).casefold()
            node_id=str(candidate.get("id") or "").casefold()
            identity=f"{classes} {node_id}"
            if any(marker in identity for marker in reject_markers):
                continue

            text=candidate.get_text(" ",strip=True)
            if len(text)<800:
                continue

            headings=candidate.find_all(["h1","h2","h3"])
            score=len(text)+(len(headings)*400)
            if candidate.find("h1"):
                score+=1200
            candidates.append((score,candidate))

    if not candidates:
        return None

    candidates.sort(key=lambda item:item[0],reverse=True)
    return candidates[0][1]

def is_low_value_game8_text(text: str) -> bool:
    normalized = " ".join((text or "").split())
    lowered = normalized.lower()
    if len(normalized) < 800:
        return True

    bad_phrases = (
        "what can you do as a free member",
        "create your free account today",
        "article watchlist",
        "game bookmarks",
        "cross-device sync",
        "comment rating",
        "premium articles",
        "site interface",
        "game tools",
        "interactive map pins",
        "build planner",
        "stat calculator",
        "diagnostic tool",
        "weapon/armor wishlist",
    )

    bad_hits = sum(phrase in lowered for phrase in bad_phrases)

    if bad_hits >= 3:
        return True

    if "what can you do as a free member" in lowered:
        return True

    if "create your free account today" in lowered and "article watchlist" in lowered:
        return True

    return False

def drop_honey_comment(soup: BeautifulSoup) -> None:
    selectors = [
        "#comment_page",
        "#comment_page_nav1",
        ".comments",
        ".commentlist",
        ".comment-respond",
        "li.comment",
        "ol.commentlist",
        "a[href*='#comment-']",
        "a[href*='replytocom=']",
    ]
    for sel in selectors:
        for node in soup.select(sel):
            node.decompose()

def normalize_url(u: str) -> str:
    parts = urlsplit(u)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))

def sleep_backoff(attempt: int, base: float = 1.0, cap: float = 60.0) -> None:
    delay = min(cap, base * (2 ** attempt))
    delay *= (0.7 + random.random() * 0.6)
    time.sleep(delay)

def normalized_host(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host

def same_site(url: str, base_url: str) -> bool:
    return (normalized_host(url) == normalized_host(base_url))

def is_game8_url(url: str) -> bool:
    return (normalized_host(url) == "game8.co")

def soup_text_fallback(node) -> str:
    try:
        txt = node.get_text("\n", strip=True)
    except Exception:
        txt = str(node)

    lines = [l.strip() for l in (txt or "").splitlines()]
    lines = [l for l in lines if l]
    return "\n".join(lines)

def extract_links(html: str, base: str):
    soup = BeautifulSoup(html, "lxml")
    for a in soup.select("a[href]"):
        href = a.get("href")
        if not href:
            continue
        u = urljoin(base, href)
        parts = urlsplit(u)
        if parts.scheme not in ("http", "https"):
            continue
        u = normalize_url(u)
        yield u

def html_to_text(html: str, url: str | None = None) -> str:
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    host = (urlparse(url).netloc.lower() if url else "")

    if "game8.co" in host:
        main = find_game8_article_root(soup)

        if main is None:
            log.warning("[GAME8] article root not found url=%s", url)
            return ""
        before_noise = main.get_text(" ", strip=True)
        log.info("[GAME8] article root before cleanup url=%s chars=%d tag=%s class=%s", url, len(before_noise), main.name, main.get("class"))
        drop_game8_noise(main)
        main_preview = main.get_text(" ", strip=True)
        log.info("[GAME8] article root after cleanup url=%s chars=%d", url, len(main_preview))
        if is_low_value_game8_text(main_preview):
            log.warning("[GAME8] rejected low-value article root url=%s chars=%d", url, len(main_preview))
            return ""

    else:
        for tag in soup(["header", "footer", "nav", "aside"]):
            tag.decompose()

        if "honeyhunterworld.com" in host:
            drop_honey_comment(soup)

        main = (
            soup.select_one("main")
            or soup.select_one("article")
            or soup.select_one("#content")
            or soup.select_one(".mw-parser-output")
            or soup.body
            or soup
        )

    try:
        text = md(str(main))

    except RecursionError:
        log.warning("[HTML] markdownify recursion error; using text fallback")
        text = soup_text_fallback(main)

    except Exception as exc:
        log.warning("[HTML] markdownify failed type=%s; using text fallback", type(exc).__name__)
        text = soup_text_fallback(main)

    text = text.strip()

    if "game8.co" in host:
        if is_low_value_game8_text(text):
            log.warning("[GAME8] rejected extraction url=%s chars=%d", url, len(text))
            return ""

        log.info("[GAME8] extraction accepted url=%s chars=%d", url, len(text))

    return text

def game8_response_problem(response:requests.Response,html:str) -> str | None:
    if len(response.content)<1500:
        return f"undersized response body: {len(response.content)} bytes"
    lowered=html[:100_000].casefold()
    marker=next((marker for marker in _GAME8_BLOCK_MARKERS if marker in lowered),None)
    if marker:
        return f"blocking or challenge page: {marker!r}"
    return None

def crawl_site(base_url: str, seeds: list[str], deny_url, allow_url=None, rate_limit_s: float = 1.0, max_pages: int | None = 2000, allowed_langs: str = "EN", workers: int = 5, request_semaphore=None, browser_fallback: BrowserFallback | None = None, *, db_path, source: str, plan: dict):
    if max_pages is not None and max_pages < 1:
        raise ValueError("max_pages must be positive or null")

    workers = max(1, int(workers))
    game8_source=is_game8_url(base_url)
    request_delay_s=max(rate_limit_s, 1.5) if game8_source else max(0.0, rate_limit_s)
    max_retries=4 if game8_source else 10
    rate_limiter=SharedRateLimiter(request_delay_s)
    thread_local=threading.local()
    browser_mode=threading.Event()
    clearance_coordinator_lock = threading.Lock()
    clearance_complete = threading.Event()
    submitted=0

    def get_session() -> requests.Session:
        session=getattr(thread_local,"session",None)
        if session is None:
            session=requests.Session()
            session.headers.update({
                "User-Agent":"Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0 Safari/537.36",
                "Accept":"text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language":"en-US,en;q=0.9",
                "Cache-Control":"no-cache",
                "Pragma":"no-cache",
            })
            thread_local.session=session
        return session

    def fetch_one(requested_url: str):
        session=get_session()
        if browser_mode.is_set():
            if browser_fallback is None:
                return None, "browser mode enabled without BrowserFallback"

            try:
                response=browser_fallback.get_response(requested_url)
                return response,None
            except Exception as exc:
                return None, f"BrowserFallback: {type(exc).__name__}: {exc}"
            
        for attempt in range(max_retries+1):
            try:
                if game8_source:
                    time.sleep(random.uniform(0.05,0.25))
                response=limited_get(session,requested_url,timeout=(15,60),allow_redirects=True,semaphore=request_semaphore,rate_limiter=rate_limiter)
            except (Timeout, ConnectionError, RequestException) as exc:
                if attempt >= max_retries:
                    return None, f"{type(exc).__name__}: {exc}"
                log.warning("[HTML] Retrying url=%s attempt=%d/%d reason=%s",requested_url,attempt+1,max_retries,exc)
                sleep_backoff(attempt, base=2.0, cap=90.0)
                continue

            if is_cloudflare_challenge(response):
                log.warning("[HTML] Cloudflare challenge status=%d url=%s cf_ray=%s", response.status_code, requested_url, response.headers.get("cf-ray"))

                if browser_fallback is None:
                    return None, (f"Cloudflare challenge HTTP {response.status_code}; browser fallback unavailable")

                if not browser_mode.is_set() and not clearance_complete.is_set():
                    am_coordinator = False
                    with clearance_coordinator_lock:
                        if not browser_mode.is_set() and not clearance_complete.is_set():
                            am_coordinator = True

                    if am_coordinator:
                        cleared = browser_fallback.wait_for_manual_clearance(requested_url)
                        if not cleared:
                            return None, "Cloudflare challenge was not cleared"
                        browser_mode.set()
                        clearance_complete.set()
                        log.warning("[HTML] source switched to browser mode base=%s", base_url)
                    else:
                        if not clearance_complete.wait(timeout=300):
                            return None, "Cloudflare challenge clearance timed out"

                try:
                    response = browser_fallback.get_response(requested_url)
                    return response, None
                except Exception as exc:
                    return None, (f"BrowserFallback: {type(exc).__name__}: {exc}")

            if game8_source and response.status_code==403:
                return response,"HTTP 403 blocked"

            if response.status_code in _RETRY_STATUSES:
                if attempt>=max_retries:
                    return None, (f"HTTP {response.status_code} after {max_retries} retries")

                retry_after=response.headers.get("Retry-After")
                log.warning("[HTML] Retrying url=%s attempt=%d/%d reason=HTTP %d", requested_url, attempt+1, max_retries, response.status_code)

                if retry_after and retry_after.isdigit():
                    time.sleep(min(int(retry_after),120))
                else:
                    sleep_backoff(attempt,base=2.0,cap=90.0)

                continue

            if game8_source and response.status_code<400:
                problem=game8_response_problem(response, response.text)
                if problem:
                    if attempt>=max_retries:
                        return None, (f"{problem} after {max_retries} retries")

                    log.warning("[HTML] Retrying url=%s attempt=%d/%d reason=%s", requested_url, attempt+1, max_retries, problem)
                    sleep_backoff(attempt,base=2.0,cap=90.0)
                    continue

            return response,None

        return None,"retry loop exhausted"

    def allowed(url: str) -> bool:
        return (
            urlsplit(url).scheme in ("http", "https")
            and same_site(url, base_url)
            and not (deny_url and deny_url.search(url))
            and (not allow_url or allow_url.search(url) or (game8_source and is_game8_discovery_url(url)))
            and allow_lang(url, allowed_langs)
            and not urlsplit(url).path.lower().endswith(SKIP_EXT))
        
    def enqueue(urls) -> None:
        db.executemany(
            """
            INSERT OR IGNORE INTO html_queue(source, url)
            VALUES (?, ?)
            """,
            ((source, url) for url in urls if allowed(url)),
        )

    def save(url: str, state: str, error: str | None = None, links=(), item=None,) -> None:
        payload = (zstd_compress_text(json.dumps(item, ensure_ascii=False)) if item is not None else None)

        with db:
            db.execute("BEGIN IMMEDIATE")
            enqueue(links)
            db.execute(
                """
                UPDATE html_queue
                SET state=?, error=?, payload=?
                WHERE source=? AND url=?
                """,
                (state, error, payload, source, url),
            )

    with closing(connect(str(db_path))) as db:
        with db:
            db.execute("BEGIN IMMEDIATE")
            unfinished = db.execute(
                """
                SELECT 1
                FROM html_queue
                WHERE source=?
                AND state IN ('pending', 'retry', 'ready')
                LIMIT 1
                """,
                (source,)).fetchone()

            if not unfinished:
                log.info("[HTML] Starting fresh crawl source=%s", source,)
                db.execute("DELETE FROM html_queue WHERE source=?", (source,))
            else:
                log.info("[HTML] Resuming previous crawl source=%s", source,)

            db.execute(
                """
                UPDATE html_queue
                SET state='pending'
                WHERE source=? AND state='retry'
                """, (source,))
            enqueue(normalize_url(u) for u in seeds)

        # Replay previously downloaded documents.
        last = 0

        while True:
            row = db.execute(
                """
                SELECT rowid, url, payload
                FROM html_queue
                WHERE source=?
                AND state='ready'
                AND rowid>?
                ORDER BY rowid
                LIMIT 1
                """, (source, last)).fetchone()

            if row is None:
                break

            last, url, payload = row
            item = tuple(json.loads(zstd_decompress_text(payload)))
            if not allowed(url) or not allowed(item[0]):
                save(url, "done", "filtered during replay")
                continue

            yield item

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="crawl",) as pool:
            while max_pages is None or submitted < max_pages:
                n = (workers if max_pages is None else min(workers, max_pages - submitted))
                rows = db.execute(
                    """
                    SELECT url, failures
                    FROM html_queue
                    WHERE source=? AND state='pending'
                    ORDER BY failures, rowid
                    LIMIT ?
                    """,
                    (source, n)).fetchall()

                if not rows:
                    break

                pending = {}
                for url, failures in rows:
                    if not allowed(url):
                        save(url, "done", "filtered")
                        continue

                    future = pool.submit(fetch_one, url)
                    pending[future] = (url, failures)
                    submitted += 1

                for future in as_completed(pending):
                    url, failures = pending[future]
                    response, error = future.result()
                    status = (response.status_code if response is not None else 0)
                    if (response is None or status >= 400 or is_cloudflare_challenge(response)):
                        reason = error or f"HTTP {status} or challenge"
                        state = ("failed" if failures >= 2 or status in (404, 410) else "retry")
                        db.execute(
                            """
                            UPDATE html_queue
                            SET state=?,
                                failures=failures+1,
                                error=?
                            WHERE source=? AND url=?
                            """,(state, reason, source, url))

                        log.warning("[HTML] %s url=%s reason=%s", state, url, reason,)
                        continue

                    final_url = normalize_url(response.url)
                    mime = response.headers.get("Content-Type", "").lower()

                    if not allowed(final_url) or not ("text/html" in mime or "application/xhtml+xml" in mime):
                        save(url, "done", "filtered response")
                        continue

                    html = response.text
                    links = [u for u in extract_links(html, final_url) if not game8_source or is_game8_article(u)]
                    # Game8 discovery pages provide article links.
                    if game8_source and not is_game8_article(final_url):
                        save(url, "done", links=links)
                        continue

                    text = html_to_text(html, final_url)
                    if not text.strip():
                        save(url, "failed", "empty or rejected extraction", links,)
                        continue

                    tag = BeautifulSoup(html, "lxml").title
                    title = (tag.get_text(strip=True) if tag else final_url)
                    item = (final_url, title, text, response.headers.get("Last-Modified"), response.headers.get("ETag"))
                    save(url, "ready", links=links, item=item,)
                    yield item

        plan["html"] = True
        counts = dict(
            db.execute(
                """
                SELECT state, COUNT(*)
                FROM html_queue
                WHERE source=?
                GROUP BY state
                """,
                (source,)))

        log.info("[HTML] source=%s submitted=%d states=%s", source, submitted, counts,)

def crawl_with_browser(*args, browser_fallback=None, **kwargs):
    try:
        yield from crawl_site(*args, browser_fallback=browser_fallback, **kwargs)
    finally:
        if browser_fallback is not None:
            browser_fallback.close()