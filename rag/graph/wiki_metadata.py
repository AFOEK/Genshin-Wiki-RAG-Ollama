from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time

from bs4 import BeautifulSoup

from adapters.wiki import get_json_with_retry, make_fandom_session
from utils.crawl import SharedRateLimiter
from .utils_graph import entity_key

log = logging.getLogger(__name__)

INFOBOX_RELATIONS = {
    "element": "USES_ELEMENT",
    "weapon": "USES_WEAPON_TYPE",
    "weapon_type": "USES_WEAPON_TYPE",
    "affiliation": "AFFILIATED_WITH",
    "affiliations": "AFFILIATED_WITH",
    "title": "HAS_TITLE",
    "titles": "HAS_TITLE",
    "moon_wheel": "HAS_POWER_SOURCE",
    "stellar_linchpin": "HAS_POWER_SOURCE",
    "release_version": "INTRODUCED_IN",
}

def wiki_request(session, api: str, params: dict, rate_limiter, request_semaphore=None) -> dict:
    data = get_json_with_retry(
        session,
        api,
        params={
            **params,
            "format": "json",
            "formatversion": 2,
        },
        timeout=60,
        max_retries=3,
        rate_limiter=rate_limiter,
        request_semaphore=request_semaphore,
    )

    if not data:
        raise RuntimeError("[WIKI_META] Empty API response")

    if "error" in data:
        raise RuntimeError(f"[WIKI_META] API error: {data['error']}")

    return data

def fetch_page_metadata(session, api: str, title: str, rate_limiter, request_semaphore=None) -> dict:
    params = {
        "action": "query",
        "titles": title,
        "redirects": 1,
        "prop": "info|redirects",
        "rdnamespace": 0,
        "rdprop": "title|fragment",
        "rdlimit": "max",
    }

    redirects = {}
    revision_id = None
    page_id = None
    canonical_title = None
    seen = set()

    while True:
        data = wiki_request(session, api, params, rate_limiter, request_semaphore,)
        pages = data["query"]["pages"]
        if len(pages) != 1:
            raise RuntimeError(f"Unexpected page count for {title}")

        page = pages[0]
        if "missing" in page or "invalid" in page:
            raise RuntimeError(f"Missing Wiki page: {title}")

        if (revision_id is not None and revision_id != page["lastrevid"]):
            raise RuntimeError(f"Page changed during collection: {title}")

        revision_id = int(page["lastrevid"])
        page_id = int(page["pageid"])
        canonical_title = page["title"]

        for redirect in page.get("redirects", []):
            name = redirect["title"].strip()
            fragment = redirect.get("fragment", "")
            redirects[(name, fragment)] = {
                "name": name,
                "fragment": fragment,
            }

        cont = data.get("continue")
        if not cont:
            break

        marker = json.dumps(cont, sort_keys=True)
        if marker in seen:
            raise RuntimeError(f"Repeated redirect continuation: {title}")

        seen.add(marker)
        params.update(cont)

    return {
        "page_id": page_id,
        "title": canonical_title,
        "revision_id": revision_id,
        "redirects": [redirects[key] for key in sorted(redirects)],
    }

def fetch_revision_html(session, api: str, revision_id: int, rate_limiter, request_semaphore=None) -> str:
    data = wiki_request(
        session,
        api,
        {
            "action": "parse",
            "oldid": revision_id,
            "prop": "text",
            "disabletoc": 1,
            "disablelimitreport": 1,
        },
        rate_limiter,
        request_semaphore,
    )
    html = data["parse"]["text"]
    if not isinstance(html, str) or not html.strip():
        raise RuntimeError(f"Invalid revision HTML: {revision_id}")

    return html

def extract_infobox(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    fields = []

    for box in soup.select("aside.portable-infobox"):
        for node in box.select(".pi-data[data-source]"):
            field = node.get("data-source", "").strip()
            value = node.select_one(".pi-data-value")
            label = node.select_one(".pi-data-label")

            if not field or value is None:
                continue

            for tag in value.select("sup, script, style, .reference, .mw-editsection"):
                tag.decompose()

            text = " ".join(value.stripped_strings)
            if not text:
                continue

            links = []
            for link in value.select("a[title]"):
                name = link["title"].strip()
                if name and name not in links:
                    links.append(name)

            fields.append({
                "field": field,
                "label": (label.get_text(" ", strip=True) if label else field),
                "value": text,
                "links": links,
            })

    return fields

def ensure_wiki_metadata_tables(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS wiki_metadata (
            source TEXT NOT NULL,
            page_id INTEGER NOT NULL,
            title TEXT NOT NULL,
            revision_id INTEGER NOT NULL,
            snapshot_hash TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            checked_at INTEGER NOT NULL,

            PRIMARY KEY(source, page_id)
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS wiki_metadata_history (
            source TEXT NOT NULL,
            page_id INTEGER NOT NULL,
            revision_id INTEGER NOT NULL,
            snapshot_hash TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            observed_at INTEGER NOT NULL,

            PRIMARY KEY(
                source,
                page_id,
                revision_id,
                snapshot_hash
            )
        )
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_wiki_metadata_title
        ON wiki_metadata(source, title)
    """)

def save_metadata_snapshot(conn: sqlite3.Connection, source: str, metadata: dict) -> str:
    raw = json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":"),)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    now = int(time.time())
    if conn.in_transaction:
        raise RuntimeError("Metadata snapshot requires an idle connection")

    with conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("""
            INSERT OR IGNORE INTO wiki_metadata_history(
                source,
                page_id,
                revision_id,
                snapshot_hash,
                metadata_json,
                observed_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (source, metadata["page_id"], metadata["revision_id"], digest, raw, now,))

        conn.execute("""
            INSERT INTO wiki_metadata(
                source,
                page_id,
                title,
                revision_id,
                snapshot_hash,
                metadata_json,
                checked_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)

            ON CONFLICT(source, page_id)
            DO UPDATE SET
                title=excluded.title,
                revision_id=excluded.revision_id,
                snapshot_hash=excluded.snapshot_hash,
                metadata_json=excluded.metadata_json,
                checked_at=excluded.checked_at
        """, (source, metadata["page_id"], metadata["title"], metadata["revision_id"], digest, raw, now,))

    return digest

def publish_metadata(client, source: str, metadata: dict, digest: str) -> None:
    page_key = f"{source}:{metadata['page_id']}"
    snapshot_key = (f"{page_key}:{metadata['revision_id']}:{digest}")
    fields = []
    for item in metadata["infobox"]:
        field = item["field"].lower().replace(" ", "_")
        fields.append({
            **item,
            "candidate_relation": INFOBOX_RELATIONS.get(field, ""),
        })

    client.query("""
        MERGE (p:WikiPage {key:$page_key})
        SET p.title=$title,
            p.source=$source,
            p.page_id=$page_id,
            p.entity_key=$entity_key

        MERGE (s:WikiSnapshot {key:$snapshot_key})
        ON CREATE SET
            s.revision_id=$revision_id,
            s.snapshot_hash=$digest,
            s.observed_at=datetime()

        MERGE (p)-[:HAS_SNAPSHOT]->(s)

        WITH p,s

        CALL (p) {
            MATCH (p)-[r:CURRENT_SNAPSHOT]->()
            DELETE r
        }

        MERGE (p)-[:CURRENT_SNAPSHOT]->(s)

        WITH p,s

        CALL (s) {
            UNWIND $redirects AS item

            MERGE (r:WikiRedirect {
                snapshot_key:s.key,
                name:item.name,
                fragment:item.fragment
            })

            MERGE (s)-[:HAS_REDIRECT]->(r)
        }

        CALL (s) {
            UNWIND $fields AS item

            MERGE (f:InfoboxField {
                snapshot_key:s.key,
                field:item.field,
                value:item.value
            })

            SET f.label=item.label,
                f.links=item.links,
                f.candidate_relation=item.candidate_relation

            MERGE (s)-[:HAS_FIELD]->(f)
        }

        WITH p
        MATCH (e:Entity {key:$entity_key})
        MERGE (p)-[:DESCRIBES]->(e)
    """,
        page_key=page_key,
        snapshot_key=snapshot_key,
        title=metadata["title"],
        source=source,
        page_id=metadata["page_id"],
        entity_key=entity_key(metadata["title"]),
        revision_id=metadata["revision_id"],
        digest=digest,
        redirects=metadata["redirects"],
        fields=fields,
    )

def sync_wiki_metadata(cfg: dict, conn: sqlite3.Connection, client) -> None:
    ncfg = cfg.get("neo4j", {}) or {}
    opts = ncfg.get("wiki_metadata", {}) or {}
    if not opts.get("enabled", False):
        return

    source_cfg = next((item for item in cfg.get("sources", []) if item.get("name") == "genshin_wiki"), None,)
    if source_cfg is None:
        raise RuntimeError("genshin_wiki source missing")

    api = source_cfg["api"]
    source = source_cfg["name"]
    ttl = float(opts.get("ttl_hours", 168)) * 3600
    limit = opts.get("limit", 10)
    limit = int(limit) if limit is not None else None
    if ttl < 0 or (limit is not None and limit < 1):
        raise ValueError("Invalid Wiki metadata configuration")

    ensure_wiki_metadata_tables(conn)
    limiter = SharedRateLimiter(float(source_cfg.get("rate_limit_s", 2.0)))
    titles = opts.get("titles", [])
    if not titles:
        raise ValueError("Configure wiki_metadata.titles for the initial run")

    checked = 0
    cached = 0
    failures = 0

    with make_fandom_session() as session:
        for title in dict.fromkeys(titles):
            row = conn.execute("""
                SELECT
                    revision_id,
                    metadata_json,
                    checked_at,
                    snapshot_hash
                FROM wiki_metadata
                WHERE source=? AND title=?
            """, (source, title)).fetchone()

            if row and time.time() - row[2] < ttl:
                publish_metadata(client, source, json.loads(row[1]), row[3],)
                cached += 1
                continue

            if limit is not None and checked >= limit:
                continue

            checked += 1

            try:
                metadata = fetch_page_metadata(session, api, title, limiter,)
                if row and row[0] == metadata["revision_id"]:
                    previous = json.loads(row[1])
                    metadata["infobox"] = previous["infobox"]
                else:
                    html = fetch_revision_html(session, api, metadata["revision_id"], limiter,)
                    metadata["infobox"] = extract_infobox(html)
                    if not metadata["infobox"]:
                        raise RuntimeError(f"No infobox extracted for {title}")

                digest = save_metadata_snapshot(conn, source, metadata,)
                publish_metadata(client, source, metadata, digest,)
                log.info("[WIKI_META] title=%s revision=%d redirects=%d fields=%d", metadata["title"], metadata["revision_id"], len(metadata["redirects"]), len(metadata["infobox"]),)

            except Exception:
                failures += 1
                log.exception("[WIKI_META] Failed title=%s", title,)

    log.info("[WIKI_META] checked=%d cached=%d failures=%d", checked, cached, failures,)

    if failures and opts.get("strict", False):
        raise RuntimeError(f"Wiki metadata failed for {failures} pages")