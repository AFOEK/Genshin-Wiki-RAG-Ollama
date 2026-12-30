import sqlite3
import logging
from pathlib import Path
from contextlib import closing

log = logging.getLogger(__name__)

SCHEMA = """
PRAGMA foreign_keys=ON;
PRAGMA journal_mode=WAL;
PRAGMA wal_autocheckpoint=2000;
PRAGMA synchronous=NORMAL;
PRAGMA busy_timeout=100000;
PRAGMA temp_store=MEMORY;
PRAGMA cache_size=-50000;
PRAGMA mmap_size=1500000000;

CREATE TABLE IF NOT EXISTS docs (
    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT,
    url TEXT UNIQUE,
    title TEXT,
    tier TEXT DEFAULT 'primary',
    weight REAL DEFAULT 1.0,
    status INTEGER DEFAULT 1,
    fetched_at TEXT,
    raw_hash TEXT,
    norm_hash TEXT,

    last_modified TEXT,
    etag TEXT,

    version_label TEXT,
    version_ord INTEGER,
    published_at TEXT,

    raw_zst BLOB,
    raw_len INTEGER,
    raw_zst_len INTEGER
);

CREATE TABLE IF NOT EXISTS crawl_state (
    source TEXT PRIMARY KEY,
    completed TEXT,
    pending TEXT
);

CREATE TABLE IF NOT EXISTS wiki_todo (
    source TEXT NOT NULL,
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    staged INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(source, url)
);

CREATE TABLE IF NOT EXISTS html_queue (
    source TEXT NOT NULL,
    url TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending',
    failures INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    payload BLOB,
    PRIMARY KEY (source, url)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL,
    chunk_index INTEGER,
    text TEXT,

    text_zst BLOB,
    text_len INTEGER,
    text_zst_len INTEGER,

    chunk_hash TEXT,
    is_active INTEGER DEFAULT 1,
    UNIQUE(doc_id, chunk_index),

    FOREIGN KEY (doc_id) REFERENCES docs(doc_id)
        ON DELETE CASCADE
        ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id INTEGER PRIMARY KEY,
    dims INTEGER,
    vector BLOB,

    FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id)
        ON DELETE CASCADE
        ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS fts_dirty_docs (
        doc_id INTEGER PRIMARY KEY,
        reason TEXT,
        marked_at TEXT DEFAULT CURRENT_TIMESTAMP
    );

CREATE TABLE IF NOT EXISTS chunk_parents (
        parent_id INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id INTEGER NOT NULL,
        parent_index INTEGER NOT NULL,
        start_chunk_index INTEGER NOT NULL,
        end_chunk_index INTEGER NOT NULL,
        is_active INTEGER DEFAULT 1,
        UNIQUE(doc_id, parent_index),

        FOREIGN KEY (doc_id) REFERENCES docs(doc_id)
            ON DELETE CASCADE
            ON UPDATE CASCADE
    );

CREATE TABLE IF NOT EXISTS chunk_parent_map (
    chunk_id INTEGER PRIMARY KEY,
    parent_id INTEGER NOT NULL,

    FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id)
        ON DELETE CASCADE
        ON UPDATE CASCADE,

    FOREIGN KEY (parent_id) REFERENCES chunk_parents(parent_id)
        ON DELETE CASCADE
        ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS parent_dirty_docs (
    doc_id INTEGER PRIMARY KEY,
    reason TEXT,
    marked_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS splade_dirty_docs (
    doc_id INTEGER PRIMARY KEY,
    reason TEXT,
    marked_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS embedding_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pipeline_meta (
    namespace TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY(namespace, key)
);

CREATE TABLE IF NOT EXISTS gliner_cache (
    cache_key TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    candidate_key TEXT NOT NULL,
    suggestions TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS npmi_windows (
    chunk_id INTEGER PRIMARY KEY,
    body TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS npmi_counts (
    a TEXT,
    b TEXT,
    n INTEGER NOT NULL CHECK(n >= 0),
    PRIMARY KEY(a, b)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS wiki_metadata (
    source TEXT NOT NULL,
    page_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    revision_id INTEGER NOT NULL,
    snapshot_hash TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    checked_at INTEGER NOT NULL,

    PRIMARY KEY(source, page_id)
);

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
);

CREATE INDEX IF NOT EXISTS idx_docs_source ON docs(source);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_docs_source_raw_hash ON docs(source, raw_hash);
CREATE INDEX IF NOT EXISTS idx_docs_last_modified ON docs(last_modified);
CREATE INDEX IF NOT EXISTS idx_docs_etag ON docs(etag);
CREATE INDEX IF NOT EXISTS idx_docs_status ON docs(status);
CREATE INDEX IF NOT EXISTS idx_chunk_parents_doc ON chunk_parents(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunk_parent_map_parent ON chunk_parent_map(parent_id);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_active_parent ON chunks(doc_id, is_active, chunk_index);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_active ON chunks(doc_id, is_active);
CREATE INDEX IF NOT EXISTS idx_fts_dirty_marked ON fts_dirty_docs(marked_at, doc_id);
CREATE INDEX IF NOT EXISTS idx_parent_dirty_marked ON parent_dirty_docs(marked_at, doc_id);
CREATE INDEX IF NOT EXISTS idx_splade_dirty_marked ON splade_dirty_docs(marked_at, doc_id);
CREATE INDEX IF NOT EXISTS idx_docs_version_ord ON docs(version_ord);
CREATE INDEX IF NOT EXISTS idx_docs_source_version_ord ON docs(source, version_ord);
CREATE INDEX IF NOT EXISTS idx_docs_published_at ON docs(published_at);
CREATE INDEX IF NOT EXISTS idx_npmi_counts_b ON npmi_counts(b);
CREATE INDEX IF NOT EXISTS idx_npmi_counts_n ON npmi_counts(n);
CREATE INDEX IF NOT EXISTS idx_wiki_metadata_title ON wiki_metadata(source, title);
CREATE INDEX IF NOT EXISTS idx_wiki_metadata_checked ON wiki_metadata(source, checked_at);
CREATE INDEX IF NOT EXISTS idx_wiki_history_observed ON wiki_metadata_history(source, page_id, observed_at);
CREATE INDEX IF NOT EXISTS html_queue_next ON html_queue(source, state, failures);
CREATE INDEX IF NOT EXISTS html_queue_replay ON html_queue(source, state);

CREATE VIEW IF NOT EXISTS v_docs_by_source AS
SELECT
    source,
    COUNT(*) AS doc_count
FROM docs
GROUP BY source;

CREATE VIEW IF NOT EXISTS v_active_chunks_by_source AS
SELECT
    d.source,
    COUNT(*) AS active_chunk_count
FROM chunks c
JOIN docs d ON d.doc_id = c.doc_id
WHERE c.is_active = 1
GROUP BY d.source;

CREATE VIEW IF NOT EXISTS v_embeddings_by_source AS
SELECT
    d.source,
    COUNT(*) AS embedded_active_chunk_count
FROM chunks c
JOIN docs d ON d.doc_id = c.doc_id
JOIN embeddings e ON e.chunk_id = c.chunk_id
WHERE c.is_active = 1
GROUP BY d.source;

CREATE VIEW IF NOT EXISTS v_missing_embeddings_by_source AS
SELECT
    d.source,
    COUNT(*) AS missing_embedding_count
FROM chunks c
JOIN docs d ON d.doc_id = c.doc_id
LEFT JOIN embeddings e ON e.chunk_id = c.chunk_id
WHERE c.is_active = 1
  AND e.chunk_id IS NULL
GROUP BY d.source;

CREATE VIEW IF NOT EXISTS v_source_summary AS
SELECT
    d.source,
    COUNT(DISTINCT d.doc_id) AS doc_count,
    COUNT(DISTINCT CASE WHEN c.is_active = 1 THEN c.chunk_id END) AS active_chunk_count,
    COUNT(DISTINCT CASE WHEN c.is_active = 1 AND e.chunk_id IS NOT NULL THEN c.chunk_id END) AS embedded_active_chunk_count,
    COUNT(DISTINCT CASE WHEN c.is_active = 1 AND e.chunk_id IS NULL THEN c.chunk_id END) AS missing_embedding_count,
    COUNT(DISTINCT CASE
    WHEN COALESCE(d.status, 1) = 1
     AND NOT EXISTS (
        SELECT 1
        FROM chunks c2
        WHERE c2.doc_id = d.doc_id
        AND c2.is_active = 1
        )
        THEN d.doc_id
    END) AS docs_with_no_active_chunks
FROM docs d
LEFT JOIN chunks c ON c.doc_id = d.doc_id
LEFT JOIN embeddings e ON e.chunk_id = c.chunk_id
GROUP BY d.source;

CREATE VIEW IF NOT EXISTS v_docs_with_missing_embeddings AS
SELECT
    d.source,
    d.doc_id,
    d.title,
    d.url,
    COUNT(c.chunk_id) AS missing_embedding_chunks
FROM docs d
JOIN chunks c ON c.doc_id = d.doc_id
LEFT JOIN embeddings e ON e.chunk_id = c.chunk_id
WHERE c.is_active = 1
  AND e.chunk_id IS NULL
GROUP BY d.source, d.doc_id, d.title, d.url;

CREATE VIEW IF NOT EXISTS v_docs_with_no_active_chunks AS
SELECT
    d.source,
    d.doc_id,
    d.title,
    d.url,
    0 AS active_chunk_count
FROM docs d
LEFT JOIN chunks c
    ON c.doc_id = d.doc_id
   AND c.is_active = 1
WHERE c.chunk_id IS NULL
  AND COALESCE(d.status, 1) = 1;

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    doc_id UNINDEXED,
    source UNINDEXED,
    title,
    text,
    tokenize='unicode61'
);

-- BEGIN CONNECTION TEMP TABLES

CREATE TEMP TABLE IF NOT EXISTS npmi_incoming (
    chunk_id INTEGER PRIMARY KEY,
    body TEXT NOT NULL
);

CREATE TEMP TABLE IF NOT EXISTS temp_fts_dirty_docs (
    doc_id INTEGER PRIMARY KEY
);

CREATE TEMP TABLE IF NOT EXISTS temp_parent_doc_chunks (
    chunk_id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL,
    chunk_index INTEGER,
    parent_index INTEGER
);

CREATE TEMP TABLE IF NOT EXISTS temp_parent_active (
    chunk_id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL,
    chunk_index INTEGER,
    parent_index INTEGER
);
"""

_TEMP_MARKER = "-- BEGIN CONNECTION TEMP TABLES"

if SCHEMA.count(_TEMP_MARKER) != 1:
    raise RuntimeError("Invalid SQLite temporary schema marker")

_TEMP_SQL = SCHEMA.split(_TEMP_MARKER, 1)[1]

def connect_splade_cache(path: str | Path) -> sqlite3.Connection:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(p), timeout=120.0)
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS vectors (
                id INTEGER PRIMARY KEY,
                sig TEXT,
                cols BLOB,
                vals BLOB
            );

            CREATE TEMP TABLE IF NOT EXISTS active (
                id INTEGER PRIMARY KEY
            );
        """)
        return conn

    except Exception:
        conn.close()
        raise

def read_only_connect(path: str) -> sqlite3.Connection:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    log.info(f"[DB] Read-only sqlite db connected at {p}")
    return conn

def ensure_db(path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(str(p), timeout=120.0, isolation_level=None,)) as conn:
        conn.row_factory = sqlite3.Row
        log.info("[DB] Ensuring SQLite schema at %s", p)
        try:
            conn.executescript(SCHEMA)
            required = {
                "docs",
                "chunks",
                "embeddings",
                "embedding_meta",
                "crawl_state",
                "wiki_todo",
                "html_queue",
                "fts_dirty_docs",
                "chunks_fts",
                "chunk_parents",
                "chunk_parent_map",
                "parent_dirty_docs",
                "splade_dirty_docs",
                "pipeline_meta",
                "gliner_cache",
                "npmi_windows",
                "npmi_counts",
                "wiki_metadata",
                "wiki_metadata_history",
            }
            existing = {
                str(row["name"])
                for row in conn.execute("""
                    SELECT name
                    FROM sqlite_master
                    WHERE type = 'table'
                """)}
            missing = required - existing
            if missing:
                raise RuntimeError(f"[DB] Missing SQLite tables: {sorted(missing)}")

            log.info("[DB] SQLite ready required_tables=%d path=%s", len(required), p,)

        except Exception:
            log.exception("[DB] Schema initialization failed path=%s", p,)
            raise

def init_db(path: str) -> None:
    ensure_db(path)

def connect(path: str | Path) -> sqlite3.Connection:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"[DB] SQLite database has not been initialized: {p}")

    conn = sqlite3.connect(str(p), timeout=60.0, isolation_level=None,)

    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA wal_autocheckpoint=2000")
        conn.execute("PRAGMA busy_timeout=100000")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.executescript(_TEMP_SQL)
        log.debug("[DB] Connected to SQLite at %s", p)
        return conn
    except Exception:
        conn.close()
        raise

def get_pipeline_meta(conn: sqlite3.Connection, namespace: str, key: str) -> str | None:
    row = conn.execute("""
        SELECT value
        FROM pipeline_meta
        WHERE namespace = ?
          AND key = ?
    """, (namespace, key)).fetchone()
    return None if row is None else str(row[0])

def set_pipeline_meta(conn: sqlite3.Connection, namespace: str, key: str, value: str) -> None:
    conn.execute("""
        INSERT INTO pipeline_meta(
            namespace,
            key,
            value,
            updated_at
        )
        VALUES(
            ?, ?, ?,
            strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
        )
        ON CONFLICT(namespace, key)
        DO UPDATE SET
            value = excluded.value,
            updated_at = excluded.updated_at
    """, (namespace, key, value))

def finish_crawl(db_path, plans: dict) -> None:
    with closing(connect(str(db_path))) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        for source, plan in plans.items():
            if "revision" in plan:
                conn.execute(
                """
                INSERT INTO crawl_state(source, completed)
                VALUES (?, ?)
                ON CONFLICT(source) DO UPDATE 
                SET completed=excluded.completed
                """, (source, plan["revision"]))

            elif "urls" in plan:
                conn.executemany(
                """
                DELETE FROM wiki_todo
                WHERE source=? AND url=?
                """, ((source, url) for url in plan["urls"]))

                conn.execute(
                """
                UPDATE crawl_state
                SET completed=pending, pending=NULL
                WHERE source=?
                AND pending IS NOT NULL
                AND NOT EXISTS (SELECT 1 FROM wiki_todo WHERE source=?)
                """, (source, source))

            elif plan.get("html"):
                conn.execute(
                    """
                    UPDATE html_queue
                    SET state='done', payload=NULL
                    WHERE source=? AND state='ready'
                    """,
                    (source,),)