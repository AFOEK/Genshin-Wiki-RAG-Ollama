import sqlite3
import logging
import hashlib
import json
import spacy
import heapq

from pathlib import Path
from filelock import FileLock
from collections import Counter
from itertools import combinations
from math import log as ln

from .utils_graph import entity_key
from .extractor import GraphExtractor, extract_graph_from_chunk
from .ontology import ALLOWED_RELATION_TYPE_SET
from .entity_catalog import catalog_path
from .prefilter import cheap_graph_filter
from .wiki_metadata import sync_wiki_metadata
from core.db import get_pipeline_meta, set_pipeline_meta, prepare_npmi_temp

log = logging.getLogger(__name__)

def graph_source_hash(row: dict) -> str:
    payload = {
        "doc_id": int(row["doc_id"]),
        "source": str(row["source"]),
        "title": str(row.get("title") or ""),
        "url": str(row.get("url") or ""),
        "text": str(row.get("text") or ""),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def file_sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def graph_extractor_signature(cfg: dict, engine: GraphExtractor) -> str:
    ncfg = cfg.get("neo4j", {}) or {}
    graph_dir = Path(__file__).resolve().parent
    files = (
        "extractor.py",
        "ontology.py",
        "nlp.py",
        "entity_catalog.py",
        "relation_rules.py",
        "validator.py",
        "utils_graph.py",
        "prefilter.py",
        "schema.py",
        "build_graph.py",
    )
    payload = {
        "extraction_method": engine.method,
        "spacy_version": spacy.__version__,
        "nlp_model": engine.nlp.meta.get("name"),
        "nlp_model_version": engine.nlp.meta.get("version"),
        "file_hashes": {name: file_sha256(graph_dir / name) for name in files},
        "catalog_sha256": file_sha256(catalog_path(cfg)),
        "min_confidence": engine.min_confidence,
        "prefilter": ncfg.get("prefilter", {}),
        "source": "genshin_wiki",
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def batched_rows(rows, batch_size: int):
    batch=[]
    for row in rows:
        batch.append(row)
        if len(batch)>=batch_size:
            yield batch
            batch=[]

    if batch:
        yield batch

def get_graph_chunk_states(client, chunk_ids: list[int]) -> dict[int, dict]:
    if not chunk_ids:
        return {}

    rows=client.query("""
        UNWIND $chunk_ids AS chunk_id
        MATCH (c:Chunk {chunk_id:chunk_id})
        RETURN
            c.chunk_id AS chunk_id,
            c.content_hash AS content_hash,
            c.extractor_signature AS extractor_signature
    """,
        chunk_ids=[int(chunk_id) for chunk_id in chunk_ids],)

    return {
        int(row["chunk_id"]):{
            "content_hash":row.get("content_hash"),
            "extractor_signature":row.get("extractor_signature")} for row in rows}

def prepare_graph_extraction(extraction: dict) -> tuple[list[dict], list[dict]]:
    entities_by_key={}
    for entity in extraction.get("entities",[]):
        name=str(entity.get("name") or "").strip()
        key=entity_key(name)
        if not key:
            continue

        entity_type=str(entity.get("type") or "unknown").strip().lower()
        aliases=[
            str(alias).strip()
            for alias in entity.get("aliases", [])
            if str(alias).strip()
        ]

        existing=entities_by_key.get(key)
        if existing is None:
            entities_by_key[key]={
                "key":key,
                "name":name,
                "type":entity_type,
                "aliases":aliases,
            }
        elif existing["type"]=="unknown" and entity_type!="unknown":
            existing["type"]=entity_type

    relationships=[]
    for relationship in extraction.get("relationships",[]):
        source=str(relationship.get("source") or "").strip()
        target=str(relationship.get("target") or "").strip()
        source_key=entity_key(source)
        target_key=entity_key(target)
        if not source_key or not target_key:
            continue
        if source_key==target_key:
            continue

        relation_type = str(relationship.get("relation") or relationship.get("type") or "").strip().upper().replace(" ", "_")

        if relation_type not in ALLOWED_RELATION_TYPE_SET:
            continue

        if source_key not in entities_by_key:
            continue

        if target_key not in entities_by_key:
            continue

        try:
            confidence=float(relationship.get("confidence",0.0))
        except (TypeError,ValueError):
            confidence=0.0

        relationships.append({
            "source_key": source_key,
            "target_key": target_key,
            "relation_type": relation_type,
            "confidence": max(0.0, min(1.0, confidence)),
            "rule_id": relationship.get("rule_id", ""),
            "evidence_text": relationship.get("evidence_text", ""),
            "start_char": relationship.get("start_char"),
            "end_char": relationship.get("end_char"),
        })

    return list(entities_by_key.values()),relationships

def replace_graph_chunk(client, row:dict, extraction:dict, *, content_hash:str, extractor_signature:str) -> None:
    entities, relationships=prepare_graph_extraction(extraction)
    client.query("""
        MERGE (d:Document {doc_id:$doc_id})
        SET d.title=$title,
            d.url=$url,
            d.source=$source

        MERGE (c:Chunk {chunk_id:$chunk_id})
        SET c.doc_id=$doc_id,
            c.source=$source

        WITH d, c

        CALL (d, c) {
            MATCH (old:Document)-[h:HAS_CHUNK]->(c)
            WHERE old <> d
            DELETE h
        }

        MERGE (d)-[:HAS_CHUNK]->(c)

        WITH c

        CALL (c) {
            MATCH (:Entity)-[m:MENTIONED_IN]->(c)
            DELETE m
        }

        CALL () {
            MATCH ()-[r:RELATION]->()
            WHERE r.evidence_chunk_id=$chunk_id
            DELETE r
        }

        CALL (c) {
            UNWIND $entities AS entity

            MERGE (e:Entity {key:entity.key})

            SET e.name = entity.name,
                e.type = entity.type,
                e.aliases = entity.aliases

            MERGE (e)-[:MENTIONED_IN]->(c)
        }

        CALL () {
            UNWIND $relationships AS relation

            MATCH (a:Entity {key:relation.source_key})
            MATCH (b:Entity {key:relation.target_key})

            MERGE (a)-[r:RELATION {
                relation_type:relation.relation_type,
                evidence_chunk_id:$chunk_id
            }]->(b)

            SET r.confidence = relation.confidence,
                r.source = $source,
                r.rule_id = relation.rule_id,
                r.evidence_text = relation.evidence_text,
                r.start_char = relation.start_char,
                r.end_char = relation.end_char,
                r.extractor_signature = $extractor_signature
        }

        SET c.content_hash=$content_hash,
            c.extractor_signature=$extractor_signature,
            c.graph_updated_at=datetime()
    """,
        doc_id=int(row["doc_id"]),
        chunk_id=int(row["chunk_id"]),
        title=str(row["title"]),
        url=str(row["url"]),
        source=str(row["source"]),
        entities=entities,
        relationships=relationships,
        content_hash=content_hash,
        extractor_signature=extractor_signature)

def iter_genshin_wiki_chunks(conn: sqlite3.Connection):
    cur = conn.execute("""
    SELECT
        d.doc_id,
        d.title,
        d.url,
        d.source,
        c.chunk_id,
        c.text
    FROM docs d
    JOIN chunks c ON c.doc_id = d.doc_id
    WHERE d.source='genshin_wiki'
    AND COALESCE(d.status, 1)=1
    AND c.is_active=1
    ORDER BY d.doc_id, c.chunk_index
    """)

    for row in cur:
        yield dict(row)

def upsert_chunk(client, row: dict) -> None:
    client.query("""
    MERGE (d:Document {doc_id:$doc_id})
    SET d.title=$title,
        d.url=$url,
        d.source=$source

    MERGE (c:Chunk {chunk_id:$chunk_id})
    SET c.doc_id=$doc_id,
        c.source=$source

    MERGE (d)-[:HAS_CHUNK]->(c)
    """,
    doc_id=int(row["doc_id"]),
    chunk_id=int(row["chunk_id"]),
    title=str(row["title"]),
    url=str(row["url"]),
    source=str(row["source"]))

def upsert_entity(client, name: str, entity_type: str = "unknown", aliases: list[str] | None = None) -> None:
    key = entity_key(name)
    if not key:
        return

    client.query("""
        MERGE (e:Entity {key:$key})
        ON CREATE SET
            e.name=$name,
            e.type=$entity_type,
            e.aliases=$aliases
        ON MATCH SET
            e.name=coalesce(e.name, $name),
            e.type=CASE
                WHEN e.type IS NULL OR e.type='unknown'
                THEN $entity_type
                ELSE e.type
            END,
            e.aliases=CASE
                WHEN e.aliases IS NULL
                THEN $aliases
                ELSE e.aliases
            END
    """,
    key=key, name=name, entity_type=entity_type, aliases=aliases)

def link_entity_to_chunk(client, name: str, chunk_id: int) -> None:
    key = entity_key(name=name)
    if not key:
        return

    client.query("""
        MATCH (e:Entity {key:$key})
        MATCH (c:Chunk {chunk_id:$chunk_id})
        MERGE (e)-[:MENTIONED_IN]->(c)
    """, key=key, chunk_id=int(chunk_id))

def upsert_relationship(client, source: str, target: str, relation_type: str, chunk_id: int, confidence: float=1.0) -> None:
    source_key = entity_key(source)
    target_key = entity_key(target)
    if not source_key or not target_key:
        return
    if source_key == target_key:
        return

    relation_type = relation_type.strip().upper().replace(" ", "_")
    if not relation_type:
        relation_type = "RELATED_TO"

    client.query("""
        MATCH (a:Entity {key:$source_key})
        MATCH (b:Entity {key:$target_key})

        MERGE (a)-[r:RELATION {
            relation_type:$relation_type,
            evidence_chunk_id:$chunk_id
        }]->(b)

        SET r.confidence=$confidence,
            r.source='genshin_wiki'
    """,
    source_key=source_key,
    target_key=target_key,
    relation_type=relation_type,
    chunk_id=int(chunk_id),
    confidence=float(confidence))

def process_graph_chunk(cfg, client, row, *, engine: GraphExtractor, content_hash, extractor_signature, filter_score=0, filter_groups):
    extraction = extract_graph_from_chunk(cfg, title=str(row["title"]), text=str(row["text"]), filter_score=filter_score, filter_groups=filter_groups, engine=engine,)
    replace_graph_chunk(client, row, extraction, content_hash=content_hash, extractor_signature=extractor_signature,)
    return extraction

def extract_pending_batch(engine: GraphExtractor, pending: list[dict], *, batch_size: int, workers: int):
    texts = [str(item["row"]["text"] or "") for item in pending]
    results = list(engine.extract_batch(texts, batch_size=batch_size, workers=workers,))
    if len(results) != len(pending):
        raise RuntimeError("NLP batch output count mismatch")
    return results

def delete_graph_chunks(client, chunk_ids:list[int]) -> None:
    if not chunk_ids:
        return

    client.query("""
        UNWIND $chunk_ids AS chunk_id

        CALL (chunk_id) {
            MATCH ()-[r:RELATION]->()
            WHERE r.evidence_chunk_id=chunk_id
            DELETE r
        }

        WITH DISTINCT chunk_id

        MATCH (c:Chunk {chunk_id:chunk_id})
        DETACH DELETE c
    """,
        chunk_ids=[int(chunk_id) for chunk_id in chunk_ids])

def ensure_pipeline_meta_table(conn:sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pipeline_meta (
            namespace TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY(namespace,key)
        )
    """)
    conn.commit()

def get_pipeline_meta(conn: sqlite3.Connection, namespace: str, key: str) -> str | None:
    row=conn.execute("""
        SELECT value
        FROM pipeline_meta
        WHERE namespace=? AND key=?
    """,(namespace, key)).fetchone()

    if row is None:
        return None
    return str(row["value"])

def set_pipeline_meta(conn: sqlite3.Connection, namespace: str, key: str, value: str) -> None:
    conn.execute("""
        INSERT INTO pipeline_meta(
            namespace,key,value,updated_at
        )
        VALUES(
            ?,?,?,strftime('%Y-%m-%dT%H:%M:%fZ','now')
        )
        ON CONFLICT(namespace,key) DO UPDATE SET
            value=excluded.value,
            updated_at=excluded.updated_at
    """,(namespace, key, value))

def sync_reaction_rules(cfg: dict, client) -> None:
    opts = (cfg.get("neo4j", {}).get("reaction_rules", {})) or {}

    if not opts.get("enabled", False):
        return

    version = str(opts["game_version"])
    rules = opts.get("rules", [])
    if not rules:
        raise ValueError("Reaction rules cannot be empty")

    rows = []
    elements = {
        "Hydro", "Pyro", "Cryo", "Electro",
        "Geo", "Anemo", "Dendro",
    }

    seen = set()
    for rule in rules:
        name = rule["name"]
        reaction_key = entity_key(name)
        enablers = sorted({
            entity_key(character)
            for character in rule["enablers"]
            if entity_key(character)
        })

        if not enablers or not rule["combinations"]:
            raise ValueError(f"Incomplete reaction rule: {name}")

        for aura, trigger in rule["combinations"]:
            if aura not in elements or trigger not in elements:
                raise ValueError(f"Invalid reaction combination: {name}")

            if aura == trigger:
                raise ValueError(f"Identical reaction elements: {name}")

            key = (
                f"{version}:{reaction_key}:"
                f"{aura}:{trigger}"
            )

            if key in seen:
                raise ValueError(f"Duplicate reaction rule: {key}")

            seen.add(key)
            rows.append({
                "key": key,
                "name": name,
                "reaction_key": reaction_key,
                "family": rule["family"],
                "base": rule["base"],
                "aura": aura,
                "trigger": trigger,
                "enablers": enablers,
            })

    client.query("""
        MERGE (v:GameVersion {key:$version})

        WITH v

        CALL (v) {
            MATCH (r:ReactionRule)-[:VALID_IN]->(v)
            WHERE r.source='curated'
            DETACH DELETE r
        }

        WITH v
        UNWIND $rows AS item

        MERGE (r:ReactionRule {key:item.key})

        SET r.name=item.name,
            r.reaction_key=item.reaction_key,
            r.family=item.family,
            r.base=item.base,
            r.aura=item.aura,
            r.trigger=item.trigger,
            r.enablers=item.enablers,
            r.source='curated',
            r.updated_at=datetime()

        MERGE (r)-[:VALID_IN]->(v)

        MERGE (reaction:Entity {key:item.reaction_key})
        ON CREATE SET
            reaction.name=item.name,
            reaction.type='elemental_reaction',
            reaction.aliases=[]

        MERGE (reaction)-[:HAS_RULE]->(r)

        MERGE (a:Entity {key:toLower(item.aura)})
        ON CREATE SET
            a.name=item.aura,
            a.type='element',
            a.aliases=[]

        MERGE (t:Entity {key:toLower(item.trigger)})
        ON CREATE SET
            t.name=item.trigger,
            t.type='element',
            t.aliases=[]

        MERGE (r)-[:REQUIRES_AURA]->(a)
        MERGE (r)-[:TRIGGERED_BY_ELEMENT]->(t)

        WITH r,item

        UNWIND item.enablers AS character_key

        MATCH (character:Entity {key:character_key})

        MERGE (character)-[:ENABLES_RULE]->(r)
    """, version=version, rows=rows,
    )
    log.info("[REACTIONS] version=%s rules=%d", version, len(rows),)

def build_graph(cfg: dict, conn, client, limit: int | None = None, force: bool = False, prune: bool = True) -> None:
    if conn.in_transaction:
        raise RuntimeError("[GRAPH] Synchronization requires a dedicated connection")

    db_path = conn.execute("PRAGMA database_list").fetchone()[2]
    lock_path = db_path + ".graph.lock"
    with FileLock(lock_path, timeout=0):
        set_pipeline_meta(conn, "neo4j", "sync_status", "running",)
        conn.commit()
        try:
            _sync_graph(cfg, conn, client, limit, force, prune,)
            if limit is None:
                sync_wiki_metadata(cfg, conn, client,)
                sync_reaction_rules(cfg, client,)
            else:
                log.info("[GRAPH] Limited execution. Skipping metadata and reaction synchronization.")
            
            ncfg = cfg.get("neo4j", {}) or {}
            npmi_cfg = ncfg.get("npmi", {}) or {}
            if npmi_cfg.get("enabled", False):
                if limit is not None:
                    log.info("[NPMI] Skipping limited graph run")
                elif not prune:
                    log.warning("[NPMI] Skipping because pruning is disabled")
                else:
                    sync_npmi(conn, client, npmi_cfg)
                
        except BaseException as exc:
            conn.rollback()
            status = ("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
            set_pipeline_meta(conn, "neo4j", "sync_status", status,)
            conn.commit()
            log.exception("[GRAPH] Synchronization terminated status=%s", status,)
            raise

def _sync_graph(cfg: dict, conn, client, limit: int | None = None, force: bool = False, prune: bool = True) -> None:
    if limit is not None and limit < 1:
        raise ValueError("Graph limit must be positive")

    conn.row_factory = sqlite3.Row
    ncfg = cfg.get("neo4j", {}) or {}
    batch_size = int(ncfg.get("sync_batch_size", 500))
    nlp_cfg = ncfg.get("nlp", {}) or {}
    nlp_batch_size = int(nlp_cfg.get("batch_size", 128))
    nlp_workers = int(nlp_cfg.get("workers", 1))
    if nlp_batch_size < 1:
        raise ValueError("NLP batch size must be positive")
    if nlp_workers < 1:
        raise ValueError("NLP workers must be positive")
    if batch_size < 1:
        raise ValueError("Graph sync batch size must be positive")

    version = conn.execute("PRAGMA data_version").fetchone()[0]
    force = force or not ncfg.get("incremental", True)
    engine = GraphExtractor(cfg)
    log.info("[GRAPH] method=%s catalog_entities=%d", engine.method, len(engine.catalog),)
    prefilter_cfg = ncfg.get("prefilter", {}) or {}
    prefilter_enabled = bool(prefilter_cfg.get("enabled", False))
    prefilter_min_score = int(prefilter_cfg.get("min_score", 2))
    extractor_sig = graph_extractor_signature(cfg, engine)
    previous_sig=get_pipeline_meta(conn, "neo4j", "extractor_signature")
    if previous_sig is None:
        log.info("[GRAPH] initial extractor signature=%s", extractor_sig[:12])
    elif previous_sig!=extractor_sig:
        log.warning("[GRAPH] extractor changed old=%s new=%s", previous_sig[:12], extractor_sig[:12])
    else:
        log.info("[GRAPH] extractor unchanged signature=%s", extractor_sig[:12])

    rejected: list[int] = []

    scanned=0
    processed=0
    unchanged=0
    ineligible=0
    removed_ineligible=0
    failed=0

    for batch in batched_rows(iter_genshin_wiki_chunks(conn), batch_size):
        pending = []
        chunk_ids=[int(row["chunk_id"]) for row in batch]
        existing_states=get_graph_chunk_states(client, chunk_ids)
        for row in batch:
            scanned+=1
            chunk_id=int(row["chunk_id"])
            text=str(row["text"])
            content_hash=graph_source_hash(row)
            state=existing_states.get(chunk_id)
            if prefilter_enabled:
                filter_result = cheap_graph_filter(text, title=str(row["title"] or ""), min_score=prefilter_min_score,)
                if not filter_result.eligible:
                    ineligible += 1
                    if state is not None:
                        rejected.append(chunk_id)
                    continue
                log.debug("[GRAPH] eligible chunk=%s score=%d groups=%s", chunk_id, filter_result.score, filter_result.groups,)

            if (not force and state is not None and state.get("content_hash") == content_hash and state.get("extractor_signature") == extractor_sig):
                unchanged+=1
                continue
            pending.append({
                "row": row,
                "content_hash": content_hash,
            })
            if limit is not None:
                if processed + failed + len(pending) >= limit:
                    break

        if not pending:
            continue

        try:
            extractions = extract_pending_batch(engine, pending, batch_size=nlp_batch_size, workers=nlp_workers,)
        except Exception:
            log.exception("[GRAPH] NLP batch failed; retrying individually")
            extractions = []
            for item in pending:
                try:
                    extraction = engine.extract(str(item["row"]["text"] or ""))

                except Exception:
                    log.exception("[GRAPH] extraction failed chunk=%s", item["row"]["chunk_id"],)
                    extraction = None

                extractions.append(extraction)

        # Stage 3: Synchronize results with Neo4j
        for item, extraction in zip(pending, extractions, strict=True,):
            row = item["row"]
            if extraction is None:
                failed += 1
                continue

            try:
                replace_graph_chunk(client, row, extraction, content_hash=item["content_hash"], extractor_signature=extractor_sig,)
            except Exception:
                failed += 1
                log.exception("[GRAPH] Neo4j write failed chunk=%s", row["chunk_id"],)
                continue

            processed += 1
            log.debug("[GRAPH] updated chunk=%s entities=%d relationships=%d", row["chunk_id"], len(extraction["entities"]), len(extraction["relationships"]),)

        log.info("[GRAPH] progress scanned=%d updated=%d unchanged=%d failed=%d", scanned, processed, unchanged, failed,)
        if limit is not None and processed + failed >= limit:
            break

    if failed:
        raise RuntimeError(f"[GRAPH] {failed} chunks failed. Pruning skipped. Retry without force.")

    if not scanned:
        raise RuntimeError("[GRAPH] No active wiki chunks found. Refusing to prune.")

    if limit is not None:
        set_pipeline_meta(conn, "neo4j", "sync_status", "limited",)
        conn.commit()
        log.info("[GRAPH] limited run scanned=%d updated=%d unchanged=%d", scanned, processed, unchanged,)
        return

    stale_removed = 0
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        current_version = conn.execute("PRAGMA data_version").fetchone()[0]
        if current_version != version:
            raise RuntimeError("[GRAPH] SQLite changed during synchronization. Pruning skipped. Retry without force.")

        if prune:
            for ids in batched_rows(rejected, batch_size):
                delete_graph_chunks(client, ids)
                removed_ineligible += len(ids)

            stale_removed = prune_stale_graph_chunks(conn, client, batch_size=batch_size,)
            prune_graph_orphans(client)

        metadata = {
            "extractor_signature": extractor_sig,
            "extraction_method": engine.method,
            "nlp_model": str(engine.nlp.meta.get("name", "unknown")),
            "nlp_model_version": str(engine.nlp.meta.get("version", "unknown")),
            "spacy_version": spacy.__version__,
            "sync_status": "success",
        }

        for key, value in metadata.items():
            set_pipeline_meta(conn, "neo4j", key, value,)

    log.info("[GRAPH] done scanned=%d updated=%d unchanged=%d ineligible=%d removed_ineligible=%d stale_removed=%d failed=%d", scanned, processed, unchanged, ineligible, removed_ineligible, stale_removed, failed,)

def sqlite_active_chunk_ids(conn:sqlite3.Connection, chunk_ids:list[int]) -> set[int]:
    if not chunk_ids:
        return set()

    placeholders=",".join("?" for _ in chunk_ids)
    cur=conn.execute(
        f"""
        SELECT c.chunk_id
        FROM chunks c
        JOIN docs d ON d.doc_id=c.doc_id
        WHERE c.chunk_id IN ({placeholders})
          AND d.source='genshin_wiki'
          AND COALESCE(d.status,1)=1
          AND c.is_active=1
        """,
        chunk_ids)

    return {int(row["chunk_id"]) for row in cur}

def iter_neo4j_chunk_id_batches(client, batch_size: int=1000):
    after_chunk_id=-1
    while True:
        rows = client.query("""
            MATCH (c:Chunk)
            WHERE c.source='genshin_wiki'
              AND c.chunk_id>$after_chunk_id

            RETURN c.chunk_id AS chunk_id
            ORDER BY c.chunk_id
            LIMIT $limit
        """, after_chunk_id=int(after_chunk_id), limit=int(batch_size))

        if not rows:
            break

        chunk_ids=[int(row["chunk_id"]) for row in rows]
        yield chunk_ids
        after_chunk_id=chunk_ids[-1]

def iter_entity_windows(client, batch_size: int = 500):
    for chunk_ids in iter_neo4j_chunk_id_batches(client, batch_size,):
        rows = client.query("""
            UNWIND $chunk_ids AS chunk_id

            MATCH (c:Chunk {chunk_id: chunk_id})
            WHERE c.source = 'genshin_wiki'

            OPTIONAL MATCH (e:Entity)-[:MENTIONED_IN]->(c)

            RETURN
                c.chunk_id AS chunk_id,
                collect(DISTINCT e.key) AS entities
            ORDER BY chunk_id
        """, chunk_ids=chunk_ids)

        if len(rows) != len(chunk_ids):
            raise RuntimeError("[NPMI] Incomplete Neo4j window batch")

        for row in rows:
            yield int(row["chunk_id"]), row["entities"]

def update_npmi_counts(conn: sqlite3.Connection, windows, max_entities: int) -> int:
    if conn.in_transaction:
        raise RuntimeError("[NPMI] SQLite connection must be idle")

    if max_entities < 2:
        raise ValueError("max_entities must be >= 2")

    prepare_npmi_temp(conn)
    added = 0
    removed = 0
    skipped = 0
    with conn:
        conn.execute("BEGIN")
        for chunk_id, entities in windows:
            keys = sorted(set(entities))

            if len(keys) > max_entities:
                skipped += 1
                continue

            conn.execute(
                """
                INSERT INTO npmi_incoming(chunk_id, body)
                VALUES (?, ?)
                """, (chunk_id, json.dumps(keys, ensure_ascii=False),),)

        n = conn.execute("SELECT COUNT(*) FROM npmi_incoming").fetchone()[0]
        if not n:
            raise RuntimeError("[NPMI] Empty snapshot")

        operations = (
            ("npmi_windows", "npmi_incoming", -1),
            ("npmi_incoming", "npmi_windows", 1),
        )

        for old_table, new_table, delta in operations:
            rows = conn.execute(f"""
                SELECT chunk_id, body FROM {old_table}
                EXCEPT
                SELECT chunk_id, body FROM {new_table}
            """)

            for chunk_id, body in rows:
                keys = json.loads(body)
                items = [(key, "") for key in keys]
                items.extend(combinations(keys, 2))
                if delta == -1:
                    removed += 1
                else:
                    added += 1

                conn.executemany(
                    """
                    INSERT INTO npmi_counts(a, b, n)
                    VALUES (?, ?, MAX(0, ?))
                    ON CONFLICT(a, b)
                    DO UPDATE SET n = n + ?
                    """, ((a, b, delta, delta) for a, b in items),)

        conn.execute("""
            DELETE FROM npmi_counts
            WHERE n = 0
        """)

        conn.execute("""
            DELETE FROM npmi_windows
            WHERE chunk_id NOT IN (
                SELECT chunk_id FROM npmi_incoming
            )
        """)

        conn.execute("""
            INSERT INTO npmi_windows(chunk_id, body)
            SELECT chunk_id, body
            FROM npmi_incoming
            WHERE 1

            ON CONFLICT(chunk_id)
            DO UPDATE SET body = excluded.body
            WHERE body <> excluded.body
        """)

    log.info("[NPMI] windows=%d added=%d removed=%d skipped=%d", n, added, removed, skipped,)
    return int(n)

def score_npmi_counts(conn: sqlite3.Connection, n: int, opts: dict) -> list[dict]:
    minimum = int(opts.get("min_support", 5))
    threshold = float(opts.get("min_npmi", 0.35))
    max_edges = int(opts.get("max_edges", 10000))

    if minimum < 1 or max_edges < 1:
        raise ValueError("Invalid NPMI configuration")

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid NPMI threshold")

    rows = conn.execute("""
        SELECT
            p.a,
            p.b,
            p.n,
            x.n,
            y.n
        FROM npmi_counts p

        JOIN npmi_counts x
          ON x.a = p.a AND x.b = ''

        JOIN npmi_counts y
          ON y.a = p.b AND y.b = ''

        WHERE p.b <> ''
          AND p.n >= ?
          AND p.n < ?
    """, (minimum, n))

    def scores():
        for a, b, ab, count_a, count_b in rows:
            score = (ln(ab * n / (count_a * count_b)) / ln(n / ab))
            if score < threshold:
                continue

            yield {
                "a": a,
                "b": b,
                "support": ab,
                "npmi": score,
                "windows": n,
            }

    return heapq.nsmallest(max_edges, scores(), key=lambda edge: ( -edge["npmi"], -edge["support"], edge["a"], edge["b"],),)

def score_pairs(windows, opts: dict) -> list[dict]:
    minimum = int(opts.get("min_support", 5))
    threshold = float(opts.get("min_npmi", 0.35))
    cap = int(opts.get("max_entities", 20))
    max_edges = int(opts.get("max_edges", 10000))

    if minimum < 1 or cap < 2 or max_edges < 1:
        raise ValueError("Invalid NPMI configuration")

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid NPMI threshold")

    singles = Counter()
    pairs = Counter()

    n = 0
    skipped = 0

    for window in windows:
        keys = sorted(set(window))
        if len(keys) > cap:
            skipped += 1
            continue

        n += 1
        singles.update(keys)
        pairs.update(combinations(keys, 2))

    if not n:
        raise RuntimeError("[NPMI] No eligible windows")

    log.info("[NPMI] windows=%d entities=%d pairs=%d skipped=%d", n, len(singles), len(pairs), skipped,)
    edges = []
    for (a, b), ab in pairs.items():
        if ab < minimum:
            continue

        # Undefined normalization when P(A,B) = 1.
        if ab == n:
            continue

        score = (ln(ab * n / (singles[a] * singles[b])) / ln(n / ab))
        if score < threshold:
            continue

        edges.append({
            "a": a,
            "b": b,
            "support": ab,
            "npmi": score,
            "windows": n,
        })

    edges.sort(key=lambda edge: (-edge["npmi"], -edge["support"], edge["a"], edge["b"],))
    log.info("[NPMI] qualified=%d retained=%d", len(edges), min(len(edges), max_edges),)
    return edges[:max_edges]

def sync_npmi(conn: sqlite3.Connection, client, opts: dict) -> None:
    if not opts.get("enabled", False):
        return

    batch_size = int(opts.get("batch_size", 500))
    if batch_size < 1:
        raise ValueError("Invalid NPMI batch size")

    log.info("[NPMI] Starting association calculation")
    windows = iter_entity_windows(client, batch_size=batch_size,)
    n = update_npmi_counts(conn, windows, max_entities=int(opts.get("max_entities", 20)),)
    edges = score_npmi_counts(conn, n, opts)
    client.query("""
        CALL () {
            MATCH (:Entity)-[r:CO_OCCURS_WITH]->(:Entity)
            WHERE r.method = 'npmi'
              AND r.source = 'genshin_wiki'
            DELETE r
        }

        WITH 1 AS dummy
        UNWIND $edges AS edge

        MATCH (a:Entity {key: edge.a})
        MATCH (b:Entity {key: edge.b})

        MERGE (a)-[r:CO_OCCURS_WITH {
            method: 'npmi',
            source: 'genshin_wiki'
        }]->(b)

        SET r.npmi = edge.npmi,
            r.support = edge.support,
            r.windows = edge.windows,
            r.updated_at = datetime()
    """, edges=edges)

    log.info("[NPMI] Stored associations=%d", len(edges),)

def prune_stale_graph_chunks(conn: sqlite3.Connection, client, *, batch_size: int=1000) -> int:
    removed=0
    for graph_chunk_ids in iter_neo4j_chunk_id_batches(client, batch_size):
        active_ids=sqlite_active_chunk_ids(conn, graph_chunk_ids)
        stale_ids=[chunk_id for chunk_id in graph_chunk_ids if chunk_id not in active_ids]
        if not stale_ids:
            continue

        delete_graph_chunks(client, stale_ids,)
        removed+=len(stale_ids)
        log.info("[GRAPH] pruned stale chunks=%d", len(stale_ids),)

    return removed

def prune_graph_orphans(client) -> None:
    client.query("""
        MATCH (d:Document)
        WHERE d.source='genshin_wiki'
          AND NOT EXISTS {
              MATCH (d)-[:HAS_CHUNK]->(:Chunk)
          }
        DELETE d
    """)

    client.query("""
        MATCH (e:Entity)
        WHERE NOT EXISTS {
            MATCH (e)-[:MENTIONED_IN]->(:Chunk)
        }
        AND NOT EXISTS {
            MATCH (e)-[:RELATION]-(:Entity)
        }

        OPTIONAL MATCH (e)-[r:CO_OCCURS_WITH]-()
        WHERE r.method = 'npmi'
          AND r.source = 'genshin_wiki'

        WITH e, collect(DISTINCT r) AS associations

        FOREACH (r IN associations | DELETE r)

        WITH DISTINCT e
        WHERE NOT EXISTS {
            MATCH (e)--()
        }

        DELETE e
    """)