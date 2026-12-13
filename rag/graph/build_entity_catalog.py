import sqlite3
import logging
import json
import re
import yaml

from collections import defaultdict, Counter
from pathlib import Path

from .utils_graph import entity_key
from .ontology import ALLOWED_ENTITY_TYPE_SET
from .entity_catalog import catalog_path

log = logging.getLogger(__name__)

GRAPH_ROOT = Path(__file__).resolve().parent

ENTITY_TYPE_PATTERNS = {
    "playable_character":
        r"playable (?:anemo |geo |electro |dendro |hydro |pyro |cryo )?character",

    "npc":
        r"non-playable character|npc",

    "character":
        r"character",

    "organization":
        r"organization|institution",

    "nation":
        r"nation|country",

    "region":
        r"region|subregion",

    "location":
        r"location|area|landmark",

    "city":
        r"city",

    "village":
        r"village",

    "weapon":
        r"weapon|sword|claymore|polearm|bow|catalyst",

    "artifact_set":
        r"artifact set",

    "artifact":
        r"artifact",

    "local_specialty":
        r"local specialty",

    "material":
        r"material|crafting material",

    "character_ascension_material":
        r"character ascension material",

    "weapon_ascension_material":
        r"weapon ascension material",

    "talent_material":
        r"talent material|talent level-up material",

    "boss":
        r"boss|normal boss|weekly boss",

    "enemy":
        r"enemy|monster",

    "world_quest":
        r"world quest",

    "archon_quest":
        r"archon quest",

    "story_quest":
        r"story quest",

    "food":
        r"food item|dish",

    "achievement":
        r"achievement",

    "event":
        r"event",

    "domain":
        r"domain",

    "currency":
        r"currency",

    "book":
        r"book",
}

def resolve_catalog_file(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = GRAPH_ROOT / path

    return path.resolve()

def iter_entity_candidates(conn):
    query = """
        SELECT
            d.doc_id,
            d.title,
            d.url,
            c.chunk_id,
            c.text
        FROM docs d
        JOIN chunks c ON c.doc_id = d.doc_id
        WHERE d.source = 'genshin_wiki'
          AND COALESCE(d.status, 1) = 1
          AND c.is_active = 1
          AND c.chunk_id = (
              SELECT c2.chunk_id
              FROM chunks c2
              WHERE c2.doc_id = d.doc_id
                AND c2.is_active = 1
              ORDER BY c2.chunk_index, c2.chunk_id
              LIMIT 1
          )
        ORDER BY d.doc_id
    """

    for row in conn.execute(query):
        yield dict(row)

def classify_entity(title: str, text: str):
    title = title.strip()
    if not title:
        return None, None

    escaped_title = re.escape(title)
    matches = []
    for entity_type, pattern in ENTITY_TYPE_PATTERNS.items():
        expression = (
            rf"^[ \t]*{escaped_title}"
            rf"[ \t]+is[ \t]+(?:a|an|the)[ \t]+"
            rf"(?:{pattern})"
            rf"(?=[ \t]+(?:in|of|from|that|which)\b|[.,;]|\s*$)"
        )
        match = re.search(expression, text, flags=re.IGNORECASE | re.MULTILINE,)
        if match:
            matches.append((entity_type, match.group(0)))

    if len(matches) == 1:
        return matches[0]

    return None, None

def load_seed_catalog(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    catalog = {}
    for row in data["entities"]:
        key = entity_key(row["name"])
        if not key or key in catalog:
            raise ValueError(f"Invalid or duplicate entity: {row['name']}")

        if row["type"] not in ALLOWED_ENTITY_TYPE_SET:
            raise ValueError(f"Invalid entity type: {row['type']}")

        catalog[key] = {
            "name": row["name"],
            "type": row["type"],
            "aliases": row.get("aliases", []),
        }

    return catalog

def generate_catalog(conn, seed_catalog):
    catalog = dict(seed_catalog)
    audit = []
    candidates = defaultdict(list)
    reserved_names = {}
    # Reserve manually verified canonical names and aliases
    for key, entity in seed_catalog.items():
        for name in (entity["name"], *entity["aliases"],):
            alias_key = entity_key(name)
            if not alias_key:
                raise ValueError(f"Invalid alias: {name}")

            previous = reserved_names.get(alias_key)
            if previous is not None and previous != key:
                raise ValueError(f"Ambiguous seed alias: {name}")

            reserved_names[alias_key] = key

    # Discover candidates
    for row in iter_entity_candidates(conn):
        title = str(row["title"] or "").strip()
        key = entity_key(title)
        if not key:
            continue

        entity_type, evidence = classify_entity(title, str(row["text"] or ""),)
        candidates[key].append({
            "name": title,
            "type": entity_type,
            "doc_id": row["doc_id"],
            "chunk_id": row["chunk_id"],
            "url": row["url"],
            "evidence": evidence,
        })

    # Resolve and validate candidates
    for key, rows in sorted(candidates.items()):
        if key in reserved_names:
            for row in rows:
                row["status"] = "covered_by_seed"
                row["canonical_key"] = reserved_names[key]
                audit.append(row)

            continue

        if len(rows) != 1:
            for row in rows:
                row["status"] = "ambiguous_name"
                audit.append(row)

            continue

        row = rows[0]
        name = row["name"]
        entity_type = row["type"]

        # Subpages and namespace-like titles require review
        if "/" in name or ":" in name:
            row["status"] = "review_title"
            audit.append(row)
            continue

        if entity_type not in ALLOWED_ENTITY_TYPE_SET:
            row["status"] = "unclassified"
            audit.append(row)
            continue

        catalog[key] = {
            "name": name,
            "type": entity_type,
            "aliases": [],
        }

        row["status"] = "auto_classified"
        row["method"] = "lead_definition"
        audit.append(row)

    return catalog, audit

def export_catalog(catalog, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True,)

    data = {
        "entities": [catalog[key] for key in sorted(catalog)]
    }

    temporary_path = output_path.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False,)

    temporary_path.replace(output_path)

def export_audit(audit, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True,)
    with output_path.open("w", encoding="utf-8") as f:
        for row in audit:
            f.write(json.dumps(row, ensure_ascii=False,) + "\n")


def build_entity_catalog(cfg: dict, conn: sqlite3.Connection) -> dict:
    ncfg = cfg.get("neo4j", {}) or {}
    ccfg = ncfg.get("entity_catalog", {}) or {}
    seed_path = resolve_catalog_file(ccfg.get("seed_path", "entities.yaml"))
    output_path = catalog_path(cfg)
    audit_path = resolve_catalog_file(ccfg.get("audit_path", "entities.audit.jsonl"))
    if len({
        seed_path.resolve(),
        output_path.resolve(),
        audit_path.resolve(),
    }) != 3:
        raise ValueError("Seed, generated catalog and audit paths must differ")

    if not seed_path.is_file():
        raise FileNotFoundError(seed_path)

    log.info("[CATALOG] Starting entity discovery...")
    log.info("[CATALOG] Seed catalog=%s", seed_path)
    seed_catalog = load_seed_catalog(seed_path)
    previous_factory = conn.row_factory
    try:
        conn.row_factory = sqlite3.Row
        catalog, audit = generate_catalog(conn, seed_catalog,)
    finally:
        conn.row_factory = previous_factory

    if not catalog:
        raise RuntimeError("Generated entity catalog is empty")

    export_audit(audit, audit_path)
    export_catalog(catalog, output_path)
    distribution = Counter(entity["type"] for entity in catalog.values())
    statuses = Counter(row["status"] for row in audit)
    summary = {
        "seed_entities": len(seed_catalog),
        "total_entities": len(catalog),
        "new_entities": len(catalog) - len(seed_catalog),
        "entity_types": dict(distribution),
        "discovery_status": dict(statuses),
        "catalog_path": str(output_path),
        "audit_path": str(audit_path),
    }

    log.info("[CATALOG] seeds=%d new=%d total=%d", summary["seed_entities"], summary["new_entities"], summary["total_entities"],)
    for entity_type, count in distribution.most_common():
        log.info("[CATALOG] type=%s count=%d", entity_type, count,)

    for status, count in statuses.most_common():
        log.info("[CATALOG] status=%s count=%d", status, count,)

    log.info("[CATALOG] Saved catalog=%s", output_path)
    log.info("[CATALOG] Saved audit=%s", audit_path)

    return summary
