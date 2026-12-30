import sqlite3
import logging
import json
import re
import time
import yaml
import hashlib
import requests
import torch

from collections import defaultdict, Counter
from pathlib import Path
from datetime import datetime, timezone
from gliner import GLiNER

from .utils_graph import entity_key
from .ontology import ALLOWED_ENTITY_TYPE_SET
from .validator import PERSONS
from .entity_catalog import catalog_path, resolve_aliases

log = logging.getLogger(__name__)

GRAPH_ROOT = Path(__file__).resolve().parent
_CACHE_DIR = Path(__file__).resolve().parent / ".cache"

FANDOM_CATEGORY_TO_TYPE: list[tuple[str, str]] = [
    ("Playable Characters", "playable_character"),
    ("Artifact Sets", "artifact_set"),
    ("Weapon Types", "weapon_type"),
    ("World Quests", "world_quest"),
    ("Archon Quests", "archon_quest"),
    ("Story Quests", "story_quest"),
    ("Weapons", "weapon"),
    ("Artifacts", "artifact"),
    ("Bosses", "boss"),
    ("Enemies", "enemy"),
    ("Domains", "domain"),
    ("Locations", "location"),
    ("Regions", "region"),
    ("Organizations", "organization"),
    ("Elements", "element"),
    ("Food", "food"),
    ("Materials", "material"),
    ("Events", "event"),
    ("Achievements", "achievement"),
    ("Books", "book"),
    ("Quests", "quest"),
    ("NPCs", "npc"),
    ("Characters", "character"),
]

GLINER_LABEL_TO_TYPE = {
    # Characters and beings
    "fictional character": "character",
    "playable character": "playable_character",
    "non-player character": "npc",
    "deity": "deity",
    "dragon": "dragon",
    "monster": "monster",
    "animal": "animal",

    # Elemental systems
    "elemental reaction": "elemental_reaction",
    "reaction family": "reaction_family",
    "reaction effect": "reaction_effect",
    "elemental skill": "elemental_skill",
    "elemental burst": "elemental_burst",
    "passive talent": "passive_talent",
    "elemental construct": "elemental_construct",
    "combat mechanic": "combat_mechanic",
    "combat field": "combat_field",
    "combat resource": "combat_resource",
    "damage type": "damage_type",
    "character attribute": "stat",
    "gameplay system": "gameplay_system",

    # Organizations
    "organization": "organization",
    "faction": "faction",
    "clan": "clan",
    "guild": "guild",
    "family": "family",

    # Geography
    "country": "nation",
    "geographical region": "region",
    "city": "city",
    "village": "village",
    "island": "island",
    "mountain": "mountain",
    "location": "location",

    # Equipment
    "weapon": "weapon",
    "weapon type": "weapon_type",
    "artifact": "artifact",
    "artifact set": "artifact_set",

    # Gameplay
    "element": "element",
    "elemental reaction": "elemental_reaction",
    "combat skill": "skill",
    "talent": "talent",
    "constellation": "constellation",
    "boss": "boss",
    "enemy": "enemy",

    # Items
    "crafting material": "material",
    "food": "food",
    "currency": "currency",
    "gadget": "gadget",

    # Narrative
    "quest": "quest",
    "historical event": "historical_event",
    "event": "event",
    "book": "book",

    # Identity
    "honorary title": "title",
    "occupation": "occupation",
    "rank": "rank",
}

ENTITY_TYPE_PATTERNS = {
    "playable_character":
        r"playable (?:anemo |geo |electro |dendro |hydro |pyro |cryo )?character",
    
    "skill":
        r"combat skill",

    "talent":
        r"combat talent",

    "constellation":
        r"constellation",

    "elemental_reaction":
        r"(?:elemental reaction|"
        r"lunar reaction|"
        r"stellar glimmer reaction|"
        r"transformative reaction|"
        r"amplifying reaction|"
        r"additive reaction)",

    "reaction_family":
        r"(?:family|group|category|set) of "
        r"(?:elemental )?reactions",

    "elemental_skill":
        r"elemental skill",

    "elemental_burst":
        r"elemental burst",

    "passive_talent":
        r"passive talent",

    "elemental_construct":
        r"elemental construct|geo construct",

    "combat_mechanic":
        r"combat mechanic|combat system",

    "gameplay_system":
        r"gameplay system|gameplay mechanic",

    "combat_field":
        r"combat field",

    "internal_cooldown":
        r"internal cooldown",

    "elemental_resonance":
        r"elemental resonance",

    "elemental_infusion":
        r"elemental infusion",

    "elemental_shield":
        r"elemental shield",
    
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

NAME_PATTERN = (
    r"[A-Z][\w'’\-]*"
    r"(?: (?:of|the|and|de|von|"
    r"[A-Z][\w'’\-]*)){0,7}"
)

NAME_CLAIM_PATTERN = re.compile(
    rf"^(?:The )?(?P<who>{NAME_PATTERN}) "
    rf"(?P<cue>"
    rf"uses the alias|"
    rf"goes by the alias|"
    rf"is also known as|"
    rf"holds the title of|"
    rf"was given the title of|"
    rf"is titled"
    rf") "
    rf"(?:the )?"
    rf"(?P<value>{NAME_PATTERN})[.!]?$"
)

REACTION_DEFINITION_PATTERN = re.compile(
    r"^(?P<name>[\w'’\- ]{2,100}?)"
    r"\s+is\s+(?:a|an|the)\s+"
    r"(?P<family>[A-Z][\w'’\-]*"
    r"(?:\s+[A-Z][\w'’\-]*){0,3})"
    r"\s+[Rr]eaction\b",
    re.MULTILINE,
)

def _fandom_category_members(api_url: str, category: str, *, session: requests.Session, timeout: float = 30.0, max_pages: int = 20) -> list[str]:
    titles: list[str] = []
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": f"Category:{category}",
        "cmlimit": "500",
        "cmtype": "page",
        "format": "json",
    }
    cont: dict[str, str] = {}
    for _ in range(max_pages):
        response = session.get(api_url, params={**params, **cont}, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            raise RuntimeError(f"Fandom API error for {category}: {data['error']}")
        members = data["query"]["categorymembers"]
        for row in members:
            title = str(row.get("title") or "").strip()
            if title:
                titles.append(title)
        cont = data.get("continue") or {}
        if not cont:
            break

    if cont:
        raise RuntimeError(f"Incomplete category discovery: {category}")
    
    return titles

def _cache_path(api_url: str) -> Path:
    key = hashlib.sha256(api_url.encode("utf-8")).hexdigest()[:16]
    return _CACHE_DIR / f"fandom_categories_{key}.json"


def _load_cache(api_url: str, ttl_hours: float) -> dict[str, list[str]] | None:
    path = _cache_path(api_url)
    if not path.is_file():
        log.info("[CATALOG] No category cache at %s", path)
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("[CATALOG] Category cache unreadable (%s); ignoring", exc)
        return None

    fetched_at = payload.get("fetched_at")
    if not fetched_at:
        return None

    try:
        fetched_dt = datetime.fromisoformat(fetched_at)
    except ValueError:
        return None

    age_hours = (datetime.now(timezone.utc) - fetched_dt).total_seconds() / 3600.0
    if age_hours > ttl_hours:
        log.info("[CATALOG] Category cache at %s is %.1fh old (ttl=%.1fh); refetching", path, age_hours, ttl_hours,)
        return None

    log.info("[CATALOG] Category cache HIT: %s (%.1fh old, ttl=%.1fh)", path, age_hours, ttl_hours,)
    return payload.get("results", {})


def _save_cache(api_url: str, results: dict[str, list[str]]) -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(api_url)
    payload = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "api_url": api_url,
        "category_count": len(FANDOM_CATEGORY_TO_TYPE),
        "results": results,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    log.info("[CATALOG] Category cache saved: %s (%d bytes)", path, tmp.stat().st_size if tmp.exists() else 0,)

def discover_from_fandom_categories(api_url: str, *, session: requests.Session | None = None, timeout: float = 30.0, cache_ttl_hours: float = 170.0,) -> dict[str, list[str]]:
    cached = _load_cache(api_url, cache_ttl_hours)
    if cached is not None:
        total = sum(len(v) for v in cached.values())
        log.info("[CATALOG] Using cached categories: %d categories, %d titles", len(cached), total,)
        return cached
    
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": "GenshinWikiRAG/1.0 (catalog builder)"})

    results: dict[str, list[str]] = {}
    for category, entity_type in FANDOM_CATEGORY_TO_TYPE:
        try:
            titles = _fandom_category_members(api_url, category, session=session, timeout=timeout,)
        except Exception as exc:
            log.error("[CATALOG] Fandom category %r failed: %s: %s", category, type(exc).__name__, exc,)
            raise

        if titles:
            results.setdefault(entity_type, []).extend(titles)
            log.info("[CATALOG] Fandom category=%r type=%s members=%d", category, entity_type, len(titles))
        time.sleep(0.5)  # respect Fandom rate limits
    
    _save_cache(api_url, results)
    return results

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

def iter_gliner_candidates(conn: sqlite3.Connection, audit: list[dict], mode: str):
    if mode == "discovery":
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
              AND c.text IS NOT NULL
              AND LENGTH(TRIM(c.text)) > 0

            ORDER BY c.chunk_id
        """

        for row in conn.execute(query):
            yield {
                "doc_id": row[0],
                "title": row[1],
                "url": row[2],
                "chunk_id": row[3],
                "text": row[4],
            }

        returnREACTION_DEFINITION_PATTERN = re.compile(
    r"^(?P<name>[\w'’\- ]{2,100}?)"
    r"\s+is\s+(?:a|an|the)\s+"
    r"(?P<family>[A-Z][\w'’\-]*"
    r"(?:\s+[A-Z][\w'’\-]*){0,3})"
    r"\s+[Rr]eaction\b",
    re.MULTILINE,
)

    if mode == "validation":
        statuses = {
            "auto_classified",
            "covered_by_seed",
            "unclassified",
            "ambiguous_type",
        }
    elif mode == "fallback":
        statuses = {"unclassified"}
    else:
        raise ValueError(f"Unknown GLiNER mode: {mode}")

    for row in audit:
        if row.get("status") not in statuses:
            continue

        if "chunk_id" not in row:
            continue

        result = conn.execute(
            """
            SELECT text
            FROM chunks
            WHERE chunk_id = ?
              AND is_active = 1
            """,
            (row["chunk_id"],),
        ).fetchone()

        if not result or not result[0]:
            continue

        yield {
            "doc_id": row["doc_id"],
            "title": row["name"],
            "url": row.get("url"),
            "chunk_id": row["chunk_id"],
            "text": result[0],
        }


def classify_entity(title: str, text: str):
    title = title.strip()
    if not title:
        return None, None

    for match in REACTION_DEFINITION_PATTERN.finditer(text):
        name = match.group("name").strip()
        if entity_key(name) != entity_key(title):
            continue
        return "elemental_reaction", match.group(0)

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

def ensure_gliner_cache(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS gliner_cache (
            cache_key TEXT PRIMARY KEY,
            model_id TEXT NOT NULL,
            candidate_key TEXT NOT NULL,
            suggestions TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)

def gliner_cache_key(*, model_id: str, candidate_key: str, text: str, threshold: float, cache_version: int) -> str:
    payload = {
        "model": model_id,
        "candidate_key": candidate_key,
        "text": text,
        "threshold": threshold,
        "cache_version": cache_version,
        "labels": list(GLINER_LABEL_TO_TYPE.items()),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def suggest_types(conn: sqlite3.Connection, audit: list[dict], opts: dict) -> dict:
    if not opts.get("enabled", False):
        return {"enabled": False}

    if conn.in_transaction:
        raise RuntimeError("[GLINER] SQLite connection must be idle")

    ensure_gliner_cache(conn)
    model_id = opts.get("model", "urchade/gliner_large-v2.1",)
    mode = str(opts.get("mode", "fallback")).lower()
    device = str(opts.get("device", "auto")).lower()
    threshold = float(opts.get("threshold", 0.80))
    max_chars = int(opts.get("max_chars", 1200))
    cache_version = int(opts.get("cache_version", 2))
    limit = opts.get("limit", 100)
    limit = int(limit) if limit is not None else None
    if limit is not None and limit < 1:
        raise ValueError("Invalid GLiNER limit")

    if max_chars < 1 or not 0 <= threshold <= 1:
        raise ValueError("Invalid GLiNER configuration")

    invalid = (set(GLINER_LABEL_TO_TYPE.values()) - ALLOWED_ENTITY_TYPE_SET)
    if invalid:
        raise ValueError(f"Unknown ontology types: {invalid}")

    model = None
    labels = list(GLINER_LABEL_TO_TYPE)

    processed = 0
    cache_hits = 0
    deferred = 0
    scanned = 0
    suggested = 0
    windows = []

    log.info("[GLINER] mode=%s model=%s limit=%s", mode, model_id, limit,)

    for row in iter_gliner_candidates(conn, audit, mode):
        scanned += 1
        text = str(row["text"])[:max_chars]
        candidate_key = entity_key(row["title"] or "")
        cache_key = gliner_cache_key(model_id=model_id, candidate_key=f"{mode}:{candidate_key}", text=text, threshold=threshold, cache_version=cache_version,)
        cached = conn.execute(
            """
            SELECT suggestions
            FROM gliner_cache
            WHERE cache_key = ?
            """,
            (cache_key,),
        ).fetchone()

        if cached is not None:
            suggestions = json.loads(cached[0])
            cache_hits += 1
        elif limit is not None and processed >= limit:
            deferred += 1
            continue
        else:
            if model is None:
                if device == "auto":
                    device = ("cuda" if torch.cuda.is_available() else "cpu")

                if (device.startswith("cuda") and not torch.cuda.is_available()):
                    raise RuntimeError("[GLINER] CUDA unavailable")

                log.info("[GLINER] Loading model=%s device=%s", model_id, device,)
                model = GLiNER.from_pretrained(model_id)
                model.to(device)
                model.eval()

            with torch.inference_mode():
                predictions = model.predict_entities(text, labels, threshold=threshold,)

            suggestions = []
            for prediction in predictions:
                name = prediction["text"].strip()
                label = prediction["label"]
                score = float(prediction["score"])
                if label not in GLINER_LABEL_TO_TYPE:
                    continue

                key = entity_key(name)
                if not key or len(key) < 2:
                    continue

                if score < threshold:
                    continue

                if mode != "discovery" and key != candidate_key:
                    continue

                suggestions.append({
                    "text": name,
                    "type": GLINER_LABEL_TO_TYPE[label],
                    "score": score,
                    "start": int(prediction["start"]),
                    "end": int(prediction["end"]),
                })

            conn.execute(
                """
                INSERT OR IGNORE INTO gliner_cache(
                    cache_key,
                    model_id,
                    candidate_key,
                    suggestions
                )
                VALUES (?, ?, ?, ?)
                """,
                (cache_key, model_id, candidate_key, json.dumps(suggestions, ensure_ascii=False,),),)

            conn.commit()
            processed += 1
            if processed % 100 == 0:
                log.info("[GLINER] scanned=%d new=%d cached=%d suggested=%d", scanned, processed, cache_hits, suggested,)

        if suggestions:
            suggested += len(suggestions)
            windows.append({
                "status": "gliner_window",
                "doc_id": row["doc_id"],
                "chunk_id": row["chunk_id"],
                "name": row["title"],
                "url": row.get("url"),
                "candidate_key": candidate_key,
                "gliner_model": model_id,
                "suggestions": suggestions,
            })

    audit.extend(windows)
    log.info("[GLINER] completed scanned=%d new=%d cached=%d suggested=%d deferred=%d", scanned, processed, cache_hits, suggested, deferred,)
    if scanned == 0:
        log.warning("[GLINER] No candidates found for mode=%s", mode,)

    return {
        "enabled": True,
        "mode": mode,
        "scanned": scanned,
        "processed": processed,
        "cached": cache_hits,
        "suggested": suggested,
        "deferred": deferred,
    }

def apply_discovery(catalog: dict, audit: list[dict], opts: dict) -> int:
    support = int(opts.get("min_documents", 3))
    min_length = int(opts.get("min_name_length", 4))
    auto_promote = bool(opts.get("auto_promote", False))
    if support < 2:
        raise ValueError("min_documents must be at least 2")

    known = set(catalog)
    blocked = set()
    titles = {}

    for entity in catalog.values():
        known.update(entity_key(alias) for alias in entity.get("aliases", []))

    votes = defaultdict(lambda: defaultdict(set))
    forms = defaultdict(set)
    for row in audit:
        status = row["status"]
        key = (row.get("candidate_key") or entity_key(row.get("name", "")))
        if status in {"ambiguous_name", "ambiguous_type", "review_title", "ambiguous_name_claim", "review_name",}:
            blocked.add(key)

        if status in {"ambiguous_alias", "canonical_collision",}:
            blocked.add(row["alias_key"])

        if status == "unclassified" and "doc_id" in row:
            titles[key] = row["name"]

        if status != "gliner_window":
            continue

        for prediction in row["suggestions"]:
            name = prediction["text"]
            entity_type = prediction["type"]
            prediction_key = entity_key(name)
            if not prediction_key:
                continue

            forms[prediction_key].add(name)
            votes[prediction_key][entity_type].add(row["doc_id"])

    added = 0
    reviewed = 0
    for key, by_type in sorted(votes.items()):
        if key in known:
            continue

        entity_type, docs = max(by_type.items(), key=lambda item: len(item[1]),)
        name = titles.get(key)
        accepted = (
            auto_promote
            and bool(name)
            and key not in blocked
            and len(by_type) == 1
            and len(docs) >= support
            and entity_type in ALLOWED_ENTITY_TYPE_SET
            and len(key) >= min_length
            and name[0].isupper()
            and "/" not in name
            and ":" not in name
        )

        if accepted:
            catalog[key] = {
                "name": name,
                "type": entity_type,
                "aliases": [],
            }
            added += 1
            status = "gliner_added"
        else:
            reviewed += 1
            status = "gliner_review"

        audit.append({
            "status": status,
            "candidate_key": key,
            "name": name or sorted(forms[key])[0],
            "type": entity_type,
            "forms": sorted(forms[key]),
            "votes": {kind: len(ids) for kind, ids in by_type.items()},
            "doc_ids": sorted(docs)[:5],
        })

    log.info("[GLINER] unique=%d promoted=%d review=%d", len(votes), added, reviewed,)
    return added

def discover_names(conn: sqlite3.Connection, catalog: dict, audit: list[dict], blocked: set, opts: dict) -> None:
    if not opts.get("enabled", False):
        return

    min_documents = int(opts.get("min_documents", 2))
    auto_aliases = bool(opts.get("auto_aliases", True))
    auto_titles = bool(opts.get("auto_titles", True))

    if min_documents < 1:
        raise ValueError("min_documents must be positive")

    protected = set(catalog) | set(blocked)
    for item in catalog.values():
        protected.update(entity_key(alias) for alias in item["aliases"])

    claims = defaultdict(lambda: defaultdict(set))
    rows = conn.execute("""
        SELECT
            d.doc_id,
            c.chunk_id,
            c.text
        FROM docs d
        JOIN chunks c ON c.doc_id = d.doc_id

        WHERE d.source = 'genshin_wiki'
          AND COALESCE(d.status, 1) = 1
          AND c.is_active = 1
          AND c.text IS NOT NULL

          AND (
              c.text LIKE '%alias %'
              OR c.text LIKE '%known as %'
              OR c.text LIKE '%title of %'
              OR c.text LIKE '%is titled %'
          )
    """)

    scanned = 0
    for doc_id, chunk_id, text in rows:
        scanned += 1
        sentences = re.split(r"(?<=[.!?])\s+|[\r\n]+", text,)
        for sentence in sentences:
            sentence = " ".join(sentence.split())
            match = NAME_CLAIM_PATTERN.fullmatch(sentence)
            if not match:
                continue

            owner = entity_key(match["who"])
            if catalog.get(owner, {}).get("type") not in PERSONS:
                continue

            cue = match["cue"]
            value = match["value"]
            key = entity_key(value)
            if not key or key == owner:
                continue

            if cue.endswith("alias"):
                kind = "alias"
            elif cue == "is also known as":
                kind = "review"
            else:
                kind = "title"

            claims[key][(owner, kind, value)].add((doc_id, chunk_id))

    aliases_added = 0
    titles_added = 0
    for key, group in sorted(claims.items()):
        for (owner, kind, value), refs in sorted(group.items()):
            support = len({doc_id for doc_id, _ in refs})

            if key in protected:
                status = "protected_name"
            elif len(group) > 1:
                status = "ambiguous_name_claim"
            elif support < min_documents:
                status = "insufficient_name_support"
            elif kind == "alias" and auto_aliases:
                catalog[owner]["aliases"].append(value)
                aliases_added += 1
                status = "auto_alias"
            elif kind == "title" and auto_titles:
                catalog[key] = {
                    "name": value,
                    "type": "title",
                    "aliases": [],
                }
                titles_added += 1
                status = "auto_title"
            else:
                status = "review_name"

            audit.append({
                "status": status,
                "owner": owner,
                "name": value,
                "kind": kind,
                "support": support,
                "evidence": sorted(refs)[:5],
            })

    log.info("[CATALOG] Name discovery scanned=%d claims=%d aliases=%d titles=%d", scanned, len(claims), aliases_added, titles_added,)

def generate_catalog(conn, seed_catalog, *, fandom_api: str | None = None, category_cache_ttl_hours: float = 170.0, name_discovery_cfg: dict | None = None,):
    catalog = {key: {**row, "aliases": list(row.get("aliases", [])),} for key, row in seed_catalog.items()}
    audit = []
    candidates = defaultdict(list)

    # Collect Fandom category evidence.
    if fandom_api:
        categories = discover_from_fandom_categories(fandom_api, cache_ttl_hours=category_cache_ttl_hours,)
        for kind, titles in categories.items():
            for title in sorted(set(titles)):
                key = entity_key(title)
                if not key:
                    continue

                candidates[key].append({
                    "name": title,
                    "type": kind,
                    "method": "category_membership",
                })

    blocked = set()
    # Specific entity types take priority over their parent types.
    parents = {
        "playable_character": "character",
        "npc": "character",
        "world_quest": "quest",
        "story_quest": "quest",
        "archon_quest": "quest",
        "boss": "enemy",
        "character_ascension_material": "material",
        "weapon_ascension_material": "material",
        "talent_material": "material",
    }

    for key, rows in sorted(candidates.items()):
        names = {row["name"] for row in rows}
        types = {row["type"] for row in rows if row["type"] is not None}
        # Remove redundant generic classifications.
        types -= {parents[t] for t in types if t in parents}
        name = min(names)
        if key in catalog:
            status = "covered_by_seed"
        elif len(names) > 1:
            status = "ambiguous_name"
        elif "/" in name or ":" in name:
            status = "review_title"
        elif not types or not types <= ALLOWED_ENTITY_TYPE_SET:
            status = "unclassified"
        elif len(types) > 1:
            status = "ambiguous_type"
        else:
            catalog[key] = {
                "name": name,
                "type": next(iter(types)),
                "aliases": [],
            }
            status = "auto_classified"

        if status in {
            "ambiguous_name",
            "ambiguous_type",
            "review_title",
        }:
            blocked.add(key)

        for row in rows:
            row.setdefault("method", "lead_definition")

            audit.append({
                **row,
                "status": status,
                "candidate_key": key,
            })

    discover_names(conn, catalog, audit, blocked, name_discovery_cfg or {},)
    resolve_aliases(catalog, audit, blocked)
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

    fandom_cfg = ccfg.get("fandom_categories", {}) or {}
    fandom_api: str | None = None
    if fandom_cfg.get("enabled", True):
        for source in cfg.get("sources", []) or []:
            if source.get("name") == "genshin_wiki" and source.get("api"):
                fandom_api = str(source["api"])
                break
        cache_ttl = float(fandom_cfg.get("cache_ttl_hours", 170.0))
        log.info("[CATALOG] Fandom category discovery enabled api=%s cache_ttl_hours=%.1f", fandom_api, cache_ttl)
        if fandom_api is None:
            fandom_api = str(fandom_cfg.get("api_url") or "https://genshin-impact.fandom.com/api.php")
        log.info("[CATALOG] Fandom category discovery enabled api=%s", fandom_api)
    else:
        cache_ttl = 0.0
        log.info("[CATALOG] Fandom category discovery disabled")

    previous_factory = conn.row_factory
    try:
        conn.row_factory = sqlite3.Row
        catalog, audit = generate_catalog(conn, seed_catalog, fandom_api=fandom_api, category_cache_ttl_hours=cache_ttl, name_discovery_cfg=ccfg.get("name_discovery", {}) or {},)
    finally:
        conn.row_factory = previous_factory

    if not catalog:
        raise RuntimeError("Generated entity catalog is empty")

    gliner_cfg = ccfg.get("gliner", {}) or {}
    gliner_summary = suggest_types(conn, audit, gliner_cfg,)
    if (gliner_summary.get("enabled") and gliner_summary.get("mode") == "discovery"):
        if gliner_summary["deferred"] == 0:
            apply_discovery(catalog, audit, gliner_cfg,)
        else:
            log.info("[GLINER] Discovery incomplete. New entity promotion deferred.")

    export_audit(audit, audit_path)
    preserve_catalog = (gliner_cfg.get("auto_promote", False) and gliner_summary.get("deferred", 0) > 0 and output_path.exists())
    if preserve_catalog:
        log.warning("[CATALOG] Preserving previous catalog until GLiNER discovery completes")
    else:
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
