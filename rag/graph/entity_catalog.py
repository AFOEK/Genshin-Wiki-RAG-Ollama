import yaml

from pathlib import Path
from .utils_graph import entity_key
from .ontology import ALLOWED_ENTITY_TYPE_SET

def catalog_path(cfg: dict) -> Path:
    graph_dir = Path(__file__).resolve().parent
    ecfg = cfg.get("neo4j", {}).get("entity_catalog", {}) or {}
    value = ecfg.get("path", "entities.generated.yaml")
    return (graph_dir / value).resolve()

def resolve_aliases(catalog: dict, audit: list[dict], blocked: set[str] | None = None) -> None:
    if blocked is None:
        blocked = set()
    claims = {}
    for key, row in catalog.items():
        aliases = row.get("aliases", [])
        if not isinstance(aliases, list):
            raise ValueError(f"Expected an alias list for {key}")

        for alias in aliases:
            if not isinstance(alias, str) or not entity_key(alias):
                raise ValueError(f"Invalid alias for {key}: {alias!r}")

            alias = " ".join(alias.split())
            alias_key = entity_key(alias)
            claims.setdefault(alias_key, {}).setdefault(key, set()).add(alias)

        row["aliases"] = []

    for alias_key, owners in sorted(claims.items()):
        # Explicit spelling variants of the same entity.
        if alias_key in catalog and set(owners) == {alias_key}:
            catalog[alias_key]["aliases"].extend(sorted(owners[alias_key] - {catalog[alias_key]["name"]}))
            continue

        # Never allow an alias to silently claim another entity.
        if (alias_key in catalog or alias_key in blocked or len(owners) > 1):
            audit.append({
                "status": ("canonical_collision" if alias_key in catalog else "ambiguous_alias"),
                "alias_key": alias_key,
                "owners": sorted(owners),
                "forms": sorted({alias for forms in owners.values() for alias in forms}),
            })
            continue

        key, forms = next(iter(owners.items()))
        catalog[key]["aliases"].extend(sorted(forms))

def install_catalog(nlp, path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    catalog = {}
    seen_patterns = {}
    patterns = []

    for row in data["entities"]:
        name = row["name"].strip()
        key = entity_key(name)
        entity_type = row["type"]
        aliases = row.get("aliases", [])

        if not key or key in catalog:
            raise ValueError(f"Duplicate or empty entity name: {name}")

        if entity_type not in ALLOWED_ENTITY_TYPE_SET:
            raise ValueError(f"Invalid entity type: {entity_type}")

        catalog[key] = {
            "name": name,
            "type": entity_type,
            "aliases": aliases,
        }

    audit = []
    resolve_aliases(catalog, audit,)
    if audit:
        raise ValueError(f"Rebuild catalog. Unresolved alias: {audit[0]}")

    for key, row in catalog.items():
        for alias in (row["name"], *row["aliases"]):
            token_key = tuple(token.text for token in nlp.make_doc(alias))
            if not token_key:
                raise ValueError(f"Empty alias: {alias}")

            previous = seen_patterns.get(token_key)
            if previous is not None:
                if previous != key:
                    raise ValueError(f"Ambiguous alias: {alias} (previously mapped to {previous})")
                continue

            seen_patterns[token_key] = key
            patterns.append({"label": key, "pattern": alias, "id": key})

    if not catalog:
        raise ValueError("No entities found in the catalog")

    ruler = nlp.add_pipe("entity_ruler", config={"phrase_matcher_attr": "ORTH"})
    ruler.add_patterns(patterns)
    return catalog