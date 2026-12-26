import yaml

from pathlib import Path
from .utils_graph import entity_key
from .ontology import ALLOWED_ENTITY_TYPE_SET, ALLOWED_RELATION_TYPE_SET

def catalog_path(cfg: dict) -> Path:
    graph_dir = Path(__file__).resolve().parent
    ecfg = cfg.get("neo4j", {}).get("entity_catalog", {}) or {}
    value = ecfg.get("path", "entities.generated.yaml")
    return (graph_dir / value).resolve()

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
        for alias in (name, *aliases):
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