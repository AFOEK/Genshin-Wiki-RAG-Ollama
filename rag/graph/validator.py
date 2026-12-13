from .ontology import ALLOWED_RELATION_TYPE_SET

PEOPLE = {
    "character", "playable_character",
    "npc", "human", "deity",
    "archon", "adeptus",
}

ORGANIZATIONS = {
    "organization", "faction",
    "guild", "military", "clan",
}

PLACES = {
    "location", "region", "nation",
    "city", "village", "area",
    "subregion", "landmark",
}

CREATABLE = PEOPLE | {
    "construct", "item", "weapon",
    "building", "artifact",
}

RELATION_CONSTRAINTS = {
    "CREATED": (
        PEOPLE | ORGANIZATIONS,
        CREATABLE,
    ),

    "MEMBER_OF": (
        PEOPLE,
        ORGANIZATIONS,
    ),

    "SIBLING_OF": (
        PEOPLE,
        PEOPLE,
    ),

    "LOCATED_IN": (
        PLACES,
        PLACES,
    ),

    "RESIDES_IN": (
        PEOPLE,
        PLACES,
    ),

    "USES_ELEMENT": (
        PEOPLE,
        {"element"},
    ),

    "USES_WEAPON_TYPE": (
        PEOPLE,
        {"weapon_type"},
    ),
}

def valid_relation(source: dict, relation: str, target: dict) -> bool:
    if relation not in ALLOWED_RELATION_TYPE_SET:
        return False

    if relation not in RELATION_CONSTRAINTS:
        return False

    source_type, target_type = RELATION_CONSTRAINTS[relation]
    return source["type"] in source_type and target["type"] in target_type