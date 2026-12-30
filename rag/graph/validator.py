from .ontology import ALLOWED_RELATION_TYPE_SET

# ─── Type sets ────────────────────────────────────────────────────────
PERSONS = {
    "character", "playable_character", "npc", "human",
    "deity", "archon", "adeptus", "spirit", "incarnation",
    "persona",
}
ORGS = {
    "organization", "faction", "affiliation", "nation", "government",
    "military", "clan", "family", "tribe", "guild", "company",
    "academy", "religion", "cult",
}
PLACES = {
    "world", "realm", "region", "subregion", "area", "location",
    "city", "village", "settlement", "landmark", "point_of_interest",
    "domain", "dungeon", "ruin", "temple", "palace", "building",
    "island", "mountain", "forest", "river", "lake", "sea",
}
NATIONS = {"nation"}
WEAPONS_AND_GEAR = {
    "weapon", "weapon_type", "artifact", "artifact_set", "artifact_piece",
    "gadget", "tool", "equipment",
}
ITEMS_AND_MATERIALS = {
    "item", "material", "resource", "ore", "plant", "ingredient",
    "local_specialty", "enemy_drop", "character_ascension_material",
    "weapon_ascension_material", "talent_material",
    "food", "dish", "recipe", "special_dish",
    "currency", "collectible", "key_item", "sigil", "token",
    "chest", "oculus",
}
QUESTS_AND_EVENTS = {
    "quest", "archon_quest", "story_quest", "world_quest",
    "commission", "hangout_event", "quest_series", "quest_chapter",
    "story_chapter", "event", "event_series", "activity",
    "challenge", "trial", "game_mode",
}
ELEMENTS = {"element"}
REACTIONS = {
    "elemental_reaction",
}
REACTION_FAMILIES = {
    "reaction_family",
    "reaction_category",
}
REACTION_EFFECTS = {
    "reaction_effect",
    "reaction_modifier",
    "reaction_damage",
    "reaction_trigger",
    "reaction_conversion",
    "combat_effect",
    "field_effect",
    "passive_effect",
    "summon",
    "elemental_construct",
}
ELEMENTAL_SYSTEMS = {
    "elemental_aura",
    "elemental_application",
    "elemental_infusion",
    "elemental_gauge",
    "elemental_resonance",
    "elemental_absorption",
    "elemental_shield",
}
COMBAT_SYSTEMS = {
    "combat_mechanic",
    "combat_field",
    "combat_resource",
    "combat_stack",
    "combat_state",
    "special_mechanic",
    "resource_meter",
    "stance",
    "transformation_state",
    "regional_mechanic",
    "gameplay_system",
    "progression_system",
    "reaction_requirement",
}
ABILITIES = {
    "talent", "skill", "ability", "constellation", "ascension",
    "stat", "buff", "debuff", "attack", "status_effect",
    "vision", "delusion", "gnosis", "curse", "blessing",
    "elemental_skill", "elemental_burst", "passive_talent",
    "normal_attack", "charged_attack", "plunging_attack",
}
POWER_SOURCES = {
    "power_source",
    "regional_power",
    "vision",
    "delusion",
    "gnosis",
}
CONDITIONS = {
    "reaction_condition",
    "activation_condition",
    "party_requirement",
    "character_requirement",
    "passive_requirement",
    "team_state",
    "aura_state",
}
VERSIONS = {
    "game_version",
    "game_update",
}
VERSIONED_ENTITIES = (
    PERSONS
    | REACTIONS
    | REACTION_FAMILIES
    | ABILITIES
    | COMBAT_SYSTEMS
    | POWER_SOURCES
    | WEAPONS_AND_GEAR
    | QUESTS_AND_EVENTS
    | ITEMS_AND_MATERIALS
    | PLACES
    | {
        "character_passive",
        "reaction_rule",
        "enemy",
        "boss",
    }
)
DAMAGE_TYPES = {
    "damage_type",
    "reaction_damage",
    "damage_instance",
    "damage_multiplier",
    "damage_modifier",
    "damage_conversion",
    "damage_bonus",
    "damage_reduction",
    "damage_absorption",
}
RESOURCES = {
    "combat_resource",
    "resource_meter",
    "combat_stack",
    "elemental_particle",
    "elemental_orb",
    "elemental_core",
}
COMBAT_SOURCES = (
    PERSONS
    | ABILITIES
    | REACTIONS
    | REACTION_EFFECTS
    | COMBAT_SYSTEMS
    | WEAPONS_AND_GEAR
    | {
        "enemy",
        "boss",
        "monster",
        "summon",
        "elemental_construct",
    }
)
HISTORICAL = {
    "historical_event", "war", "battle", "incident",
    "era", "period", "dynasty", "civilization",
}
MEDIA = {
    "soundtrack", "song", "album", "cutscene", "trailer",
    "voice_line", "outfit", "namecard",
}
DOCUMENTS = {
    "book", "book_series", "document", "letter", "note",
    "diary", "record", "inscription", "text",
}
CONCEPTS = {
    "title", "role", "occupation", "rank", "concept",
    "ideology", "law", "language", "script",
}
IDENTITY_NAMES = {
    "title", "epithet", "former_name",
    "codename", "honorific", 
}
ROLES = {
    "role", "player_role",
    "occupation", "rank",
}
FORMS = {
    "alternate_form", "character_form", "elemental_form",
    "transformation", "combat_stance",
}
CREATABLE = (
    PERSONS | ORGS | PLACES | ITEMS_AND_MATERIALS | WEAPONS_AND_GEAR
    | ABILITIES | QUESTS_AND_EVENTS | DOCUMENTS | HISTORICAL | MEDIA
    | CONCEPTS
)

RELATION_CONSTRAINTS: dict[str, tuple[set[str], set[str]]] = {
    # ── Family / kinship ──────────────────────────────────────────────
    "PARENT_OF":         (PERSONS | {"family"}, PERSONS | {"family"}),
    "CHILD_OF":          (PERSONS | {"family"}, PERSONS | {"family"}),
    "SIBLING_OF":        (PERSONS | {"family"}, PERSONS | {"family"}),
    "SPOUSE_OF":         (PERSONS | {"family"}, PERSONS | {"family"}),
    "ANCESTOR_OF":       (PERSONS | {"family"}, PERSONS | {"family"}),
    "DESCENDANT_OF":     (PERSONS | {"family"}, PERSONS | {"family"}),
    "RELATIVE_OF":       (PERSONS | {"family"}, PERSONS | {"family"}),
    "ADOPTED_BY":        (PERSONS, PERSONS),
    "GUARDIAN_OF":       (PERSONS | ORGS, PERSONS),
    "WARD_OF":           (PERSONS, PERSONS | ORGS),

    # ── Social / personal ────────────────────────────────────────────
    "FRIEND_OF":         (PERSONS, PERSONS),
    "ALLY_OF":           (PERSONS | ORGS, PERSONS | ORGS),
    "ENEMY_OF":          (PERSONS | ORGS, PERSONS | ORGS),
    "RIVAL_OF":          (PERSONS | ORGS, PERSONS | ORGS),
    "COMPANION_OF":      (PERSONS, PERSONS),
    "ACQUAINTANCE_OF":   (PERSONS, PERSONS),
    "PARTNER_OF":        (PERSONS | ORGS, PERSONS | ORGS),
    "LOVER_OF":          (PERSONS, PERSONS),
    "TRUSTS":            (PERSONS, PERSONS | ORGS),
    "DISLIKES":          (PERSONS, PERSONS | ORGS | CREATABLE),
    "RESPECTS":          (PERSONS, PERSONS),
    "FEARS":             (PERSONS, PERSONS | CREATABLE),
    "BETRAYED":          (PERSONS | ORGS, PERSONS | ORGS),

    # ── Teaching / mentorship ────────────────────────────────────────
    "MENTOR_OF":         (PERSONS, PERSONS),
    "TEACHER_OF":        (PERSONS, PERSONS),
    "STUDENT_OF":        (PERSONS, PERSONS),
    "DISCIPLE_OF":       (PERSONS, PERSONS),
    "MASTER_OF":         (PERSONS, PERSONS | CREATABLE),
    "SLAVE_OF":          (PERSONS, PERSONS),
    "ENVOY_OF":          (PERSONS, PERSONS | ORGS),

    # ── Organization / command / leadership ──────────────────────────
    "COMMANDS":          (PERSONS | ORGS, ORGS | PERSONS),
    "COMMANDED_BY":      (ORGS | PERSONS, PERSONS | ORGS),
    "SUBORDINATE_OF":    (PERSONS | ORGS, PERSONS | ORGS),
    "SUPERVISES":        (PERSONS | ORGS, PERSONS | ORGS),
    "GOVERNS":           (PERSONS | ORGS, ORGS | PLACES | NATIONS),
    "GOVERNED_BY":       (ORGS | PLACES | NATIONS, PERSONS | ORGS),
    "REPRESENTS":        (PERSONS, ORGS),
    "REPRESENTED_BY":    (ORGS, PERSONS),
    "APPOINTED_BY":      (PERSONS, PERSONS | ORGS),
    "MEMBER_OF":         (PERSONS, ORGS),
    "LEADER_OF":         (PERSONS, ORGS | NATIONS),
    "FOUNDER_OF":        (PERSONS, ORGS | NATIONS),
    "AFFILIATED_WITH":   (PERSONS | ORGS, ORGS | PERSONS),
    "SERVES":            (PERSONS, PERSONS | ORGS),
    "WORKS_FOR":         (PERSONS, ORGS | PERSONS),
    "EMPLOYED_BY":       (PERSONS, PERSONS | ORGS),
    "EMPLOYS":           (PERSONS | ORGS, PERSONS),
    "HOLDS_POSITION":    (PERSONS, CONCEPTS | ORGS),
    "SUCCEEDED_BY":      (PERSONS | ORGS, PERSONS | ORGS),
    "RULES":             (PERSONS | ORGS, PLACES | NATIONS),
    "PROTECTS":          (PERSONS | ORGS, PERSONS | ORGS | PLACES),

    # ── Creation / ownership / wielding ──────────────────────────────
    "CREATED":           (PERSONS | ORGS, CREATABLE),
    "CREATED_BY":        (CREATABLE, PERSONS | ORGS),
    "OWNS":              (PERSONS | ORGS, CREATABLE),
    "OWNED_BY":          (CREATABLE, PERSONS | ORGS),
    "WIELDS":            (PERSONS, WEAPONS_AND_GEAR | CREATABLE),
    "WIELDED_BY":        (WEAPONS_AND_GEAR | CREATABLE, PERSONS),
    "CARRIES":           (PERSONS, ITEMS_AND_MATERIALS | WEAPONS_AND_GEAR),
    "CARRIED_BY":        (ITEMS_AND_MATERIALS | WEAPONS_AND_GEAR, PERSONS),
    "USES":              (PERSONS, CREATABLE | WEAPONS_AND_GEAR | ITEMS_AND_MATERIALS),
    "USED_BY":           (CREATABLE | WEAPONS_AND_GEAR | ITEMS_AND_MATERIALS, PERSONS),
    "FORGED":            (PERSONS | ORGS, CREATABLE | WEAPONS_AND_GEAR),
    "FORGED_BY":         (CREATABLE | WEAPONS_AND_GEAR, PERSONS | ORGS),
    "INVENTED":          (PERSONS | ORGS, CREATABLE),
    "INVENTED_BY":       (CREATABLE, PERSONS | ORGS),
    "BUILT":             (PERSONS | ORGS, CREATABLE | PLACES),
    "BUILT_BY":          (CREATABLE | PLACES, PERSONS | ORGS),
    "DISCOVERED":        (PERSONS | ORGS, CREATABLE | PLACES),
    "DISCOVERED_BY":     (CREATABLE | PLACES, PERSONS | ORGS),

    # ── Weapons / food / recommendations (new types) ─────────────────
    "HAS_SIGNATURE_WEAPON": (PERSONS, WEAPONS_AND_GEAR),
    "SIGNATURE_WEAPON_OF":  (WEAPONS_AND_GEAR, PERSONS),
    "HAS_SPECIALTY":        (PERSONS, ITEMS_AND_MATERIALS | {"food", "dish", "special_dish"}),
    "SPECIALTY_OF":         (ITEMS_AND_MATERIALS | {"food", "dish", "special_dish"}, PERSONS),
    "RECOMMENDED_FOR":      (WEAPONS_AND_GEAR | CREATABLE, PERSONS),
    "RECOMMENDS":           (PERSONS, WEAPONS_AND_GEAR | CREATABLE),

    # ── Location / residence / travel ────────────────────────────────
    "LOCATED_IN":        (PLACES, PLACES),
    "RESIDES_IN":        (PERSONS, PLACES),
    "LIVES_IN":          (PERSONS, PLACES),
    "ORIGINATES_FROM":   (PERSONS | ORGS | CREATABLE, PLACES | ORGS),
    "PART_OF":           (CREATABLE | PLACES, CREATABLE | PLACES | ORGS),
    "CONTAINS":          (PLACES | CREATABLE, CREATABLE | PLACES),
    "NEAR":              (PLACES, PLACES),
    "BORDERS":           (PLACES, PLACES),
    "CONNECTED_TO":      (PLACES | CREATABLE, PLACES | CREATABLE),
    "TRAVELS_TO":        (PERSONS, PLACES),
    "BORN_IN":           (PERSONS, PLACES),
    "DIED_IN":           (PERSONS, PLACES),
    "VISITED":           (PERSONS, PLACES),

    # ── Combat ────────────────────────────────────────────────────────
    "FOUGHT":            (PERSONS | ORGS, PERSONS | ORGS | CREATABLE),
    "DEFEATED":          (PERSONS | ORGS, PERSONS | ORGS | CREATABLE),
    "KILLED":            (PERSONS | ORGS, PERSONS | ORGS | CREATABLE),
    "OPPOSES":           (PERSONS | ORGS, PERSONS | ORGS | CREATABLE),
    "ATTACKED":          (PERSONS | ORGS, PERSONS | ORGS | PLACES | CREATABLE),
    "DEFENDED":          (PERSONS | ORGS, PERSONS | ORGS | PLACES | CREATABLE),
    "SAVED":             (PERSONS | ORGS, PERSONS | ORGS | PLACES),
    "CAPTURED":          (PERSONS | ORGS, PERSONS | ORGS | PLACES),
    "IMPRISONED":        (PERSONS | ORGS, PERSONS | ORGS | PLACES),
    "ESCAPED_FROM":      (PERSONS, PERSONS | ORGS | PLACES),
    "SEALED":            (PERSONS | ORGS, PERSONS | ORGS | CREATABLE),
    "SEALED_BY":         (PERSONS | ORGS | CREATABLE, PERSONS | ORGS),
    "DESTROYED":         (PERSONS | ORGS, PERSONS | ORGS | PLACES | CREATABLE),
    "DESTROYED_BY":      (PERSONS | ORGS | PLACES | CREATABLE, PERSONS | ORGS),

    # ── Religion ──────────────────────────────────────────────────────
    "WORSHIPS":          (PERSONS, PERSONS),
    "WORSHIPPED_BY":     (PERSONS, PERSONS | ORGS),

    # ── Elemental / supernatural ─────────────────────────────────────
    "USES_ELEMENT":            (PERSONS, ELEMENTS),
    "ASSOCIATED_WITH_ELEMENT": (PERSONS | ORGS | CREATABLE, ELEMENTS),
    "GRANTS_ELEMENT":          (PERSONS | CREATABLE | ELEMENTS, ELEMENTS | PERSONS),
    "RESONATES_WITH":          (PERSONS | ELEMENTS, ELEMENTS),
    "HAS_VISION":              (PERSONS, {"vision"}),
    "HAS_DELUSION":            (PERSONS, {"delusion"}),
    "HAS_GNOSIS":              (PERSONS, {"gnosis"}),

    # Elemental reactions
    "BELONGS_TO_REACTION_FAMILY": (
        REACTIONS,
        REACTION_FAMILIES,
    ),

    "REACTION_VARIANT_OF": (
        REACTIONS,
        REACTIONS,
    ),

    "REQUIRES_ELEMENT": (
        REACTIONS | COMBAT_SYSTEMS,
        ELEMENTS,
    ),

    "REQUIRES_AURA": (
        REACTIONS | ABILITIES,
        ELEMENTS | {"elemental_aura"},
    ),

    "TRIGGERED_BY_ELEMENT": (
        REACTIONS,
        ELEMENTS,
    ),

    "ENABLES_REACTION": (
        COMBAT_SOURCES,
        REACTIONS | REACTION_FAMILIES,
    ),

    "DISABLES_REACTION": (
        COMBAT_SOURCES,
        REACTIONS | REACTION_FAMILIES,
    ),

    "TRIGGERS_REACTION": (
        COMBAT_SOURCES,
        REACTIONS,
    ),

    "CONVERTS_REACTION": (
        REACTIONS,
        REACTIONS,
    ),

    "ENHANCES_REACTION": (
        COMBAT_SOURCES,
        REACTIONS | REACTION_FAMILIES,
    ),

    "MODIFIES_REACTION": (
        COMBAT_SOURCES,
        REACTIONS | REACTION_FAMILIES,
    ),

    "GENERATES_EFFECT": (
        COMBAT_SOURCES,
        REACTION_EFFECTS | COMBAT_SYSTEMS,
    ),

    "GENERATES_FIELD": (
        COMBAT_SOURCES,
        {"combat_field", "field_effect"},
    ),

    "GENERATES_CORE": (
        COMBAT_SOURCES,
        {"elemental_core"},
    ),

    "CONSUMES_AURA": (
        COMBAT_SOURCES,
        ELEMENTS | {"elemental_aura"},
    ),

    "APPLIES_AURA": (
        COMBAT_SOURCES,
        ELEMENTS | {"elemental_aura"},
    ),

    # Combat mechanics
    "DEALS_DAMAGE_TYPE": (
        COMBAT_SOURCES,
        DAMAGE_TYPES,
    ),

    "SCALES_WITH": (
        COMBAT_SOURCES | DAMAGE_TYPES,
        {"stat"} | RESOURCES,
    ),

    "INCREASES_DAMAGE": (
        COMBAT_SOURCES,
        DAMAGE_TYPES | ABILITIES | REACTIONS,
    ),

    "REDUCES_DAMAGE": (
        COMBAT_SOURCES,
        DAMAGE_TYPES | ABILITIES,
    ),

    "REDUCES_RESISTANCE": (
        COMBAT_SOURCES,
        ELEMENTS | {"stat", "resistance_reduction"},
    ),

    "REDUCES_DEFENSE": (
        COMBAT_SOURCES,
        {"stat", "defense_reduction"},
    ),

    "GRANTS_BUFF": (
        COMBAT_SOURCES,
        {"buff"} | REACTION_EFFECTS,
    ),

    "APPLIES_DEBUFF": (
        COMBAT_SOURCES,
        {"debuff", "status_effect"},
    ),

    "GENERATES_ENERGY": (
        COMBAT_SOURCES,
        RESOURCES | {"energy_generation"},
    ),

    "CONSUMES_RESOURCE": (
        COMBAT_SOURCES,
        RESOURCES,
    ),

    "GENERATES_RESOURCE": (
        COMBAT_SOURCES,
        RESOURCES,
    ),

    "GRANTS_STACK": (
        COMBAT_SOURCES,
        {"combat_stack"},
    ),

    "CONSUMES_STACK": (
        COMBAT_SOURCES,
        {"combat_stack"},
    ),

    "CREATES_SHIELD": (
        COMBAT_SOURCES,
        {"shield_effect", "elemental_shield"},
    ),

    "SUMMONS": (
        COMBAT_SOURCES,
        {"summon", "creature", "elemental_construct"},
    ),

    "ENHANCES_SKILL": (
        COMBAT_SOURCES,
        {"skill", "elemental_skill"},
    ),

    "ENHANCES_BURST": (
        COMBAT_SOURCES,
        {"elemental_burst"},
    ),

    "REQUIRES_MECHANIC": (
        COMBAT_SOURCES,
        COMBAT_SYSTEMS | ELEMENTAL_SYSTEMS,
    ),

    "ENABLES_MECHANIC": (
        COMBAT_SOURCES,
        COMBAT_SYSTEMS | ELEMENTAL_SYSTEMS,
    ),

    # Conditional combat
    "HAS_POWER_SOURCE": (
        PERSONS,
        POWER_SOURCES,
    ),

    "HAS_PASSIVE": (
        PERSONS,
        {"character_passive", "passive_talent"},
    ),

    "REQUIRES_PASSIVE": (
        REACTIONS | COMBAT_SYSTEMS,
        {"character_passive", "passive_talent"},
    ),

    "REQUIRES_CHARACTER": (
        REACTIONS | COMBAT_SYSTEMS | CONDITIONS,
        PERSONS,
    ),

    "REQUIRES_TEAM_STATE": (
        REACTIONS | COMBAT_SYSTEMS,
        {"team_state"},
    ),

    "REQUIRES_PARTY_ENABLER": (
        {"reaction_rule"} | CONDITIONS,
        REACTIONS,
    ),

    "ENABLES_CONVERSION": (
        PERSONS | ABILITIES | {"character_passive"},
        REACTIONS,
    ),

    "REQUIRES_CONDITION": (
        REACTIONS | COMBAT_SYSTEMS | ABILITIES,
        CONDITIONS,
    ),

    # Versioning
    "INTRODUCED_IN": (
        VERSIONED_ENTITIES,
        VERSIONS,
    ),

    "MODIFIED_IN": (
        VERSIONED_ENTITIES,
        VERSIONS,
    ),

    "REMOVED_IN": (
        VERSIONED_ENTITIES,
        VERSIONS,
    ),

    "AVAILABLE_SINCE": (
        VERSIONED_ENTITIES,
        VERSIONS,
    ),

    "REPLACED_BY": (
        VERSIONED_ENTITIES,
        VERSIONED_ENTITIES,
    ),

    # ── Quest / event ────────────────────────────────────────────────
    "PARTICIPATED_IN":   (PERSONS | ORGS, QUESTS_AND_EVENTS | HISTORICAL),
    "INVOLVED_IN":       (PERSONS | ORGS, QUESTS_AND_EVENTS | HISTORICAL | CREATABLE),
    "APPEARS_IN":        (PERSONS | ORGS | CREATABLE | PLACES,
                          QUESTS_AND_EVENTS | MEDIA | CREATABLE),
    "FEATURED_IN":       (PERSONS | ORGS | CREATABLE, QUESTS_AND_EVENTS | MEDIA),
    "STARTS_QUEST":      (PERSONS | CREATABLE, QUESTS_AND_EVENTS),
    "REWARDS":           (QUESTS_AND_EVENTS | PERSONS,
                          CREATABLE | ITEMS_AND_MATERIALS | WEAPONS_AND_GEAR),
    "REWARDED_BY":       (CREATABLE | ITEMS_AND_MATERIALS | WEAPONS_AND_GEAR,
                          QUESTS_AND_EVENTS | PERSONS),
    "UNLOCKS":           (QUESTS_AND_EVENTS | CREATABLE,
                          QUESTS_AND_EVENTS | CREATABLE | WEAPONS_AND_GEAR),
    "UNLOCKED_BY":       (QUESTS_AND_EVENTS | CREATABLE | WEAPONS_AND_GEAR,
                          QUESTS_AND_EVENTS | CREATABLE),
    "REQUIRED_FOR":      (CREATABLE | ITEMS_AND_MATERIALS | WEAPONS_AND_GEAR,
                          QUESTS_AND_EVENTS | CREATABLE | WEAPONS_AND_GEAR),
    "REQUIRED_BY":       (QUESTS_AND_EVENTS | CREATABLE | WEAPONS_AND_GEAR,
                          CREATABLE | ITEMS_AND_MATERIALS | WEAPONS_AND_GEAR),
    "TAKES_PLACE_IN":    (QUESTS_AND_EVENTS | HISTORICAL, PLACES),
    "OCCURRED_IN":       (HISTORICAL | QUESTS_AND_EVENTS, PLACES),
    "OCCURRED_DURING":   (HISTORICAL | QUESTS_AND_EVENTS,
                          HISTORICAL | QUESTS_AND_EVENTS | PLACES),
    "TRIGGERS":          (QUESTS_AND_EVENTS | PERSONS | CREATABLE,
                          QUESTS_AND_EVENTS | CREATABLE | HISTORICAL),
    "TRIGGERED_BY":      (QUESTS_AND_EVENTS | CREATABLE | HISTORICAL,
                          QUESTS_AND_EVENTS | PERSONS | CREATABLE),

    # ── Chronology / causality ───────────────────────────────────────
    "PRECEDES":          (QUESTS_AND_EVENTS | HISTORICAL | CREATABLE,
                          QUESTS_AND_EVENTS | HISTORICAL | CREATABLE),
    "FOLLOWS":           (QUESTS_AND_EVENTS | HISTORICAL | CREATABLE,
                          QUESTS_AND_EVENTS | HISTORICAL | CREATABLE),
    "CONTEMPORARY_OF":   (QUESTS_AND_EVENTS | HISTORICAL | PERSONS,
                          QUESTS_AND_EVENTS | HISTORICAL | PERSONS),
    "CAUSES":            (QUESTS_AND_EVENTS | HISTORICAL | PERSONS | CREATABLE,
                          QUESTS_AND_EVENTS | HISTORICAL | CREATABLE),
    "CAUSED_BY":         (QUESTS_AND_EVENTS | HISTORICAL | CREATABLE,
                          QUESTS_AND_EVENTS | HISTORICAL | PERSONS | CREATABLE),
    "RESULTED_IN":       (QUESTS_AND_EVENTS | HISTORICAL | CREATABLE,
                          QUESTS_AND_EVENTS | HISTORICAL | CREATABLE),
    "SUCCESSOR_OF":      (PERSONS | ORGS | QUESTS_AND_EVENTS | HISTORICAL,
                          PERSONS | ORGS | QUESTS_AND_EVENTS | HISTORICAL),
    "PREDECESSOR_OF":    (PERSONS | ORGS | QUESTS_AND_EVENTS | HISTORICAL,
                          PERSONS | ORGS | QUESTS_AND_EVENTS | HISTORICAL),

    # ── Crafting / materials ─────────────────────────────────────────
    "MATERIAL_FOR":      (ITEMS_AND_MATERIALS,
                          CREATABLE | WEAPONS_AND_GEAR | ITEMS_AND_MATERIALS),
    "CRAFTED_FROM":      (CREATABLE | WEAPONS_AND_GEAR | ITEMS_AND_MATERIALS,
                          ITEMS_AND_MATERIALS),
    "CRAFTS_INTO":       (ITEMS_AND_MATERIALS,
                          CREATABLE | WEAPONS_AND_GEAR | ITEMS_AND_MATERIALS),
    "OBTAINED_FROM":     (CREATABLE | ITEMS_AND_MATERIALS | WEAPONS_AND_GEAR,
                          PERSONS | ORGS | PLACES | QUESTS_AND_EVENTS),
    "DROPPED_BY":        (CREATABLE | ITEMS_AND_MATERIALS | WEAPONS_AND_GEAR,
                          PERSONS | CREATABLE),
    "PURCHASED_FROM":    (CREATABLE | ITEMS_AND_MATERIALS | WEAPONS_AND_GEAR,
                          PERSONS | ORGS | PLACES),
    "SOLD_BY":           (CREATABLE | ITEMS_AND_MATERIALS | WEAPONS_AND_GEAR,
                          PERSONS | ORGS | PLACES),
    "USED_FOR":          (CREATABLE | ITEMS_AND_MATERIALS | WEAPONS_AND_GEAR,
                          CREATABLE | ITEMS_AND_MATERIALS | WEAPONS_AND_GEAR
                          | QUESTS_AND_EVENTS),

    # ── Progression / talents ────────────────────────────────────────
    "ASCENDS":           (PERSONS, PERSONS),
    "USED_TO_ASCEND":    (ITEMS_AND_MATERIALS | CREATABLE, PERSONS),
    "UPGRADES_TALENT":   (ITEMS_AND_MATERIALS | CREATABLE, ABILITIES | PERSONS),
    "HAS_TALENT":        (PERSONS, ABILITIES),
    "HAS_CONSTELLATION": (PERSONS, ABILITIES),
    "USES_WEAPON_TYPE":  (PERSONS, {"weapon_type"}),

    # ── Identity ──────────────────────────────────────────────────────
    "IDENTITY_OF": (
        PERSONS | CREATABLE,
        PERSONS | CREATABLE,
    ),

    "KNOWN_AS": (
        PERSONS | ORGS | CREATABLE,
        PERSONS | ORGS | CONCEPTS | IDENTITY_NAMES,
    ),

    "HAS_TITLE": (
        PERSONS | ORGS,
        {"title", "honorific", "rank"},
    ),

    "FORM_OF": (
        PERSONS | FORMS | CREATABLE,
        PERSONS | FORMS | CREATABLE,
    ),

    "INCARNATION_OF": (
        PERSONS,
        PERSONS,
    ),

    "CREATION_OF": (
        PERSONS | CREATABLE,
        PERSONS | ORGS,
    ),

    "CAN_BE": (
        PERSONS,
        PERSONS | ROLES,
    ),

    "HAS_ROLE": (
        PERSONS,
        ROLES,
    ),

    "HAS_EPITHET": (
        PERSONS | ORGS,
        {"epithet", "title"},
    ),

    "HAS_CODENAME": (
        PERSONS | ORGS,
        {"codename"},
    ),

    "FORMERLY_KNOWN_AS": (
        PERSONS | ORGS | PLACES,
        PERSONS | ORGS | PLACES | IDENTITY_NAMES,
    ),

    "TRANSFORMS_INTO": (
        PERSONS | FORMS,
        PERSONS | FORMS,
    ),

    "ALTERNATE_FORM_OF": (
        PERSONS | FORMS,
        PERSONS | FORMS,
    ),

    # ── Generic fallback ─────────────────────────────────────────────
    "ASSOCIATED_WITH":   (PERSONS | ORGS | CREATABLE | PLACES,
                          PERSONS | ORGS | CREATABLE | PLACES),
    "RELATED_TO":        (PERSONS | ORGS | CREATABLE | PLACES,
                          PERSONS | ORGS | CREATABLE | PLACES),
}

def valid_relation(source: dict, relation: str, target: dict) -> bool:
    if relation not in ALLOWED_RELATION_TYPE_SET:
        return False
    if relation not in RELATION_CONSTRAINTS:
        return False
    source_types, target_types = RELATION_CONSTRAINTS[relation]
    return source["type"] in source_types and target["type"] in target_types