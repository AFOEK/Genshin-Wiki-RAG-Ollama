ALLOWED_ENTITY_TYPES = {
    # -------------------------------------------------------------------------
    # People / sentient beings
    # -------------------------------------------------------------------------
    "character",
    "playable_character",
    "npc",
    "deity",
    "archon",
    "adeptus",
    "spirit",
    "human",
    "species",
    "creature",
    "animal",
    "monster",
    "enemy",
    "boss",
    "construct",
    "dragon",

    # -------------------------------------------------------------------------
    # Political / social / institutional
    # -------------------------------------------------------------------------
    "faction",
    "organization",
    "affiliation",
    "nation",
    "government",
    "military",
    "clan",
    "family",
    "tribe",
    "guild",
    "company",
    "academy",
    "religion",
    "cult",

    # -------------------------------------------------------------------------
    # Geography / world structure
    # -------------------------------------------------------------------------
    "world",
    "realm",
    "nation",
    "region",
    "subregion",
    "area",
    "location",
    "city",
    "village",
    "settlement",
    "landmark",
    "point_of_interest",
    "domain",
    "dungeon",
    "ruin",
    "temple",
    "palace",
    "building",
    "island",
    "mountain",
    "forest",
    "river",
    "lake",
    "sea",

    # -------------------------------------------------------------------------
    # Equipment / inventory objects
    # -------------------------------------------------------------------------
    "item",
    "weapon",
    "weapon_type",
    "artifact",
    "artifact_set",
    "artifact_piece",
    "gadget",
    "tool",
    "equipment",

    # -------------------------------------------------------------------------
    # Materials / resources
    # -------------------------------------------------------------------------
    "material",
    "resource",
    "ore",
    "plant",
    "ingredient",
    "local_specialty",
    "enemy_drop",
    "character_ascension_material",
    "weapon_ascension_material",
    "talent_material",

    # -------------------------------------------------------------------------
    # Food / cooking
    # -------------------------------------------------------------------------
    "food",
    "dish",
    "recipe",
    "special_dish",
    "ingredient",

    # -------------------------------------------------------------------------
    # Economy
    # -------------------------------------------------------------------------
    "currency",
    "shop",
    "merchant",
    "reward",

    # -------------------------------------------------------------------------
    # Character progression / mechanics
    # -------------------------------------------------------------------------
    "talent",
    "skill",
    "ability",
    "constellation",
    "ascension",
    "level",
    "stat",
    "buff",
    "debuff",

    # -------------------------------------------------------------------------
    # Elemental / supernatural systems
    # -------------------------------------------------------------------------
    "element",
    "elemental_reaction",
    "vision",
    "delusion",
    "gnosis",
    "energy",
    "power",
    "curse",
    "blessing",

    # -------------------------------------------------------------------------
    # Reaction systems
    # -------------------------------------------------------------------------
    "reaction_family",
    "reaction_category",
    "reaction_effect",
    "reaction_requirement",
    "reaction_modifier",
    "reaction_damage",
    "reaction_trigger",
    "reaction_conversion",

    # -------------------------------------------------------------------------
    # Elemental mechanics
    # -------------------------------------------------------------------------
    "elemental_aura",
    "elemental_application",
    "elemental_infusion",
    "elemental_gauge",
    "elemental_resonance",
    "elemental_absorption",
    "elemental_shield",

    # -------------------------------------------------------------------------
    # Combat mechanics
    # -------------------------------------------------------------------------
    "combat_mechanic",
    "combat_effect",
    "combat_field",
    "combat_resource",
    "combat_stack",
    "combat_state",
    "damage_type",
    "damage_instance",
    "damage_multiplier",
    "damage_modifier",
    "damage_conversion",
    "damage_bonus",
    "damage_reduction",
    "damage_absorption",
    "resistance_reduction",
    "defense_reduction",
    "cooldown",
    "internal_cooldown",
    "energy_generation",
    "energy_consumption",
    "healing_effect",
    "shield_effect",

    # -------------------------------------------------------------------------
    # Summons and constructs
    # -------------------------------------------------------------------------
    "summon",
    "elemental_construct",
    "elemental_core",
    "elemental_particle",
    "elemental_orb",
    "field_effect",

    # -------------------------------------------------------------------------
    # Conditional combat systems
    # -------------------------------------------------------------------------
    "reaction_rule",
    "reaction_condition",
    "activation_condition",
    "party_requirement",
    "character_requirement",
    "passive_requirement",
    "power_source",
    "regional_power",
    "character_passive",
    "team_state",
    "aura_state",

    # -------------------------------------------------------------------------
    # Game versioning
    # -------------------------------------------------------------------------
    "game_version",
    "game_update",
    "balance_change",
    "mechanic_revision",
    "patch_note",

    # -------------------------------------------------------------------------
    # Character-specific mechanics
    # -------------------------------------------------------------------------
    "special_mechanic",
    "passive_effect",
    "resource_meter",
    "stance",
    "transformation_state",

    # -------------------------------------------------------------------------
    # Version-specific systems
    # -------------------------------------------------------------------------
    "regional_mechanic",
    "gameplay_system",
    "progression_system",

    # -------------------------------------------------------------------------
    # Quests / commissions / story content
    # -------------------------------------------------------------------------
    "quest",
    "archon_quest",
    "story_quest",
    "world_quest",
    "commission",
    "hangout_event",
    "quest_series",
    "quest_chapter",
    "story_chapter",

    # -------------------------------------------------------------------------
    # Events / activities
    # -------------------------------------------------------------------------
    "event",
    "event_series",
    "activity",
    "challenge",
    "trial",
    "game_mode",

    # -------------------------------------------------------------------------
    # Achievements
    # -------------------------------------------------------------------------
    "achievement",
    "achievement_series",
    "achievement_category",

    # -------------------------------------------------------------------------
    # Combat
    # -------------------------------------------------------------------------
    "enemy",
    "boss",
    "enemy_group",
    "combat_encounter",
    "attack",
    "status_effect",

    # -------------------------------------------------------------------------
    # Furnishings / Serenitea Pot
    # -------------------------------------------------------------------------
    "furnishing",
    "furnishing_set",
    "building",
    "decoration",

    # -------------------------------------------------------------------------
    # Collectibles / exploration
    # -------------------------------------------------------------------------
    "collectible",
    "oculus",
    "chest",
    "key_item",
    "sigil",
    "token",

    # -------------------------------------------------------------------------
    # Books / documents / textual media
    # -------------------------------------------------------------------------
    "book",
    "book_series",
    "document",
    "letter",
    "note",
    "diary",
    "record",
    "inscription",
    "text",

    # -------------------------------------------------------------------------
    # Other media
    # -------------------------------------------------------------------------
    "soundtrack",
    "song",
    "album",
    "cutscene",
    "trailer",
    "voice_line",

    # -------------------------------------------------------------------------
    # Character cosmetics
    # -------------------------------------------------------------------------
    "outfit",
    "namecard",

    # -------------------------------------------------------------------------
    # History / lore
    # -------------------------------------------------------------------------
    "historical_event",
    "war",
    "battle",
    "incident",
    "era",
    "period",
    "dynasty",
    "civilization",
    "culture",
    "tradition",
    "ritual",
    "festival",
    "legend",
    "myth",
    "prophecy",

    # -------------------------------------------------------------------------
    # Identity / roles / abstract lore
    # -------------------------------------------------------------------------
    "title",
    "role",
    "occupation",
    "rank",
    "epithet",
    "codename",
    "honorific",
    "former_name",
    "incarnation",
    "persona",
    "alternate_form",
    "player_role",
    "concept",
    "ideology",
    "law",
    "language",
    "script",

    # -------------------------------------------------------------------------
    # Gameplay and progression
    # -------------------------------------------------------------------------
    "character_form",
    "elemental_form",
    "transformation",
    "combat_stance",
    "elemental_skill",
    "elemental_burst",
    "passive_talent",
    "normal_attack",
    "charged_attack",
    "plunging_attack",

    # -------------------------------------------------------------------------
    # Narrative and game state
    # -------------------------------------------------------------------------
    "game_version",
    "story_state",
    "quest_state",
    "timeline",

    # -------------------------------------------------------------------------
    # Fallback
    # -------------------------------------------------------------------------
    "unknown",
}

RELATION_GROUP_TYPES = {
    "family": {
        "PARENT_OF","CHILD_OF","SIBLING_OF","SPOUSE_OF",
        "ANCESTOR_OF","DESCENDANT_OF","RELATIVE_OF",
        "ADOPTED_BY","GUARDIAN_OF","WARD_OF",
    },
    "social": {
        "FRIEND_OF","ALLY_OF","ENEMY_OF","RIVAL_OF","COMPANION_OF",
        "ACQUAINTANCE_OF","PARTNER_OF","LOVER_OF","BETRAYED",
        "TRUSTS","DISLIKES","RESPECTS","FEARS",
    },
    "teaching": {
        "MENTOR_OF","TEACHER_OF","STUDENT_OF","DISCIPLE_OF",
        "MASTER_OF","SLAVE_OF",
    },
    "organization": {
        "ENVOY_OF","COMMANDS","COMMANDED_BY","SUBORDINATE_OF",
        "SUPERVISES","GOVERNS","GOVERNED_BY","REPRESENTS",
        "REPRESENTED_BY","APPOINTED_BY","MEMBER_OF","LEADER_OF",
        "FOUNDER_OF","AFFILIATED_WITH","SERVES","WORKS_FOR",
        "EMPLOYED_BY","EMPLOYS","HOLDS_POSITION","SUCCEEDED_BY",
        "RULES","PROTECTS",
    },
    "creation": {
        "CREATED","CREATED_BY","OWNS","OWNED_BY",
        "WIELDS","WIELDED_BY","DISCOVERED","DISCOVERED_BY",
        "INVENTED","INVENTED_BY","FORGED","FORGED_BY",
        "BUILT","BUILT_BY","USES","USED_BY",
        "CARRIES","CARRIED_BY","CREATION_OF",
    },
    "location": {
        "LOCATED_IN","RESIDES_IN","LIVES_IN","ORIGINATES_FROM",
        "PART_OF","CONTAINS","NEAR","BORDERS","CONNECTED_TO",
        "TRAVELS_TO","BORN_IN","DIED_IN","VISITED",
        "RULES","PROTECTS","TAKES_PLACE_IN","OCCURRED_IN",
    },
    "combat": {
        "ENEMY_OF","FOUGHT","DEFEATED","KILLED","OPPOSES",
        "ATTACKED","DEFENDED","SAVED","CAPTURED","IMPRISONED",
        "ESCAPED_FROM","SEALED","SEALED_BY",
        "DESTROYED","DESTROYED_BY",
    },
    "conditional_combat": {
        "HAS_POWER_SOURCE", "HAS_PASSIVE", "REQUIRES_PASSIVE", "REQUIRES_CHARACTER",
        "REQUIRES_TEAM_STATE", "REQUIRES_PARTY_ENABLER", "ENABLES_CONVERSION", "REQUIRES_CONDITION",
    },
    "versioning": {
        "INTRODUCED_IN", "MODIFIED_IN",
        "REMOVED_IN", "AVAILABLE_SINCE", "REPLACED_BY",
    },
    "religion": {
        "WORSHIPS","WORSHIPPED_BY","HAS_GNOSIS",
    },
    "element": {
        "USES_ELEMENT","ASSOCIATED_WITH_ELEMENT","GRANTS_ELEMENT",
        "RESONATES_WITH","HAS_VISION","HAS_DELUSION","HAS_GNOSIS",
    },
    "reaction": {
        "BELONGS_TO_REACTION_FAMILY", "REACTION_VARIANT_OF",
        "REQUIRES_ELEMENT", "REQUIRES_AURA",
        "TRIGGERED_BY_ELEMENT", "ENABLES_REACTION",
        "DISABLES_REACTION", "TRIGGERS_REACTION",
        "CONVERTS_REACTION", "ENHANCES_REACTION",
        "MODIFIES_REACTION", "GENERATES_EFFECT",
        "GENERATES_FIELD", "GENERATES_CORE",
        "CONSUMES_AURA", "APPLIES_AURA",
    },

    "combat_mechanics": {
        "DEALS_DAMAGE_TYPE", "SCALES_WITH", "ENABLES_MECHANIC",
        "INCREASES_DAMAGE", "REDUCES_DAMAGE", "REDUCES_RESISTANCE",
        "REDUCES_DEFENSE", "GRANTS_BUFF", "APPLIES_DEBUFF",
        "GENERATES_ENERGY", "CONSUMES_RESOURCE", "GENERATES_RESOURCE",
        "GRANTS_STACK", "CONSUMES_STACK", "CREATES_SHIELD",
        "SUMMONS", "ENHANCES_SKILL", "ENHANCES_BURST",
        "REQUIRES_MECHANIC", 
    },
    "event": {
        "PARTICIPATED_IN","INVOLVED_IN","APPEARS_IN","FEATURED_IN",
        "TAKES_PLACE_IN","OCCURRED_IN","OCCURRED_DURING",
        "TRIGGERS","TRIGGERED_BY","PRECEDES","FOLLOWS",
        "CONTEMPORARY_OF","CAUSES","CAUSED_BY","RESULTED_IN",
    },
    "chronology": {
        "SUCCESSOR_OF","PREDECESSOR_OF","SUCCEEDED_BY",
        "PRECEDES","FOLLOWS","CONTEMPORARY_OF",
        "CAUSES","CAUSED_BY","RESULTED_IN",
    },
    "quest": {
        "STARTS_QUEST","APPEARS_IN","FEATURED_IN",
        "REQUIRED_FOR","REWARDS","REWARDED_BY",
        "UNLOCKS","UNLOCKED_BY","TRIGGERS","TRIGGERED_BY",
        "TAKES_PLACE_IN","PARTICIPATED_IN","INVOLVED_IN",
    },
    "items": {
        "MATERIAL_FOR","CRAFTED_FROM","CRAFTS_INTO",
        "OBTAINED_FROM","DROPPED_BY","PURCHASED_FROM",
        "SOLD_BY","REQUIRED_BY","USED_FOR",
        "ASCENDS","USED_TO_ASCEND","UPGRADES_TALENT",
        "HAS_TALENT","HAS_CONSTELLATION","USES_WEAPON_TYPE",
        "USES","USED_BY","CARRIES","CARRIED_BY",
        "OWNS","OWNED_BY","WIELDS","WIELDED_BY",
        "HAS_SIGNATURE_WEAPON","SIGNATURE_WEAPON_OF",
        "HAS_SPECIALTY","SPECIALTY_OF",
        "RECOMMENDED_FOR","RECOMMENDS",
    },
    "identity": {
        "IDENTITY_OF", "KNOWN_AS", "HAS_TITLE", "FORM_OF", "INCARNATION_OF",
        "CREATION_OF", "CAN_BE", "HAS_ROLE", "HAS_EPITHET", "HAS_CODENAME",
        "FORMERLY_KNOWN_AS", "TRANSFORMS_INTO", "ALTERNATE_FORM_OF",
    },
    "generic": {
        "ASSOCIATED_WITH","RELATED_TO",
    },
}

RELATION_GROUP_RULES = {
    "family":
        "Family relations require explicitly stated kinship; matching surnames or clans are insufficient.",
    "social":
        "Friendship, alliance, rivalry, romance, trust, or hostility must be explicitly supported.",
    "teaching":
        "MENTOR_OF/TEACHER_OF/STUDENT_OF/DISCIPLE_OF are teaching relations; MASTER_OF is not automatically mentorship.",
    "organization":
        "MEMBER_OF requires membership; AFFILIATED_WITH is weaker; SERVES does not automatically mean employment.",
    "creation":
        "Distinguish CREATED, INVENTED, FORGED and BUILT; distinguish ownership, carrying, use and wielding.",
    "location":
        "Distinguish residence, origin, birthplace, temporary presence, structural containment and geographic location.",
    "combat":
        "Do not upgrade opposition to combat, combat to defeat, or defeat to killing without explicit evidence.",
    "religion":
        "Worship relations require explicit worship; merely being a deity does not establish worship.",
    "element":
        "Distinguish active elemental use, elemental association, Vision, Delusion and Gnosis possession.",
    "reaction":
        "Require explicit evidence for elemental requirements, "
        "reaction conversions, activation conditions and effects. "
        "Co-occurrence alone cannot establish a reaction.",
    "combat_mechanics":
        "Require explicit descriptions of combat effects, scaling, "
        "resource generation, buffs, debuffs or activation conditions.",
    "conditional_combat":
        "Reaction eligibility requires explicit enabling conditions. "
        "Distinguish the enabling character from the triggering character.",
    "versioning":
        "Version claims require explicit evidence. "
        "Wiki revision timestamps do not establish game release versions.",
    "event":
        "Mere mention in an event is not participation; causality requires explicit causal evidence.",
    "chronology":
        "PRECEDES/FOLLOWS are chronological only; succession and causality require explicit support.",
    "quest":
        "Distinguish appearing in, participating in, starting, unlocking, rewarding and locating a quest.",
    "items":
        "Distinguish ownership, use, drops, acquisition, crafting, rewards and progression requirements.",
    "identity":
        "Aliases normally belong in aliases; IDENTITY_OF/FORM_OF/INCARNATION_OF require explicit identity claims.",
}

ENTITY_TYPE_ALIASES = {
    "achievements": "achievement",
    "achievement_set": "achievement_series",
    "artifactset": "artifact_set",
    "worldquest": "world_quest",
    "non_playable_character": "npc",
}

ALLOWED_RELATION_TYPES = {
    # -------------------------------------------------------------------------
    # Family and kinship
    # -------------------------------------------------------------------------
    "PARENT_OF",
    "CHILD_OF",
    "SIBLING_OF",
    "SPOUSE_OF",
    "ANCESTOR_OF",
    "DESCENDANT_OF",
    "RELATIVE_OF",
    "ADOPTED_BY",
    "GUARDIAN_OF",
    "WARD_OF",

    # -------------------------------------------------------------------------
    # Friendship, alliance, rivalry, and companionship
    # -------------------------------------------------------------------------
    "FRIEND_OF",
    "ALLY_OF",
    "ENEMY_OF",
    "RIVAL_OF",
    "COMPANION_OF",

    # -------------------------------------------------------------------------
    # Teaching, mentorship, service, and master-dependent relationships
    # -------------------------------------------------------------------------
    "MENTOR_OF",
    "TEACHER_OF",
    "STUDENT_OF",
    "DISCIPLE_OF",
    "ENVOY_OF",
    "MASTER_OF",
    "SLAVE_OF",

    # -------------------------------------------------------------------------
    # Personal and interpersonal relationships
    # -------------------------------------------------------------------------
    "ACQUAINTANCE_OF",
    "PARTNER_OF",
    "LOVER_OF",
    "BETRAYED",
    "TRUSTS",
    "DISLIKES",
    "RESPECTS",
    "FEARS",

    # -------------------------------------------------------------------------
    # Command, hierarchy, governance, and representation
    # -------------------------------------------------------------------------
    "COMMANDS",
    "COMMANDED_BY",
    "SUBORDINATE_OF",
    "SUPERVISES",
    "GOVERNS",
    "GOVERNED_BY",
    "REPRESENTS",
    "REPRESENTED_BY",
    "APPOINTED_BY",

    # -------------------------------------------------------------------------
    # Organization membership and institutional affiliation
    # -------------------------------------------------------------------------
    "MEMBER_OF",
    "LEADER_OF",
    "FOUNDER_OF",
    "AFFILIATED_WITH",
    "SERVES",
    "WORKS_FOR",

    # -------------------------------------------------------------------------
    # Creation, ownership, and weapon possession
    # -------------------------------------------------------------------------
    "CREATED",
    "CREATED_BY",
    "OWNS",
    "OWNED_BY",
    "WIELDS",
    "WIELDED_BY",

    # -------------------------------------------------------------------------
    # Geography, residence, travel, origin, and territorial relationships
    # -------------------------------------------------------------------------
    "LOCATED_IN",
    "RESIDES_IN",
    "LIVES_IN",
    "ORIGINATES_FROM",
    "PART_OF",
    "CONTAINS",
    "NEAR",
    "BORDERS",
    "CONNECTED_TO",
    "TRAVELS_TO",
    "BORN_IN",
    "DIED_IN",
    "VISITED",
    "RULES",
    "PROTECTS",

    # -------------------------------------------------------------------------
    # Employment, occupation, and formal positions
    # -------------------------------------------------------------------------
    "EMPLOYED_BY",
    "EMPLOYS",
    "HOLDS_POSITION",
    "SUCCEEDED_BY",

    # -------------------------------------------------------------------------
    # Conflict and combat
    # -------------------------------------------------------------------------
    "FOUGHT",
    "DEFEATED",
    "KILLED",
    "OPPOSES",

    # -------------------------------------------------------------------------
    # Religion and worship
    # -------------------------------------------------------------------------
    "WORSHIPS",
    "WORSHIPPED_BY",

    # -------------------------------------------------------------------------
    # Succession and predecessor relationships
    # -------------------------------------------------------------------------
    "SUCCESSOR_OF",
    "PREDECESSOR_OF",

    # -------------------------------------------------------------------------
    # Participation and involvement
    # -------------------------------------------------------------------------
    "PARTICIPATED_IN",
    "INVOLVED_IN",

    # -------------------------------------------------------------------------
    # Generic semantic fallback relationships
    # -------------------------------------------------------------------------
    "ASSOCIATED_WITH",
    "RELATED_TO",

    # -------------------------------------------------------------------------
    # Elemental abilities and elemental associations
    # -------------------------------------------------------------------------
    "USES_ELEMENT",
    "ASSOCIATED_WITH_ELEMENT",
    "GRANTS_ELEMENT",
    "RESONATES_WITH",

    # -------------------------------------------------------------------------
    # Genshin-specific supernatural objects / powers
    # -------------------------------------------------------------------------
    "HAS_VISION",
    "HAS_DELUSION",
    "HAS_GNOSIS",

    # -------------------------------------------------------------------------
    # Combat actions, protection, imprisonment, sealing, and destruction
    # -------------------------------------------------------------------------
    "ATTACKED",
    "DEFENDED",
    "SAVED",
    "CAPTURED",
    "IMPRISONED",
    "ESCAPED_FROM",
    "SEALED",
    "SEALED_BY",
    "DESTROYED",
    "DESTROYED_BY",

    # -------------------------------------------------------------------------
    # Discovery, invention, construction, usage, and possession
    # -------------------------------------------------------------------------
    "DISCOVERED",
    "DISCOVERED_BY",
    "INVENTED",
    "INVENTED_BY",
    "FORGED",
    "FORGED_BY",
    "BUILT",
    "BUILT_BY",
    "USES",
    "USED_BY",
    "CARRIES",
    "CARRIED_BY",

    # -------------------------------------------------------------------------
    # Quest, event, reward, trigger, and appearance relationships
    # -------------------------------------------------------------------------
    "STARTS_QUEST",
    "APPEARS_IN",
    "FEATURED_IN",
    "REQUIRED_FOR",
    "REWARDS",
    "REWARDED_BY",
    "UNLOCKS",
    "UNLOCKED_BY",
    "TRIGGERS",
    "TRIGGERED_BY",
    "TAKES_PLACE_IN",
    "OCCURRED_IN",
    "OCCURRED_DURING",

    # -------------------------------------------------------------------------
    # Chronology, causality, and historical relationships
    # -------------------------------------------------------------------------
    "PRECEDES",
    "FOLLOWS",
    "CONTEMPORARY_OF",
    "CAUSES",
    "CAUSED_BY",
    "RESULTED_IN",

    # -------------------------------------------------------------------------
    # Materials, crafting, acquisition, drops, shops, and usage
    # -------------------------------------------------------------------------
    "MATERIAL_FOR",
    "CRAFTED_FROM",
    "CRAFTS_INTO",
    "OBTAINED_FROM",
    "DROPPED_BY",
    "PURCHASED_FROM",
    "SOLD_BY",
    "REQUIRED_BY",
    "USED_FOR",

    # -------------------------------------------------------------------------
    # Character progression and gameplay mechanics
    # -------------------------------------------------------------------------
    "ASCENDS",
    "USED_TO_ASCEND",
    "UPGRADES_TALENT",
    "HAS_TALENT",
    "HAS_CONSTELLATION",
    "USES_WEAPON_TYPE",

    # -------------------------------------------------------------------------
    # Identity, aliases, titles, forms, incarnations, and origin
    # -------------------------------------------------------------------------
    "IDENTITY_OF",
    "KNOWN_AS",
    "HAS_TITLE",
    "FORM_OF",
    "INCARNATION_OF",
    "CREATION_OF",
    "CAN_BE",
    "HAS_ROLE",
    "HAS_EPITHET",
    "HAS_CODENAME",
    "FORMERLY_KNOWN_AS",
    "TRANSFORMS_INTO",
    "ALTERNATE_FORM_OF",

    # -------------------------------------------------------------------------
    # Weapons, food, and recommendations
    # -------------------------------------------------------------------------
    "HAS_SIGNATURE_WEAPON",
    "SIGNATURE_WEAPON_OF",
    "HAS_SPECIALTY",
    "SPECIALTY_OF",
    "RECOMMENDED_FOR",
    "RECOMMENDS",
}

ALLOWED_ENTITY_TYPE_SET = set(ALLOWED_ENTITY_TYPES)
ALLOWED_RELATION_TYPES.update(set().union(*RELATION_GROUP_TYPES.values()))
ALLOWED_RELATION_TYPE_SET = set(ALLOWED_RELATION_TYPES)