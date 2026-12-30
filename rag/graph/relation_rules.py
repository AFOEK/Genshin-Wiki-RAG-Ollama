import re
from .validator import PERSONS, ORGS, PLACES

_ALLOWED_EXTRA_DEPS = {
    "aux", "auxpass", "advmod",
    "det", "compound",
}

VERB_TO_RELATION: dict[str, str] = {
    # Creation
    "create": "CREATED",
    "forge": "FORGED",
    "invent": "INVENTED",
    "build": "BUILT",
    "construct": "BUILT",
    "discover": "DISCOVERED",

    # Organization / leadership
    "lead": "LEADER_OF",
    "command": "COMMANDS",
    "govern": "GOVERNS",
    "rule": "RULES",
    "protect": "PROTECTS",
    "serve": "SERVES",
    "represent": "REPRESENTS",
    "found": "FOUNDER_OF",

    # Ownership / use
    "own": "OWNS",
    "wield": "WIELDS",
    "carry": "CARRIES",
    "use": "USES",

    # Combat
    "fight": "FOUGHT",
    "defeat": "DEFEATED",
    "kill": "KILLED",
    "attack": "ATTACKED",
    "defend": "DEFENDED",
    "save": "SAVED",
    "capture": "CAPTURED",
    "imprison": "IMPRISONED",
    "seal": "SEALED",
    "destroy": "DESTROYED",
    "oppose": "OPPOSES",

    # Religion
    "worship": "WORSHIPS",
    "revere": "WORSHIPS",

    # Residence / location
    "inhabit": "RESIDES_IN",

    # Quest / event / chronology
    "unlock": "UNLOCKS",
    "reward": "REWARDS",
    "trigger": "TRIGGERS",
    "cause": "CAUSES",
    "precede": "PRECEDES",
    "involve": "INVOLVED_IN",
}


LEXICAL_RULES: tuple[tuple[str, str, str], ...] = (
    # ── Membership / affiliation ─────────────────────────────────────
    ("membership.v1",       "MEMBER_OF",       r"(?:is|was) (?:a |an |the )?(?:former |current |founding |active |new |original )?member of(?: the)?"),
    ("membership.v2",       "MEMBER_OF",       r"(?:belongs|belonged) to(?: the)?"),
    ("affiliation.v1",      "AFFILIATED_WITH", r"(?:is|was) affiliated with(?: the)?"),
    ("affiliation.v2",      "AFFILIATED_WITH", r"(?:is|was) (?:a |an )?(?:part|associate) of(?: the)?"),
    ("leader.v1",           "LEADER_OF",       r"(?:is|was) (?:the )?(?:current |former |first |second |last |acting )?(?:leader|head|chief|commander|captain|grand master|acting grand master) of(?: the)?"),
    ("founder.v1",          "FOUNDER_OF",      r"(?:is|was) (?:the |a |an )?(?:co-?)?founder of(?: the)?"),
    ("serves.v1",           "SERVES",          r"(?:serves|served) (?:under |for |as )?(?:the)?"),
    ("works_for.v1",        "WORKS_FOR",       r"(?:works|worked) (?:for|at|with) (?:the)?"),
    ("represents.v1",       "REPRESENTS",      r"(?:represents|represented) (?:the)?"),
    ("commands.v1",         "COMMANDS",        r"(?:commands|commanded) (?:the)?"),
    ("governs.v1",          "GOVERNS",         r"(?:governs|governed) (?:the)?"),
    ("rules.v1",            "RULES",           r"(?:rules|ruled) (?:the)?"),
    ("protects.v1",         "PROTECTS",        r"(?:protects|protected) (?:the)?"),

    # ── Location / residence / origin ───────────────────────────────
    ("location.v1",         "LOCATED_IN",      r"(?:is|was) located (?:in|at|within)(?: the)?"),
    ("location.v2",         "LOCATED_IN",      r"(?:is|was) (?:situated|positioned) (?:in|at|within)(?: the)?"),
    ("location.v3",         "LOCATED_IN",      r"(?:lies|lay) (?:in|within)(?: the)?"),
    ("location.v4",         "PART_OF",         r"(?:is|was) (?:a |an )?part of(?: the)?"),
    ("residence.v1",        "RESIDES_IN",      r"(?:lives|resides|dwells) in(?: the)?"),
    ("residence.v2",        "RESIDES_IN",      r"(?:lived|resided|dwelt) in(?: the)?"),
    ("birthplace.v1",       "BORN_IN",         r"(?:was|is) born in(?: the)?"),
    ("deathplace.v1",       "DIED_IN",         r"(?:was|is) (?:killed|slain|executed|murdered) (?:in|at)(?: the)?"),
    ("deathplace.v2",       "DIED_IN",         r"(?:died) (?:in|at)(?: the)?"),
    ("origin.v1",           "ORIGINATES_FROM", r"(?:originates|originated|came|comes) from(?: the)?"),
    ("travel.v1",           "TRAVELS_TO",      r"(?:travels|traveled|travelled) to(?: the)?"),
    ("visit.v1",            "VISITED",         r"(?:visited|visits)"),
    ("contains.v1",         "CONTAINS",        r"contains"),
    ("borders.v1",          "BORDERS",         r"borders"),
    ("near.v1",             "NEAR",            r"(?:is|was) (?:located )?near(?: the)?"),

    # ── Element ──────────────────────────────────────────────────────
    ("element.v1",          "USES_ELEMENT",    r"(?:uses|wields|controls|commands|masters) (?:the )?(?:anemo|geo|electro|dendro|hydro|pyro|cryo)"),
    ("element.v2",          "USES_ELEMENT",    r"(?:is|was) (?:an? )?(?:anemo|geo|electro|dendro|hydro|pyro|cryo)(?:-aligned)? character"),
    ("element.v3",          "USES_ELEMENT",    r"uses (?:the )?(?:anemo|geo|electro|dendro|hydro|pyro|cryo) element"),
    ("element.v4",          "USES_ELEMENT",    r"(?:is|was) (?:an? )?(?:anemo|geo|electro|dendro|hydro|pyro|cryo) user"),
    ("element.v5",          "USES_ELEMENT",    r"(?:possesses|has|holds) (?:an? )?(?:vision|delusion) of (?:the )?(?:anemo|geo|electro|dendro|hydro|pyro|cryo)"),

    # Elemental reactions
    (
        "reaction.family.v1",
        "BELONGS_TO_REACTION_FAMILY",
        r"(?:is|was) (?:a|an|the) "
        r"(?:(?:type|form|variant) of )?",
    ),
    (
        "reaction.variant.v1",
        "REACTION_VARIANT_OF",
        r"(?:is|was) (?:a|an|the) "
        r"(?:enhanced |special |modified )?"
        r"(?:variant|version) of",
    ),
    (
        "reaction.requires_element.v1",
        "REQUIRES_ELEMENT",
        r"(?:requires|needs) "
        r"(?:the application of )?",
    ),
    (
        "reaction.enables.v1",
        "ENABLES_REACTION",
        r"(?:enables|enabled|allows triggering)",
    ),
    (
        "reaction.triggers.v1",
        "TRIGGERS_REACTION",
        r"(?:triggers|triggered|can trigger)",
    ),
    (
        "reaction.enhances.v1",
        "ENHANCES_REACTION",
        r"(?:enhances|enhanced|strengthens)",
    ),
    (
        "reaction.generates.v1",
        "GENERATES_EFFECT",
        r"(?:creates|generates|produces|summons)"
        r"(?: a| an| the)?",
    ),
    (
        "combat.scaling.v1",
        "SCALES_WITH",
        r"(?:scales with|scales based on|"
        r"is based on|depends on)",
    ),
    (
        "combat.resource.v1",
        "CONSUMES_RESOURCE",
        r"(?:consumes|consumed|spends)",
    ),
    (
        "combat.buff.v1",
        "GRANTS_BUFF",
        r"(?:grants|provides)(?: a| an| the)?",
    ),

    # ── Creation / ownership ─────────────────────────────────────────
    ("creation.active.v1",  "CREATED",         r"created"),
    ("creation.passive.v1", "CREATED_BY",      r"(?:was|is) created by"),
    ("creation.forged.v1",  "FORGED",          r"(?:forged|crafted)"),
    ("creation.forged_by.v1","FORGED_BY",      r"(?:was|is) (?:forged|crafted) by"),
    ("creation.built.v1",   "BUILT",           r"(?:built|constructed|made)"),
    ("creation.built_by.v1","BUILT_BY",        r"(?:was|is) (?:built|constructed|made) by"),
    ("creation.invented.v1","INVENTED",        r"invented"),
    ("creation.invented_by.v1","INVENTED_BY",  r"(?:was|is) invented by"),
    ("creation.discovered.v1","DISCOVERED",    r"discovered"),
    ("creation.discovered_by.v1","DISCOVERED_BY", r"(?:was|is) discovered by"),
    ("ownership.v1",        "OWNS",            r"(?:owns|possesses|holds)"),
    ("ownership.v2",        "OWNED_BY",        r"(?:is|was) owned by"),
    ("ownership.wields.v1", "WIELDS",          r"(?:wields|uses|carries)"),
    ("ownership.wielded_by.v1","WIELDED_BY",   r"(?:is|was) (?:wielded|used|carried) by"),
    ("ownership.signature.v1","HAS_SIGNATURE_WEAPON",
                                                r"(?:has|uses|wields) (?:a |the )?(?:signature|personal) weapon"),
    ("ownership.signature_by.v1","SIGNATURE_WEAPON_OF",
                                                r"(?:is|was) (?:the )?(?:signature|personal) weapon of"),
    ("ownership.specialty.v1","HAS_SPECIALTY", r"(?:specialty|special dish) (?:is|was)"),
    ("ownership.specialty_by.v1","SPECIALTY_OF", r"(?:is|was) (?:the )?(?:specialty|special dish) of"),
    ("ownership.recommended.v1","RECOMMENDED_FOR",
                                                r"(?:is|was) (?:a |an |the )?(?:recommended|best|top|popular) (?:weapon|option|choice|pick) (?:for|of)"),
    ("ownership.recommends.v1","RECOMMENDS",   r"recommends"),

    # ── Combat ────────────────────────────────────────────────────────
    ("combat.fought.v1",    "FOUGHT",          r"fought(?: (?:against|with))?"),
    ("combat.defeated.v1",  "DEFEATED",        r"defeated"),
    ("combat.defeated_by.v1","DEFEATED",       r"(?:was|is) defeated by"),
    ("combat.killed.v1",    "KILLED",          r"(?:killed|slain|murdered)"),
    ("combat.killed_by.v1", "KILLED",          r"(?:was|is) (?:killed|slain|murdered) by"),
    ("combat.attacked.v1",  "ATTACKED",        r"attacked"),
    ("combat.attacked_by.v1","ATTACKED",       r"(?:was|is) attacked by"),
    ("combat.defended.v1",  "DEFENDED",        r"defended"),
    ("combat.saved.v1",     "SAVED",           r"saved"),
    ("combat.captured.v1",  "CAPTURED",        r"captured"),
    ("combat.imprisoned.v1","IMPRISONED",      r"(?:imprisoned|sealed away|entombed)"),
    ("combat.escaped.v1",   "ESCAPED_FROM",    r"escaped from"),
    ("combat.sealed.v1",    "SEALED",          r"sealed"),
    ("combat.sealed_by.v1", "SEALED_BY",       r"(?:was|is) sealed by"),
    ("combat.destroyed.v1", "DESTROYED",       r"destroyed"),
    ("combat.destroyed_by.v1","DESTROYED_BY",  r"(?:was|is) destroyed by"),
    ("combat.opposes.v1",   "OPPOSES",         r"opposes"),

    # ── Religion ─────────────────────────────────────────────────────
    ("religion.worships.v1","WORSHIPS",        r"(?:worships|reveres|venerates)"),
    ("religion.worshipped.v1","WORSHIPPED_BY", r"(?:is|was) (?:worshipped|revered|venerated) by"),

    # ── Social / personal ────────────────────────────────────────────
    ("social.friend.v1",    "FRIEND_OF",       r"(?:is|was) (?:a |the )?(?:close |best |old |former |dear |long-time |childhood |trusted )?friend of"),
    ("social.ally.v1",      "ALLY_OF",         r"(?:is|was) (?:a |an |the )?(?:close |former |trusted |old )?ally of"),
    ("social.rival.v1",     "RIVAL_OF",        r"(?:is|was) (?:a |the )?(?:old |former |bitter )?rival of"),
    ("social.enemy.v1",     "ENEMY_OF",        r"(?:is|was) (?:a |an |the )?(?:mortal |sworn |bitter )?(?:enemy|nemesis) of"),
    ("social.mentor.v1",    "MENTOR_OF",       r"(?:is|was) (?:a |the )?(?:former )?mentor of"),
    ("social.teacher.v1",   "TEACHER_OF",      r"(?:is|was) (?:a |the )?teacher of"),
    ("social.student.v1",   "STUDENT_OF",      r"(?:is|was) (?:a |the )?(?:former )?(?:student|disciple|apprentice) of"),
    ("social.master.v1",    "MASTER_OF",       r"(?:is|was) (?:the )?master of"),
    ("social.partner.v1",   "PARTNER_OF",      r"(?:is|was) (?:a |the )?partner of"),
    ("social.lover.v1",     "LOVER_OF",        r"(?:is|was) (?:the )?lover of"),
    ("social.acquaintance.v1","ACQUAINTANCE_OF", r"(?:is|was) (?:an? )?acquaintance of"),
    ("social.companion.v1", "COMPANION_OF",    r"(?:is|was) (?:a |the )?(?:close |trusted )?companion of"),
    ("social.trusts.v1",    "TRUSTS",          r"trusts"),
    ("social.dislikes.v1",  "DISLIKES",        r"dislikes"),
    ("social.respects.v1",  "RESPECTS",        r"respects"),
    ("social.fears.v1",     "FEARS",           r"fears"),

    # ── Family ───────────────────────────────────────────────────────
    ("family.sibling.v1",   "SIBLING_OF",      r"(?:is|was) (?:the )?(?:older |younger |elder |adopted |estranged |twin )?(?:brother|sister|sibling) of"),
    ("family.parent.v1",    "PARENT_OF",       r"(?:is|was) (?:the )?(?:biological |adoptive |foster |step )?(?:father|mother|parent) of"),
    ("family.child.v1",     "CHILD_OF",        r"(?:is|was) (?:the )?(?:biological |adoptive |foster |step )?(?:son|daughter|child) of"),
    ("family.spouse.v1",    "SPOUSE_OF",       r"(?:is|was) (?:the )?(?:husband|wife|spouse) of"),
    ("family.guardian.v1",  "GUARDIAN_OF",     r"(?:is|was) (?:the )?guardian of"),
    ("family.ward.v1",      "WARD_OF",         r"(?:is|was) (?:the |a )?(?:ward|custodian|charge) of"),
    ("family.ancestor.v1",  "ANCESTOR_OF",     r"(?:is|was) (?:the )?(?:ancestor|forbear|progenitor) of"),
    ("family.descendant.v1","DESCENDANT_OF",   r"(?:is|was) (?:a |the )?(?:descendant|progeny|offspring) of"),
    ("family.relative.v1",  "RELATIVE_OF",     r"(?:is|was) (?:a |the )?relative of"),

    # ── Quest / event ────────────────────────────────────────────────
    ("quest.starts.v1",     "STARTS_QUEST",    r"starts (?:the )?quest"),
    ("quest.appears.v1",    "APPEARS_IN",      r"(?:appears|appeared|featured|features) in"),
    ("quest.takes_place.v1","TAKES_PLACE_IN",  r"takes place in"),
    ("quest.occurred.v1",   "OCCURRED_IN",     r"occurred in"),
    ("quest.rewards.v1",    "REWARDS",         r"rewards"),
    ("quest.unlocks.v1",    "UNLOCKS",         r"unlocks"),
    ("quest.required.v1",   "REQUIRED_FOR",    r"(?:is|was) required for"),
    ("quest.participates.v1","PARTICIPATED_IN", r"participated in"),
    ("quest.involved.v1",   "INVOLVED_IN",     r"(?:is|was) involved in"),

    # ── Chronology / causality ───────────────────────────────────────
    ("chronology.precedes.v1","PRECEDES",      r"precedes"),
    ("chronology.follows.v1","FOLLOWS",        r"follows"),
    ("chronology.causes.v1", "CAUSES",         r"causes"),
    ("chronology.triggers.v1","TRIGGERS",      r"triggers"),
    ("chronology.successor.v1","SUCCEEDED_BY", r"(?:is|was) succeeded by"),
    ("chronology.predecessor.v1","SUCCESSOR_OF", r"(?:is|was) (?:the )?successor of"),
    ("chronology.predecessor2.v1","PREDECESSOR_OF", r"(?:is|was) (?:the )?predecessor of"),

    # ── Weapon type ──────────────────────────────────────────────────
    ("weapon.type.v1",      "USES_WEAPON_TYPE", r"uses (?:a |an |the )?(?:sword|claymore|polearm|bow|catalyst)"),
    ("weapon.type.v2",      "USES_WEAPON_TYPE", r"(?:is|was) (?:a |an |the )?(?:sword|claymore|polearm|bow|catalyst) user"),
    ("weapon.type.v3",      "USES_WEAPON_TYPE", r"wields (?:a |an |the )?(?:sword|claymore|polearm|bow|catalyst)"),

    # ── Crafting / materials ─────────────────────────────────────────
    ("item.dropped_by.v1",  "DROPPED_BY",      r"(?:is|was) dropped by"),
    ("item.obtained.v1",    "OBTAINED_FROM",   r"(?:is|was) obtained from"),
    ("item.used_for.v1",    "USED_FOR",        r"(?:is|was) used for"),
    ("item.material.v1",    "MATERIAL_FOR",    r"(?:is|was) (?:a |an )?material for"),
    ("item.crafted.v1",     "CRAFTED_FROM",    r"(?:is|was) crafted from"),
    ("item.crafts.v1",      "CRAFTS_INTO",     r"crafts into"),
    ("item.purchased.v1",   "PURCHASED_FROM",  r"(?:is|was) purchased from"),
    ("item.sold.v1",        "SOLD_BY",         r"(?:is|was) sold by"),

    # ── Identity / aliasing ──────────────────────────────────────────
    (
        "identity.known.v2",
        "KNOWN_AS",
        r"(?:is|was) (?:also |better |more commonly )?known as",
    ),
    (
        "identity.alias.v2",
        "IDENTITY_OF",
        r"(?:is|was) (?:an? )?(?:alias|identity) of",
    ),
    (
        "identity.form.v1",
        "FORM_OF",
        r"(?:is|was) (?:an? |the )?form of",
    ),
    (
        "identity.incarnation.v1",
        "INCARNATION_OF",
        r"(?:is|was) (?:an? |the )?(?:re)?incarnation of",
    ),
    (
        "identity.title.v2",
        "HAS_TITLE",
        r"(?:(?:is|was) (?:the )?(?:holder|bearer) of "
        r"(?:the )?title|holds the title of|"
        r"has the title of|was given the title of|"
        r"is titled)(?: the)?",
    ),
    (
        "identity.role.v1",
        "HAS_ROLE",
        r"(?:has|holds|assumes|takes on) (?:the )?role of",
    ),
    (
        "identity.epithet.v1",
        "HAS_EPITHET",
        r"(?:has|bears|uses) (?:the )?epithet",
    ),
    (
        "identity.codename.v1",
        "HAS_CODENAME",
        r"(?:uses|has|goes by) (?:the )?(?:code ?name)",
    ),
    (
        "identity.former.v1",
        "FORMERLY_KNOWN_AS",
        r"(?:was formerly|was previously|was originally) known as",
    ),
    (
        "identity.transform.v1",
        "TRANSFORMS_INTO",
        r"(?:transforms|transformed|changes|changed) into",
    ),
    (
        "identity.alternate_form.v1",
        "ALTERNATE_FORM_OF",
        r"(?:is|was) (?:an? |the )?alternate form of",
    ),
    (
        "identity.can_be.v1",
        "CAN_BE",
        r"can be (?:selected as |chosen as )?(?:the )?",
    ),
)


# Common leading adverbs that should be stripped from the `between` text
# before fullmatch. e.g. "currently lives in" → "lives in".
_LEADING_MODIFIERS_RE = re.compile(
    r"^(?:(?:currently|formerly|originally|previously|now|still|also|too|"
    r"recently|once|always|often|sometimes|usually|actually|simply|"
    r"apparently|ostensibly|officially|reportedly|presumably|seemingly|"
    r"allegedly|historically|traditionally)\s+)+",
    re.IGNORECASE,
)


def _strip_leading_modifiers(text: str) -> str:
    return _LEADING_MODIFIERS_RE.sub("", text.strip())

def typed_candidates(sent, catalog: dict):
    mentions = list(sent.ents)
    if len(mentions) < 2:
        return

    text = sent.doc.text
    for source, target in zip(mentions, mentions[1:],):
        a = catalog.get(source.ent_id_)
        b = catalog.get(target.ent_id_)
        if not a or not b:
            continue

        if source.ent_id_ == target.ent_id_:
            continue

        source_type = a["type"]
        target_type = b["type"]
        gap = " ".join(text[source.end_char:target.start_char].casefold().split())
        prefix = " ".join(text[sent.start_char:source.start_char].casefold().split())
        tail = " ".join(text[target.end_char:sent.end_char].casefold().split())
        if len(gap) > 100:
            continue

        if prefix not in {"", "the"}:
            continue

        if source_type in PERSONS:
            if target_type == "element":
                if (
                    re.fullmatch(
                        r"is (?:a|an)(?: playable)?",
                        gap,
                    )
                    and re.fullmatch(
                        r"(?:character|user)"
                        r"(?: in genshin impact)?[.!]?",
                        tail,
                    )
                ):
                    yield (source, "USES_ELEMENT", target, "typed.element.v2",)
                elif (gap in {"uses", "wields", "controls"} and tail in {"", ".", "!"}):
                    yield (source, "USES_ELEMENT", target, "typed.element.v3",)
            elif target_type == "weapon_type":
                if (
                    re.fullmatch(
                        r"(?:uses|wields)(?: a| an| the)?",
                        gap,
                    ) and tail in {"", ".", "!"}):
                    yield (source, "USES_WEAPON_TYPE", target, "typed.weapon.v2",)
            elif target_type in ORGS:
                if (
                    re.fullmatch(
                        r"(?:is|was) (?:a |an |the )?"
                        r"(?:current |founding |active )?"
                        r"member of(?: the)?",
                        gap,
                    )
                    and (
                        tail in {"", ".", "!"}
                        or tail.startswith("in ")
                    )
                ):
                    yield (source, "MEMBER_OF", target, "typed.membership.v2",)
            elif target_type in PLACES:
                if (
                    gap in {
                        "lives in",
                        "resides in",
                        "dwells in",
                    }
                    and tail in {"", ".", "!"}
                ):
                    yield (source, "RESIDES_IN", target, "typed.residence.v2",)
            elif target_type in {
                "title",
                "honorific",
                "rank",
            }:
                if (
                    gap in {
                        "holds the title of",
                        "has the title of",
                        "was given the title of",
                        "is titled",
                    }
                    and tail in {"", ".", "!"}
                ):
                    yield (source, "HAS_TITLE", target, "typed.title.v2",)

def lexical_candidates(sent):
    """Yield (source_entity, relation, target_entity, rule_id) tuples."""
    mentions = list(sent.ents)
    if len(mentions) != 2:
        return

    source, target = mentions
    text = sent.doc.text
    prefix = text[sent.start_char:source.start_char].strip()
    suffix = text[target.end_char:sent.end_char].strip()

    # Allow the source to be preceded by a clause separator
    # (", ", "; ", ": ", " — ") and the target to be followed by
    # sentence-ending punctuation.
    if (prefix and prefix.casefold() != "the" and not prefix.endswith((",", ";", ":", "—", "–", "-"))):
        return
    if suffix and suffix not in {"", ".", "?", "!", "..."}:
        return

    between = text[source.end_char:target.start_char].strip()
    if not between:
        return

    candidates = [between]
    stripped = _strip_leading_modifiers(between)
    if stripped and stripped != between:
        candidates.append(stripped)

    seen = set()
    for candidate in candidates:
        for rule_id, relation, pattern in LEXICAL_RULES:
            if not re.fullmatch(pattern, candidate, flags=re.IGNORECASE,):
                continue

            if relation in seen:
                continue

            seen.add(relation)
            yield source, relation, target, rule_id

def _check_extra_tokens(sent, root, covered_indices):
    """Reject sentences with tokens that break the verb-argument pattern.

    Allows: auxiliaries, adverbs, determiners, compounds, and the agent
    'by' token. Rejects: other verbs, conjunctions, other entities, etc.
    """
    for token in sent:
        if token.i in covered_indices:
            continue
        if token.dep_ in _ALLOWED_EXTRA_DEPS:
            if token.head == root:
                covered_indices.add(token.i)
                continue
        if token.lower_ == "by" and token.dep_ == "agent" and token.head == root:
            covered_indices.add(token.i)
            continue
        if token.text in {".", "?", "!", "..."} and token.i == sent.end - 1:
            continue
        return False
    return True


def _try_active(sent, source, target, root, relation):
    """X <verb> Y → relation(X, Y)."""
    source_root = source.root
    target_root = target.root
    if source_root.head != root or source_root.dep_ != "nsubj":
        return None
    if target_root.head != root or target_root.dep_ not in ("dobj", "obj"):
        return None
    return source, relation, target


def _try_passive(sent, source, target, root, relation):
    """X was <verb-ed> by Y → relation(Y, X)."""
    source_root = source.root
    target_root = target.root
    if source_root.head != root or source_root.dep_ not in ("nsubjpass", "nsubj:pass"):
        return None
    by_token = None
    for token in sent:
        if token.lower_ == "by" and token.dep_ == "agent" and token.head == root:
            by_token = token
            break
    if by_token is None:
        return None
    if target_root.head != by_token or target_root.dep_ != "pobj":
        return None
    return target, relation, source


def dependency_candidates(sent):
    """Yield (source_entity, relation, target_entity, rule_id) tuples."""
    mentions = list(sent.ents)
    if len(mentions) != 2:
        return

    source, target = mentions
    root = sent.root
    if root.pos_ != "VERB":
        return

    verb_lemma = root.lemma_.lower()
    relation = VERB_TO_RELATION.get(verb_lemma)
    if relation is None:
        return

    covered = {token.i for mention in mentions for token in mention}
    covered.add(root.i)
    if not _check_extra_tokens(sent, root, covered):
        return

    result = _try_active(sent, source, target, root, relation)
    if result is not None:
        s, r, t = result
        yield s, r, t, f"{verb_lemma}.active.dependency.v1"
        return

    result = _try_passive(sent, source, target, root, relation)
    if result is not None:
        s, r, t = result
        yield s, r, t, f"{verb_lemma}.passive.dependency.v1"
        return