import re

LEXICAL_RULES = (
    (
        "membership.v1",
        "MEMBER_OF",
        r"is a member of(?: the)?",
    ),
    (
        "family.sibling.v1",
        "SIBLING_OF",
        r"is the (?:brother|sister|sibling) of",
    ),
    (
        "location.v1",
        "LOCATED_IN",
        r"is located in",
    ),
    (
        "residence.v1",
        "RESIDES_IN",
        r"(?:lives|resides) in",
    ),
    (
        "element.v1",
        "USES_ELEMENT",
        r"uses",
    ),
    (
        "weapon.v1",
        "USES_WEAPON_TYPE",
        r"uses (?:a|an|the)",
    ),
    (
        "creation.active.lexical.v1",
        "CREATED",
        r"created",
    ),
)

def lexical_candidates(sent):
    mentions = list(sent.ents)
    if len(mentions) != 2:
        return

    source, target = mentions
    text = sent.doc.text
    prefix = text[sent.start_char:source.start_char].strip()
    suffix = text[target.end_char:sent.end_char].strip()
    if prefix or suffix not in {"", "."}:
        return

    between = text[source.end_char:target.start_char].strip()
    for rule_id, relation, pattern in LEXICAL_RULES:
        if re.fullmatch(pattern, between, flags=re.IGNORECASE):
            yield source, relation, target, rule_id

def dependency_candidates(sent):
    mentions = list(sent.ents)
    if len(mentions) != 2:
        return

    predicate = sent.root
    if predicate.pos_ != "VERB":
        return

    if predicate.lemma_ != "create":
        return

    covered = {
        token.i for mention in mentions for token in mention
    }

    covered.add(predicate.i)
    for token in sent:
        if token.i in covered:
            continue

        if token.dep_ in {"aux", "auxpass"}:
            if token.lemma_ in {"be", "have"}:
                if token.head == predicate:
                    continue

        if token.lower_ == "by" and token.dep_ == "agent":
            if token.head == predicate:
                continue

        if token.text == "." and token.i == sent.end - 1:
            continue

        return

    active_subject = None
    active_object = None
    passive_subject = None
    passive_agent = None
    for mention in mentions:
        head = mention.root
        if head.head == predicate:
            if head.dep_ == "nsubj":
                active_subject = mention
            elif head.dep_ in {"dobj", "obj"}:
                active_object = mention
            elif head.dep_ in {"nsubjpass", "nsubj:pass"}:
                passive_subject = mention

        if (head.dep_ == "pobj" and head.head.dep_ == "agent" and head.head.lower_ == "by" and head.head.head == predicate):
            passive_agent = mention

        if active_subject is not None and active_object is not None:
            yield (active_subject, "CREATED", active_object, "creation.active.dependency.v1")
        elif passive_subject is not None and passive_agent is not None:
            yield (passive_agent, "CREATED", passive_subject, "creation.passive.dependency.v1")