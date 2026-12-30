from __future__ import annotations

import re

from .nlp import create_nlp
from .entity_catalog import catalog_path, install_catalog
from .relation_rules import lexical_candidates, dependency_candidates, typed_candidates
from .validator import valid_relation, PERSONS

class GraphExtractor:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        ncfg = cfg.get("neo4j", {}) or {}
        nlp_cfg = ncfg.get("nlp", {}) or {}
        self.method = ncfg.get("extraction_method", "hybrid_nlp")
        self.nlp = create_nlp(
            method=self.method,
            model=nlp_cfg.get("model", "en_core_web_sm"),
            device=nlp_cfg.get("device", "cpu"),
        )
        self.catalog = install_catalog(self.nlp, catalog_path(cfg))
        self.min_confidence = float(ncfg.get("min_relation_confidence", 0.95))
        if not 0 <= self.min_confidence <= 1:
            raise ValueError(f"min_relation_confidence must be between 0 and 1, got {self.min_confidence}")
        
    def extract_doc(self, doc):
        entites = {}
        relationships = {}

        for mention in doc.ents:
            key = mention.ent_id_
            if key in self.catalog:
                entites[key] = self.catalog[key]

        for sent in doc.sents:
            if "?" in sent.text:
                continue

            if any(
                token.dep_ == "neg"
                or token.lower_ in {
                    "no",
                    "not",
                    "never",
                    "n't",
                    "neither",
                    "nor",
                    "may",
                    "might",
                    "could",
                    "if",
                    "allegedly",
                    "reportedly",
                }
                for token in sent
            ):
                continue

            candidates = list(typed_candidates(sent, self.catalog))
            if not candidates:
                candidates.extend(lexical_candidates(sent))

            if (self.method == "hybrid_nlp" and not candidates):
                candidates.extend(dependency_candidates(sent))

            for source, relation, target, rule_id in candidates:
                source_key = source.ent_id_
                target_key = target.ent_id_
                if source_key == target_key:
                    continue

                a = entites.get(source_key)
                b = entites.get(target_key)
                if a is None or b is None:
                    continue

                if not valid_relation(a, relation, b):
                    continue

                confidence = 1.0
                if confidence < self.min_confidence:
                    continue

                key = (source_key, relation, target_key)
                relationships.setdefault(key, {
                    "source": a["name"],
                    "target": b["name"],
                    "relation": relation,
                    "confidence": confidence,
                    "rule_id": rule_id,
                    "evidence_text": sent.text,
                    "start_char": sent.start_char,
                    "end_char": sent.end_char
                })

        return {
            "entities": list(entites.values()),
            "relationships": list(relationships.values())
        }
    
    def extract(self, text: str) -> dict:
        doc = self.nlp(text)
        return self.extract_doc(doc)

    def extract_batch(self, texts, batch_size: int = 128, workers: int = 1):
        for doc in self.nlp.pipe(texts, batch_size=batch_size, n_process=workers):
            yield self.extract_doc(doc)


def extract_graph_from_chunk(cfg: dict, *, title: str, text: str, filter_score: int = 0, filter_groups=(), engine: GraphExtractor | None = None) -> dict:
    if engine is None:
        engine = GraphExtractor(cfg)
    return engine.extract(text)