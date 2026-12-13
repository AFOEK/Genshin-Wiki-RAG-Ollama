import spacy

def create_nlp(method: str, model: str = "en_core_web_sm"):
    if method == "symbolic":
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
    elif method == "hybrid_nlp":
        nlp = spacy.load(model, exclude=["ner"])
    else:
        raise ValueError(f"Unknown NLP method: {method}")

    return nlp