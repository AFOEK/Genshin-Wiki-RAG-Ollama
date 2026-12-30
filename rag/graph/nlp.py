import spacy
import warnings

warnings.filterwarnings("ignore", message=r"This function is deprecated.*", module=r"^thinc\.util$", lineno=401)

def create_nlp(method: str, model: str = "en_core_web_sm", device: str = "cpu"):
    if device == "cuda":
        spacy.require_gpu()
    elif device == "auto":
        spacy.prefer_gpu()
    elif device == "cpu":
        spacy.require_cpu()
    else:
        raise ValueError(f"Unsupported NLP device: {device}")

    if method == "symbolic":
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
    elif method == "hybrid_nlp":
        nlp = spacy.load(model, exclude=["ner"],)
    else:
        raise ValueError(f"Unsupported extraction method: {method}")

    return nlp