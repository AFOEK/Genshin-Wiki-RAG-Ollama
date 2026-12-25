import json
import logging
import hashlib
import random
import torch

import torch.nn.functional as F

from pathlib import Path
from copy import deepcopy
from safetensors.torch import save_file

from .custom_peft import configs
from .custom_peft.HybridQuantumRetriever import HybridQuantumRetriever
from core.config import resolve_thread_count
from core.paths import resolve_storage_root

log = logging.getLogger(__name__)

SUPPORTED_MODES = {
    "lora": "classical_lora",
    "dvora": "classical_dvora",
}

def normalize_mode(mode: str) -> str:
    mode = str(mode).strip().lower()
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported embedding fine-tune mode: {mode}")
    return mode

def embedding_adapter_config(cfg, mode):
    acfg = cfg["peft"][mode]
    return {
        "rank": int(acfg["r"]),
        "alpha": float(acfg["alpha"]),
        "dropout": float(acfg.get("dropout", 0.05)),
    }

def resolve_training_path(cfg, value) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = resolve_storage_root(cfg) / path

    return path.resolve()

def resolve_model_dir(cfg, mode) -> Path:
    ecfg = cfg["peft"]["embedding"]
    path = ecfg["output_dir"].format(mode=mode, method=mode, run_id=ecfg["run_id"],)
    return resolve_training_path(cfg, path)

def read_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def load_retrieval_splits(cfg):
    ecfg = cfg["peft"]["embedding"]
    pairs = read_jsonl(resolve_training_path(cfg, ecfg["pairs_file"]))
    train_sft = read_jsonl(resolve_training_path(cfg, ecfg["train_split"]))
    val_sft = read_jsonl(resolve_training_path(cfg, ecfg["val_split"]))
    train_ids = {row["id"] for row in train_sft}
    val_ids = {row["id"] for row in val_sft}
    if train_ids & val_ids:
        raise RuntimeError("Train/validation ID leakage")

    train_rows = []
    val_rows = []
    for row in pairs:
        origin = row["origin_record_id"]
        if origin in train_ids:
            train_rows.append(row)
        elif origin in val_ids:
            val_rows.append(row)

    if not train_rows or not val_rows:
        raise RuntimeError("Retrieval training or validation split is empty")

    train_docs = {row["positive"]["doc_id"] for row in train_rows}
    val_docs = {row["positive"]["doc_id"] for row in val_rows}
    if train_docs & val_docs:
        raise RuntimeError("Positive document leakage")

    def question_key(row):
        return " ".join(row["query"].casefold().split())

    train_questions = {question_key(r) for r in train_rows}
    val_questions = {question_key(r) for r in val_rows}
    if train_questions & val_questions:
        raise RuntimeError("Question leakage")

    log.info("[FINETUNE] train=%d validation=%d unmatched=%d", len(train_rows), len(val_rows), len(pairs) - len(train_rows) - len(val_rows),)
    return train_rows, val_rows

def document_text(row, include_title=True):
    text = str(row.get("text") or "")
    if include_title:
        title = str(row.get("title") or "")
        text = f"{title.strip()}\n{text}".strip()

    return text

def retrieval_loss(model, rows, ecfg):
    queries = []
    documents = []
    group_sizes = []
    max_negatives = int(ecfg.get("max_negatives", 2))
    temperature = float(ecfg.get("temperature", 0.05))
    if max_negatives < 1 or temperature <= 0:
        raise ValueError("Invalid contrastive settings")

    include_title = ecfg.get("include_document_title", True)
    for row in rows:
        positive = row["positive"]
        negatives = (row.get("hard_negatives", []) + row.get("easy_negatives", []))
        selected = []
        seen = {positive["chunk_id"]}
        for negative in negatives:
            if negative["chunk_id"] in seen:
                continue

            if negative["doc_id"] == positive["doc_id"]:
                continue

            seen.add(negative["chunk_id"])
            selected.append(negative)

            if len(selected) >= max_negatives:
                break

        if not selected:
            continue

        queries.append(row["query"])
        candidates = [positive, *selected]
        documents.extend(document_text(doc, include_title) for doc in candidates)
        group_sizes.append(len(candidates))

    if not queries:
        raise RuntimeError("Batch contains no usable contrastive pairs")

    q_vectors = model.encode_texts(queries, max_length=ecfg["query_max_length"], is_query=True,)
    d_vectors = model.encode_texts(documents, max_length=ecfg["document_max_length"], is_query=False,)

    losses = []
    offset = 0

    for i, size in enumerate(group_sizes):
        candidates = d_vectors[offset:offset + size]
        logits = (q_vectors[i] @ candidates.T) / temperature
        target = torch.zeros(1, dtype=torch.long, device=logits.device,)
        losses.append(F.cross_entropy(logits.unsqueeze(0), target,))
        offset += size

    return torch.stack(losses).mean()

def export_embedding_adapter(model, cfg, mode, validation_loss):
    ecfg = cfg["peft"]["embedding"]
    acfg = embedding_adapter_config(cfg, mode)
    output_dir = resolve_model_dir(cfg, mode)
    output_dir.mkdir(parents=True, exist_ok=False,)
    state = {f"adapter.{name}": tensor.detach().cpu().contiguous() for name, tensor in model.adapter.state_dict().items()}
    weights_path = output_dir / "adapter.safetensors"
    save_file(state, str(weights_path))
    with weights_path.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()

    metadata = {
        "architecture": "HybridQuantumRetriever",
        "adapter_mode": SUPPORTED_MODES[mode],

        "base_model": ecfg["base_model"],
        "rank": acfg["rank"],
        "alpha": acfg["alpha"],
        "dropout": acfg["dropout"],

        "pooling_mode": model.pooling_mode,
        "query_prefix": model.query_prefix,
        "document_prefix": model.document_prefix,
        "max_length": model.model_max_length,

        "query_max_length": ecfg["query_max_length"],
        "document_max_length": ecfg["document_max_length"],
        "include_document_title": ecfg["include_document_title"],

        "embedding_dimension": model.encoder.config.hidden_size,

        "quantum_layers": 1,
        "quantum_dropout": 0.0,
        "shots": None,
        "diff_method": "parameter-shift",
        "use_ibm_fake_noise": False,

        "seed": ecfg["seed"],
        "validation_loss": float(validation_loss),
        "safetensors_sha256": checksum,
        "reconstructed_frozen_parameters": False,
    }
    model.tokenizer.save_pretrained(str(output_dir))
    (output_dir / "quantum_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8",)
    return output_dir


def train_embedding(cfg, mode):
    mode = normalize_mode(mode)
    ecfg = cfg["peft"]["embedding"]
    if not ecfg.get("train_enabled", True):
        raise RuntimeError("Embedding training is disabled for this profile")
    acfg = embedding_adapter_config(cfg, mode)
    tcfg = cfg["peft"]["training"] | ecfg.get("training", {})

    # Apply active storage profile.
    configs.configure_peft_paths(resolve_storage_root(cfg), ecfg,)

    # Apply active CPU configuration.
    configs.CPU_THREADS = resolve_thread_count(cfg.get("runtime", {}).get("cpu_threads", "auto"))
    output_dir = resolve_model_dir(cfg, mode)
    if output_dir.exists():
        raise FileExistsError(f"Checkpoint already exists: {output_dir}. Select a different run_id.")

    seed = int(ecfg.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    device = str(ecfg.get("device", "auto"))
    if device == "auto":
        device = ("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    train_rows, val_rows = load_retrieval_splits(cfg)
    model = HybridQuantumRetriever(
        model_name=ecfg["base_model"],
        adapter_mode=SUPPORTED_MODES[mode],
        rank=int(acfg["rank"]),
        alpha=float(acfg["alpha"]),
        dropout=float(acfg["dropout"]),
        encoder_device=device,
        use_ibm_fake_noise=False,
    )

    model.encoder.eval()
    optimizer = torch.optim.AdamW(
        [
            p for p in model.adapter.parameters()
            if p.requires_grad
        ],
        lr=float(tcfg["learning_rate"]),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
    )

    batch_size = int(tcfg["batch_size"])
    accumulation = int(tcfg.get("gradient_accumulation_steps", 1))
    epochs = int(tcfg["epochs"])

    if min(batch_size, accumulation, epochs) < 1:
        raise ValueError("Invalid training configuration")

    best_loss = float("inf")
    best_state = None

    for epoch in range(epochs):
        model.adapter.train()
        random.shuffle(train_rows)

        optimizer.zero_grad(set_to_none=True)

        batches = [
            train_rows[i:i + batch_size]
            for i in range(0, len(train_rows), batch_size)
        ]

        train_loss = 0.0
        for step, batch in enumerate(batches):
            loss = retrieval_loss(model, batch, ecfg)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Nonfinite training loss")

            train_loss += loss.item()
            group_start = (step // accumulation) * accumulation
            group_size = min(accumulation, len(batches) - group_start,)
            (loss / group_size).backward()
            if ((step + 1) % accumulation == 0 or step + 1 == len(batches)):
                torch.nn.utils.clip_grad_norm_(model.adapter.parameters(), 2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        model.eval()
        val_losses = []
        with torch.no_grad():
            for i in range(0, len(val_rows), batch_size):
                batch = val_rows[i:i + batch_size]
                loss = retrieval_loss(model, batch, ecfg)
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Nonfinite validation loss")

                val_losses.append(loss.item())

        val_loss = sum(val_losses) / len(val_losses)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.adapter.state_dict().items()
            }

        log.info("[FINETUNE] epoch=%d/%d train_loss=%.6f val_loss=%.6f", epoch + 1, epochs, train_loss / len(batches), val_loss,)

    if best_state is None:
        raise RuntimeError("No valid checkpoint")

    model.adapter.load_state_dict(best_state)
    model.eval()
    output_dir = export_embedding_adapter(model, cfg, mode, best_loss,)
    log.info("[FINETUNE] Saved model=%s", output_dir)
    return output_dir

def configure_finetune_embedding(cfg, mode):
    mode = normalize_mode(mode)

    cfg = deepcopy(cfg)
    ecfg = cfg["peft"]["embedding"]

    model_dir = resolve_model_dir(cfg, mode)

    metadata_path = model_dir / "quantum_config.json"
    weights_path = model_dir / "adapter.safetensors"

    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)

    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)

    meta = json.loads(metadata_path.read_text(encoding="utf-8"))

    if meta["adapter_mode"] != SUPPORTED_MODES[mode]:
        raise RuntimeError("Checkpoint adapter mode does not match")

    with weights_path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()

    if digest != meta["safetensors_sha256"]:
        raise RuntimeError("Checkpoint checksum mismatch")

    signature = hashlib.sha256(metadata_path.read_bytes() + digest.encode()).hexdigest()

    runtime = cfg.setdefault("runtime", {})
    runtime["embedding_provider"] = "quantum_peft"
    runtime["faiss_expected_model"] = "runtime"
    runtime["faiss_model_mismatch"] = "error"

    cfg["quantum_peft"] = {
        "model_dir": str(model_dir),
        "model_id": f"classical-{mode}-{signature[:16]}",
        "weights_kind": "adapter",
        "device": ecfg["device"],
        "auto_prepare": True,
        "batch_size": ecfg["inference_batch_size"],
        "query_max_length": meta["query_max_length"],
        "document_max_length": meta["document_max_length"],
        "include_document_title": meta["include_document_title"],
    }

    workspace = cfg.setdefault("embedding_workspace", {})

    workspace["enabled"] = True
    workspace["snapshot_mode"] = "full"

    return cfg