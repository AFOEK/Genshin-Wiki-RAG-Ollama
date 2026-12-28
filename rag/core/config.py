import os
import yaml
import logging
import torch
import faiss

from copy import deepcopy
from pathlib import Path

RAG_ROOT = Path(__file__).resolve().parents[1]
VALID_PROFILES = {"hpc", "rpi5", "default"}
_INTEROP_SET = False

def deep_merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)

    return result

def read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        return {}

    if not isinstance(data, dict):
        raise ValueError(f"YAML file {path} does not contain a valid dictionary.")

    return data

def load_config(profile: str | None = None, config_path: str | Path | None = None) -> dict:
    profile = profile or os.getenv("RAG_PROFILE") or ("hpc" if os.getenv("SLURM_JOB_ID") else "default")
    profile = profile.strip().lower()
    if  profile not in VALID_PROFILES:
        raise ValueError(f"Invalid profile '{profile}'. Valid profiles are: {VALID_PROFILES}")

    if config_path is None:
        base_path = RAG_ROOT / "config.yaml"
    else:
        base_path = Path(config_path).expanduser()
        if not base_path.is_absolute() and not base_path.exists():
            # Try the repo root first (most callers use "rag/config.yaml")
            candidate = RAG_ROOT.parent / base_path
            if candidate.exists():
                base_path = candidate
            else:
                # Fall back to the rag/ directory (some callers use just "config.yaml")
                candidate = RAG_ROOT / base_path.name
                if candidate.exists():
                    base_path = candidate
                    
    cfg = read_yaml(base_path)
    PROFILE_ROOT = RAG_ROOT.parent / "profile"
    profile_files = {
        "default": "default.yaml",
        "hpc": "hpc.yaml",
        "rpi5": "rpi.yaml",
    }
    profile_path = PROFILE_ROOT / profile_files[profile]
    cfg = deep_merge(cfg, read_yaml(profile_path))
    apply_source_overrides(cfg)
    storage = cfg.setdefault("storage", {})
    if storage_root := os.getenv("RAG_STORAGE_ROOT"):
        storage["primary_root"] = storage_root

    for key in ("primary_root", "secondary_root"):
        if storage.get(key):
            value = str(storage[key])
            value = value.replace("${HOME}", str(Path.home()))
            value = value.replace("$HOME", str(Path.home()))
            storage[key] = os.path.expanduser(os.path.expandvars(value))

    runtime = cfg.setdefault("runtime", {})
    qcfg = cfg.setdefault("quantum_peft", {})
    ollama = cfg.setdefault("ollama", {})
    env_overrides = {
        "RAG_EMBEDDING_PROVIDER": (runtime, "embedding_provider"),
        "RAG_HQ_MODEL_DIR": (qcfg, "model_dir"),
        "RAG_HQ_MODEL_ID": (qcfg, "model_id"),
        "RAG_OLLAMA_EMBEDDING_MODEL": (ollama, "embedding_model"),
        "RAG_OLLAMA_URL": (ollama, "base_url"),
    }
    for env_name, (section, key) in env_overrides.items():
        value = os.getenv(env_name)
        if value:
            section[key] = value

    cfg["_active_profile"] = profile
    validate_config(cfg)
    return cfg

def apply_source_overrides(cfg: dict) -> None:
    overrides = cfg.pop("source_overrides", {}) or {}
    sources = {
        source["name"]: source for source in cfg.get("sources", [])
    }

    for name, override in overrides.items():
        if name not in sources:
            raise ValueError(f"Source '{name}' not found in configuration.")
        merged = deep_merge(sources[name], override)
        sources[name].clear()
        sources[name].update(merged)

def validate_config(cfg: dict) -> None:
    runtime = cfg.get("runtime", {})
    provider = runtime.get("embedding_provider", "ollama")
    if provider not in {"ollama", "llamacpp", "llama.cpp", "quantum_peft",}:
        raise ValueError(f"Unsupported embedding provider: {provider}")

    if provider == "quantum_peft":
        qcfg = cfg.get("quantum_peft", {})
        for key in ("model_dir", "model_id"):
            if not qcfg.get(key):
                raise ValueError(f"quantum_peft.{key} is required")

    if int(cfg.get("threading", {}).get("embed_batch_size", 32)) < 1:
        raise ValueError("Invalid embedding batch size")

    for key in ("primary_root", "secondary_root"):
        value = cfg.get("storage", {}).get(key)
        if value and ("$" in str(value)):
            raise ValueError(f"Unresolved storage variable: {value}")

def available_cpu_threads() -> int:
    available = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        available = min(available, len(os.sched_getaffinity(0)),)

    slurm_threads = os.getenv("SLURM_CPUS_PER_TASK")
    if slurm_threads:
        available = min(available, int(slurm_threads),)

    return max(1, available)

def resolve_thread_count(value, *, limit=None) -> int:
    available = available_cpu_threads()
    if limit is not None:
        available = min(available, int(limit))

    if value is None or str(value).lower() == "auto":
        return available

    requested = int(value)
    if requested < 1:
        raise ValueError("Thread count must be positive")

    return min(requested, available)

def configure_runtime(cfg: dict) -> None:
    global _INTEROP_SET
    log = logging.getLogger(__name__)
    runtime = cfg.get("runtime", {}) or {}
    cpu_threads = resolve_thread_count(runtime.get("cpu_threads", "auto"))
    torch_threads = resolve_thread_count(runtime.get("torch_threads", "auto"), limit=cpu_threads,)
    faiss_threads = resolve_thread_count(cfg.get("faiss", {}).get("threads", "auto"), limit=cpu_threads,)
    torch.set_num_threads(torch_threads)
    if not _INTEROP_SET:
        try:
            torch.set_num_interop_threads(resolve_thread_count(runtime.get("torch_interop_threads", 1), limit=cpu_threads,))
            _INTEROP_SET = True
        except RuntimeError:
            log.warning("[RUNTIME] torch interop threads already set; ignoring")
    faiss.omp_set_num_threads(faiss_threads)
    log.info("[RUNTIME] CPU=%d PyTorch=%d FAISS=%d", cpu_threads, torch_threads, faiss_threads,)