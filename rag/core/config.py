import os
import yaml

from copy import deepcopy
from pathlib import Path

RAG_ROOT = Path(__file__).resolve().parents[1]
VALID_PROFILES = {"hpc", "rpi5", "default"}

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

    base_path = (Path(config_path) if config_path else RAG_ROOT / "config.yaml")
    cfg = read_yaml(base_path)
    profile_path = RAG_ROOT / f"config_{profile}.yaml"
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
            raise ValueError(
                f"Unresolved storage variable: {value}"
            )