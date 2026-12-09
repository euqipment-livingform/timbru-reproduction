from __future__ import annotations
import hashlib, json, random, math
from pathlib import Path
from typing import Any
import numpy as np
import yaml

def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    if cfg.get("clap", {}).get("feature_mode") != "normalized":
        raise ValueError("LAION-CLAP's high-level tensor interface returns normalized embeddings; only feature_mode='normalized' is supported")
    if cfg.get("loss", {}).get("adversarial_enabled") is not False:
        raise ValueError("Adversarial loss is not implemented in this mel-only reproduction")
    if cfg.get("optimization", {}).get("residual_init") != "zeros":
        raise ValueError("Only residual_init='zeros' is implemented")
    optimization = cfg.get("optimization", {})
    for name in ("max_steps", "monitor_every", "checkpoint_every", "patience_steps"):
        if int(optimization.get(name, 0)) < 1: raise ValueError(f"optimization.{name} must be a positive integer")
    probabilities = optimization.get("attack_probabilities", [])
    if not isinstance(probabilities, list) or len(probabilities) not in (4, 5):
        raise ValueError("attack_probabilities must contain four legacy or five current values")
    try:
        probabilities = [float(p) for p in probabilities]
    except (TypeError, ValueError) as error:
        raise ValueError("attack_probabilities must be numeric") from error
    if any(not math.isfinite(p) or p < 0 for p in probabilities) or abs(sum(probabilities) - 1.0) > 1e-6:
        raise ValueError("attack_probabilities must be finite, non-negative, and sum to 1")
    if len(probabilities) == 5 and int(optimization.get("mp3_bitrate", 0)) < 1:
        raise ValueError("Five-condition training requires optimization.mp3_bitrate > 0")
    monitors = optimization.get("monitor_attacks", [])
    supported = {"none", "noise", "crop", "resample", "mp3"}
    if not isinstance(monitors, list) or not monitors or any(not isinstance(item, dict) or item.get("name") not in supported for item in monitors):
        raise ValueError("monitor_attacks must be a non-empty list of supported fixed attacks")
    names = [item["name"] for item in monitors]
    if len(names) != len(set(names)):
        raise ValueError("monitor_attacks cannot contain duplicate attack names")
    required = {"noise": {"std"}, "crop": {"keep"}, "resample": {"rate"}, "mp3": {"bitrate", "seed"}}
    for item in monitors:
        name = item["name"]
        if name != "none" and "seed" not in item:
            raise ValueError(f"monitor attack {name!r} requires seed")
        missing = required.get(name, set()) - item.keys()
        if missing:
            raise ValueError(f"monitor attack {name!r} is missing parameters: {sorted(missing)}")
        for key, value in item.items():
            if key == "name": continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"monitor attack {name!r} parameter {key!r} must be finite numeric")
        if name == "mp3" and int(item["bitrate"]) < 1:
            raise ValueError("MP3 monitor bitrate must be positive")
    if len(probabilities) == 5 and set(names) != {"none", "noise", "crop", "resample", "mp3"}:
        raise ValueError("Five-condition training requires exactly one monitor for each fixed training condition")
    if int(cfg.get("payload_bits", 0)) < 1: raise ValueError("payload_bits must be positive")
    cfg["_config_path"] = str(path)
    root = Path(cfg.get("project_root", ".")).expanduser()
    cfg["_project_root"] = str((path.parent.parent / root).resolve())
    return cfg

def project_path(cfg: dict[str, Any], value: str | Path) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else Path(cfg["_project_root"]) / p

def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): digest.update(chunk)
    return digest.hexdigest()

def atomic_json(path: str | Path, obj: Any) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)
