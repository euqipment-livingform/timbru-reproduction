import json
from pathlib import Path
import torch
import torch.nn.functional as F

def bits_to_sign(bits: torch.Tensor) -> torch.Tensor:
    if not torch.all((bits == 0) | (bits == 1)): raise ValueError("Payload bits must contain only 0 or 1")
    return bits.to(dtype=torch.float32) * 2.0 - 1.0

def generate_key(feature_dim: int, payload_bits: int, seed: int, device: torch.device) -> torch.Tensor:
    if payload_bits > feature_dim: raise ValueError(f"payload_bits={payload_bits} exceeds CLAP dimension={feature_dim}")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    gaussian = torch.randn(feature_dim, payload_bits, generator=generator, dtype=torch.float64)
    q, _ = torch.linalg.qr(gaussian, mode="reduced")
    return q.T.contiguous().to(device=device, dtype=torch.float32)

def save_key(path: str | Path, key: torch.Tensor, seed: int, metadata: dict) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"key": key.detach().cpu(), "seed": int(seed), "metadata": metadata}, path)
    path.with_suffix(path.suffix + ".json").write_text(json.dumps(metadata | {"seed": seed}, indent=2), encoding="utf-8")

def load_key(path: str | Path, device: torch.device) -> tuple[torch.Tensor, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    key = payload["key"].to(device=device, dtype=torch.float32)
    if not torch.allclose(key @ key.T, torch.eye(key.shape[0], device=device), atol=1e-4): raise ValueError("Saved key rows are not orthonormal")
    return key, payload.get("metadata", {})

def project(features: torch.Tensor, key: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return (features * scale) @ key.T

def message_loss(projections: torch.Tensor, bits: torch.Tensor, margin: float) -> torch.Tensor:
    signs = bits_to_sign(bits).to(projections.device)
    return F.relu(float(margin) - signs * projections).mean()

def decode_bits(projections: torch.Tensor) -> torch.Tensor:
    return (projections >= 0).to(torch.int64)

def bit_metrics(predicted: torch.Tensor, target: torch.Tensor) -> dict:
    predicted, target = predicted.reshape(-1).long(), target.reshape(-1).long()
    if predicted.numel() != target.numel():
        raise ValueError(f"Prediction has {predicted.numel()} bits; target has {target.numel()}")
    errors = int((predicted != target).sum().item())
    return {"bit_errors": errors, "ber": errors / max(1, target.numel()), "exact_match": errors == 0}
