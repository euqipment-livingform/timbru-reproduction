from pathlib import Path
import hashlib
import torch
import torch.nn.functional as F

def module_state_sha256(module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8")); digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii")); digest.update(value.numpy().tobytes())
    return digest.hexdigest()

def resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available(): raise RuntimeError(f"Requested {name}, but CUDA is unavailable")
    return device

class OobleckVAE:
    def __init__(self, repo: str, subfolder: str, local_path: str | Path | None, device: torch.device):
        from diffusers import AutoencoderOobleck
        source = str(local_path) if local_path and Path(local_path).exists() else repo
        # Both the Hub repo and the downloaded repo snapshot contain the VAE in `vae/`.
        kwargs = {"subfolder": subfolder}
        self.model = AutoencoderOobleck.from_pretrained(source, local_files_only=True, **kwargs).to(device).eval()
        self.device = device
        for p in self.model.parameters(): p.requires_grad_(False)
        ratios = getattr(self.model.config, "downsampling_ratios", [2, 4, 4, 8, 8])
        self.downsampling_factor = int(torch.tensor(ratios).prod().item())
        self.scaling_factor = float(getattr(self.model.config, "scaling_factor", 1.0))
        self.weights_sha256 = module_state_sha256(self.model)

    def encode(self, audio: torch.Tensor) -> tuple[torch.Tensor, int]:
        audio = audio.to(self.device); length = audio.shape[-1]
        padded = ((length + self.downsampling_factor - 1) // self.downsampling_factor) * self.downsampling_factor
        audio = F.pad(audio, (0, padded - length))
        with torch.no_grad():
            encoded = self.model.encode(audio)
            dist = encoded.latent_dist if hasattr(encoded, "latent_dist") else encoded[0]
            latent = dist.mean if hasattr(dist, "mean") else dist
        # Match the Stable Audio pipeline convention: scaled latent into the
        # optimization space, then undo scaling in decode().
        return (latent.detach() * self.scaling_factor), length

    def decode(self, latent: torch.Tensor, length: int) -> torch.Tensor:
        decoded = self.model.decode(latent / self.scaling_factor)
        audio = decoded.sample if hasattr(decoded, "sample") else decoded[0]
        return audio[..., :length]

class ClapEncoder:
    def __init__(self, checkpoint: str | Path, architecture: str, device: torch.device):
        import laion_clap
        self.device = device
        checkpoint = Path(checkpoint)
        if not checkpoint.exists(): raise FileNotFoundError(f"CLAP checkpoint not found: {checkpoint}; download explicitly first")
        self.model = laion_clap.CLAP_Module(enable_fusion=False, amodel=architecture, device=str(device))
        self.model.load_ckpt(ckpt=str(checkpoint)); self.model.eval()
        for p in self.model.parameters(): p.requires_grad_(False)
        self.weights_sha256 = module_state_sha256(self.model)

    def __call__(self, mono_48k: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        embedding = self.model.get_audio_embedding_from_data(x=mono_48k.to(self.device), use_tensor=True)
        return F.normalize(embedding, dim=-1) if normalize else embedding

def load_models(cfg: dict, device: torch.device):
    from .config import project_path
    models = cfg["models"]
    vae = OobleckVAE(models["vae_repo"], models["vae_subfolder"], project_path(cfg, models["vae_local_path"]), device)
    clap = ClapEncoder(project_path(cfg, models["clap_checkpoint"]), models["clap_architecture"], device)
    return vae, clap
