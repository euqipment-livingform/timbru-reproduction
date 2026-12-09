from pathlib import Path
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

def load_audio(path: str | Path, sample_rate: int = 44100, channels: int = 2) -> torch.Tensor:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = torch.from_numpy(audio.T.copy())
    if x.shape[0] == 1 and channels == 2: x = x.repeat(2, 1)
    elif x.shape[0] > channels: x = x[:channels]
    if sr != sample_rate: x = torchaudio.functional.resample(x, sr, sample_rate)
    return x.contiguous()

def save_audio(path: str | Path, audio: torch.Tensor, sample_rate: int, subtype: str = "PCM_16") -> dict:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    x = audio.detach().float().cpu().squeeze(0)
    if x.ndim == 1: x = x.unsqueeze(0)
    peak = float(x.abs().max()) if x.numel() else 0.0
    clipped_fraction = float((x.abs() > 1.0).float().mean()) if x.numel() else 0.0
    sf.write(str(path), x.clamp(-1, 1).T.numpy(), sample_rate, subtype=subtype)
    return {"peak_before_save": peak, "out_of_range_fraction": clipped_fraction, "subtype": subtype}

def match_length(x: torch.Tensor, length: int) -> torch.Tensor:
    if x.shape[-1] >= length: return x[..., :length]
    return F.pad(x, (0, length - x.shape[-1]))

def fixed_duration_clip(audio: torch.Tensor, sample_rate: int, duration_seconds: float, start_seconds: float = 0.0) -> tuple[torch.Tensor, dict]:
    if start_seconds < 0: raise ValueError("start_seconds must be non-negative")
    start = int(round(start_seconds * sample_rate))
    length = int(round(duration_seconds * sample_rate))
    if length < 1: raise ValueError("duration_seconds must produce at least one sample")
    available = max(0, audio.shape[-1] - start)
    clip = audio[..., start:start + length]
    original_length = clip.shape[-1]
    if original_length < length: clip = F.pad(clip, (0, length-original_length))
    return clip, {"start_sample": start, "start_seconds": start / sample_rate,
                  "source_available_samples": available, "unpadded_samples": original_length,
                  "padding_samples": length-original_length, "sample_rate": sample_rate,
                  "duration_seconds": duration_seconds}

def clap_input(audio: torch.Tensor, source_rate: int = 44100, target_rate: int = 48000, max_seconds: int = 10) -> torch.Tensor:
    if audio.ndim == 2: mono = audio.mean(dim=0, keepdim=True)
    elif audio.ndim == 3: mono = audio.mean(dim=1)
    else: raise ValueError(f"Expected [C,T] or [B,C,T], got {tuple(audio.shape)}")
    if source_rate != target_rate: mono = torchaudio.functional.resample(mono, source_rate, target_rate)
    n = target_rate * max_seconds
    if mono.shape[-1] > n: mono = mono[..., :n]
    elif mono.shape[-1] < n:
        repeats = (n + mono.shape[-1] - 1) // mono.shape[-1]
        mono = mono.repeat(1, repeats)[..., :n]
    return mono

def differentiable_resample(audio: torch.Tensor, source_rate: int, target_rate: int) -> torch.Tensor:
    return audio if source_rate == target_rate else torchaudio.functional.resample(audio, source_rate, target_rate)
