import torch
import torchaudio
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
import soundfile as sf
from .config import project_path, sha256_file

_DAC_CACHE = {}

@lru_cache(maxsize=1)
def ffmpeg_version():
    try:
        completed = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
    except OSError as error:
        return f"unavailable: {error}"
    if completed.returncode:
        return f"unavailable: {completed.stderr.strip()}"
    return completed.stdout.splitlines()[0] if completed.stdout.splitlines() else "unknown"

def dac_reencode(audio: torch.Tensor, sample_rate: int, checkpoint: str | Path | None = None):
    import dac
    device = audio.device
    key = (str(device), str(checkpoint))
    if key not in _DAC_CACHE:
        model_path = Path(checkpoint) if checkpoint is not None else dac.utils.download(model_type="44khz")
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"DAC checkpoint not found: {model_path}")
        model = dac.DAC.load(model_path).to(device).eval()
        for parameter in model.parameters(): parameter.requires_grad_(False)
        _DAC_CACHE[key] = (model, str(model_path), sha256_file(model_path))
    model, model_path, weights_sha256 = _DAC_CACHE[key]
    x = audio.detach().float()
    channels = x.shape[-2]
    x = x.reshape(1, channels, -1).reshape(channels, 1, x.shape[-1])
    model_rate = int(model.sample_rate)
    if sample_rate != model_rate:
        x = torchaudio.functional.resample(x, sample_rate, model_rate)
    x = model.preprocess(x, model_rate)
    with torch.inference_mode():
        z, _, _, _, _ = model.encode(x)
        y = model.decode(z)
    y = y.reshape(1, channels, -1)
    if model_rate != sample_rate: y = torchaudio.functional.resample(y, model_rate, sample_rate)
    target_length = audio.shape[-1]
    if y.shape[-1] > target_length: y = y[..., :target_length]
    elif y.shape[-1] < target_length: y = torch.nn.functional.pad(y, (0, target_length-y.shape[-1]))
    return y, model_path, model_rate, weights_sha256

def apply_attack(audio: torch.Tensor, name: str, params: dict, generator: torch.Generator | None = None, source_rate: int = 44100) -> torch.Tensor:
    if name == "none": return audio
    if name == "noise":
        noise = torch.randn(audio.shape, device="cpu", dtype=audio.dtype, generator=generator).to(audio.device)
        return audio + noise * float(params["std"])
    if name == "crop":
        keep = float(params["keep"]); length = max(1, int(audio.shape[-1] * keep)); max_start = audio.shape[-1] - length
        # Draw normalized start position so 16 kHz and 44.1 kHz methods use
        # the same crop interval in seconds under an identical attack seed.
        fraction = float(torch.rand((), generator=generator).item())
        start = int(fraction * (max_start + 1)) if max_start else 0
        return audio[..., start:start+length]
    if name == "resample":
        rate = int(params["rate"])
        return torchaudio.functional.resample(torchaudio.functional.resample(audio, source_rate, rate), rate, source_rate)
    raise ValueError(f"Unknown differentiable attack: {name}")

def codec_roundtrip(audio: torch.Tensor, codec: str, bitrate: int, source_rate: int):
    """Run a real FFmpeg codec round trip and return a tensor aligned to input."""
    if codec not in {"mp3", "aac"}:
        raise ValueError(f"Unsupported codec: {codec}")
    if audio.ndim == 2:
        restore_unbatched = True
        batched = audio.unsqueeze(0)
    elif audio.ndim == 3 and audio.shape[0] == 1:
        restore_unbatched = False
        batched = audio
    else:
        raise ValueError("Codec roundtrip supports [channels, samples] or one [1, channels, samples] item")
    if batched.shape[1] not in (1, 2) or batched.shape[-1] < 1:
        raise ValueError("Codec roundtrip requires one or two channels and at least one sample")
    if int(bitrate) < 1 or int(source_rate) < 1:
        raise ValueError("bitrate and source_rate must be positive")
    original_shape, original_device, original_dtype = tuple(audio.shape), audio.device, audio.dtype
    x = batched.detach().float().cpu()[0]
    extension = ".mp3" if codec == "mp3" else ".m4a"
    with tempfile.TemporaryDirectory(prefix="timbru_codec_") as tmp:
        src, dst, decoded_wav = Path(tmp) / "input.wav", Path(tmp) / f"encoded{extension}", Path(tmp) / "decoded.wav"
        sf.write(str(src), x.T.numpy(), source_rate, subtype="PCM_16")
        encode_cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-b:a", str(int(bitrate)), str(dst)]
        completed = subprocess.run(encode_cmd, capture_output=True, text=True)
        if completed.returncode:
            raise RuntimeError(f"ffmpeg {codec} encode failed: {completed.stderr.strip()}")
        if not dst.is_file() or dst.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg {codec} encode produced an empty output")
        decode_cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(dst),
                      "-ar", str(source_rate), "-ac", str(x.shape[0]), "-c:a", "pcm_f32le", str(decoded_wav)]
        decoded_result = subprocess.run(decode_cmd, capture_output=True, text=True)
        if decoded_result.returncode:
            raise RuntimeError(f"ffmpeg {codec} decode failed: {decoded_result.stderr.strip()}")
        if not decoded_wav.is_file() or decoded_wav.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg {codec} decode produced an empty output")
        decoded, decoded_rate = sf.read(str(decoded_wav), dtype="float32", always_2d=True)
    if decoded.ndim != 2 or decoded.shape[0] < 1 or decoded.shape[1] != x.shape[0] or int(decoded_rate) < 1:
        raise RuntimeError(f"ffmpeg {codec} decode returned invalid audio shape/rate: {getattr(decoded, 'shape', None)}, {decoded_rate}")
    attacked = torch.from_numpy(decoded.T.copy())
    if not bool(torch.isfinite(attacked).all()):
        raise RuntimeError(f"ffmpeg {codec} decode returned non-finite samples")
    if decoded_rate != source_rate:
        attacked = torchaudio.functional.resample(attacked, decoded_rate, source_rate)
    if attacked.shape[-1] > original_shape[-1]:
        attacked = attacked[..., :original_shape[-1]]
    elif attacked.shape[-1] < original_shape[-1]:
        attacked = torch.nn.functional.pad(attacked, (0, original_shape[-1] - attacked.shape[-1]))
    attacked = attacked.unsqueeze(0).to(device=original_device, dtype=original_dtype)
    if restore_unbatched:
        attacked = attacked[0]
    if tuple(attacked.shape) != original_shape:
        raise RuntimeError(f"Codec alignment failed: expected {original_shape}, got {tuple(attacked.shape)}")
    return attacked, {"bitrate": int(bitrate), "codec": codec, "sample_rate": int(source_rate),
                      "input_shape": list(original_shape), "length_policy": "trim_or_zero_pad_to_input_length",
                      "ffmpeg_version": ffmpeg_version(),
                      "ffmpeg_encode_args": ["-b:a", str(int(bitrate))],
                      "ffmpeg_decode_args": ["-ar", str(source_rate), "-ac", str(x.shape[0]), "-c:a", "pcm_f32le"]}

def mp3_ste(audio: torch.Tensor, bitrate: int, source_rate: int):
    compressed, metadata = codec_roundtrip(audio, "mp3", bitrate, source_rate)
    # Real compression in the forward pass; identity surrogate in backward.
    return audio + (compressed - audio).detach(), metadata

def sample_training_attack(audio: torch.Tensor, cfg: dict, generator: torch.Generator):
    opt = cfg["optimization"]; names = ["none", "noise", "crop", "resample", "mp3"]
    idx = int(torch.multinomial(torch.tensor(opt["attack_probabilities"], dtype=torch.float32), 1, generator=generator).item())
    name = names[idx]
    if name == "none": params = {}
    elif name == "noise":
        lo, hi = opt["noise_std_range"]
        params = {"std": float(lo + (hi-lo)*torch.rand((), generator=generator).item())}
    elif name == "crop":
        lo, hi = opt["crop_keep_range"]
        params = {"keep": float(lo + (hi-lo)*torch.rand((), generator=generator).item())}
    elif name == "resample":
        rates = opt["resample_rates"]
        idx = int(torch.randint(len(rates), (1,), generator=generator).item())
        params = {"rate": rates[idx]}
    else:
        params = {"bitrate": int(opt["mp3_bitrate"])}
    if name == "mp3":
        attacked, metadata = mp3_ste(audio, params["bitrate"], int(cfg["audio"]["sample_rate"]))
        return attacked, name, params | {"codec_metadata": metadata}
    return apply_attack(audio, name, params, generator, int(cfg["audio"]["sample_rate"])), name, params

def apply_file_attack(audio: torch.Tensor, name: str, cfg: dict, seed: int = 0, source_rate: int = 44100):
    g = torch.Generator(device="cpu").manual_seed(seed); ev = cfg["evaluation"]
    if name == "none": params = {}
    elif name == "noise": params = {"std": ev["noise_std"]}
    elif name == "crop":
        keep = float(ev["crop_keep"])
        length = max(1, int(audio.shape[-1] * keep))
        max_start = audio.shape[-1] - length
        fraction = float(torch.rand((), generator=g).item())
        start = int(fraction * (max_start + 1)) if max_start else 0
        params = {"keep": keep, "start_sample": start, "start_seconds": start / source_rate,
                  "source_rate": source_rate, "length_samples": length}
        return audio[..., start:start+length], params
    elif name == "resample":
        params = {"rate": ev["resample_rate"]}
        attacked = apply_attack(audio, name, params, g, source_rate)
        if attacked.shape[-1] > audio.shape[-1]: attacked = attacked[..., :audio.shape[-1]]
        elif attacked.shape[-1] < audio.shape[-1]: attacked = torch.nn.functional.pad(attacked, (0, audio.shape[-1]-attacked.shape[-1]))
        return attacked, params | {"length_policy": "trim_or_zero_pad_to_input_length", "input_samples": audio.shape[-1]}
    elif name in ("mp3", "aac"):
        bitrate = int(ev["mp3_bitrate"] if name == "mp3" else ev["aac_bitrate"])
        attacked, metadata = codec_roundtrip(audio, name, bitrate, source_rate)
        return attacked, metadata
    elif name == "dac":
        checkpoint = project_path(cfg, cfg["models"].get("dac_checkpoint", "models/dac_44khz_8kbps.pth"))
        attacked, model_path, model_rate, weights_sha256 = dac_reencode(audio, source_rate, checkpoint)
        return attacked, {"codec": "DAC", "model_type": "44khz", "model_path": model_path,
                          "model_weights_sha256": weights_sha256,
                          "input_sample_rate": source_rate, "dac_sample_rate": model_rate,
                          "resampled_to_dac_rate": source_rate != model_rate,
                          "sample_rate_after_attack": source_rate}
    else: raise ValueError(f"Unknown evaluation attack: {name}")
    return apply_attack(audio, name, params, g, source_rate), params
