from pathlib import Path
import time
import torch
import torchaudio
import wavmark
from .audio import save_audio
from .config import sha256_file

def wavmark_encode(audio: torch.Tensor, bits: list[int], output_path: str | Path, model=None):
    model = model or load_wavmark_model()
    device = next(model.parameters()).device
    weight_hash = getattr(model, "_timbru_weight_sha256", None) or model_sha256(model)
    mono16 = torchaudio.functional.resample(audio.mean(dim=0), 44100, 16000).cpu().numpy()
    message = torch.tensor(bits, dtype=torch.float32).cpu().numpy()
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device); torch.cuda.synchronize(device)
    start = time.perf_counter()
    encoded, _ = wavmark.encode_watermark(model, mono16, message)
    if device.type == "cuda": torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    encoded = torch.as_tensor(encoded, dtype=torch.float32).reshape(1, -1)
    save_audio(output_path, encoded, 16000)
    reference_path = Path(output_path).with_name(Path(output_path).stem + ".reference.wav")
    save_audio(reference_path, torch.as_tensor(mono16, dtype=torch.float32).reshape(1, -1), 16000)
    return {"audio_path": str(output_path), "encode_seconds": elapsed, "sample_rate": 16000,
            "channels": 1, "reference": "16 kHz mono input", "reference_path": str(reference_path),
            "reference_sha256": sha256_file(reference_path), "audio_sha256": sha256_file(output_path),
            "wavmark_weights_sha256": weight_hash, "cuda_peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None}

def wavmark_decode(audio_path: str | Path, target_rate: int = 16000):
    model = load_wavmark_model()
    waveform, sr = torchaudio.load(str(audio_path))
    mono = waveform.mean(dim=0)
    if sr != target_rate: mono = torchaudio.functional.resample(mono, sr, target_rate)
    if next(model.parameters()).device.type == "cuda": torch.cuda.synchronize(next(model.parameters()).device)
    start = time.perf_counter()
    payload, info = wavmark.decode_watermark(model, mono.numpy(), show_progress=False)
    if next(model.parameters()).device.type == "cuda": torch.cuda.synchronize(next(model.parameters()).device)
    decoded = None if payload is None else torch.as_tensor(payload).long()
    return decoded, info, time.perf_counter()-start

def load_wavmark_model(device: torch.device | None = None, checkpoint: str | Path | None = None):
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if checkpoint is not None and not Path(checkpoint).is_file():
        raise FileNotFoundError(f"WavMark checkpoint not found: {checkpoint}")
    kwargs = {"path": str(checkpoint)} if checkpoint is not None else {}
    model = wavmark.load_model(**kwargs).to(device).eval()
    model._timbru_weight_sha256 = model_sha256(model)
    return model

def model_sha256(model) -> str:
    import hashlib
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8")); digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii")); digest.update(value.numpy().tobytes())
    return digest.hexdigest()

def wavmark_decode_array(audio: torch.Tensor, sample_rate: int = 16000, model=None):
    model = model or load_wavmark_model()
    signal = audio.detach().float().cpu().numpy().reshape(-1)
    device = next(model.parameters()).device
    if device.type == "cuda": torch.cuda.synchronize(device)
    start = time.perf_counter()
    payload, info = wavmark.decode_watermark(model, signal, show_progress=False)
    if device.type == "cuda": torch.cuda.synchronize(device)
    decoded = None if payload is None else torch.as_tensor(payload).long()
    return decoded, info, time.perf_counter()-start
