from __future__ import annotations
import random
from pathlib import Path
import soundfile as sf
from .audio import load_audio
from .config import sha256_file, atomic_json

def make_manifest(root: str | Path, output: str | Path, seed: int, dev_songs: int = 5, eval_songs: int = 10,
                  sample_rate: int = 44100, seconds: int = 10) -> list[dict]:
    root, output = Path(root), Path(output)
    candidates = []
    skipped = []
    for subset in ("train", "test"):
        base = root / subset
        if base.exists():
            for p in sorted(base.glob("*/mixture.wav")):
                info = sf.info(str(p))
                candidates.append((subset, p, info))
    if not candidates:
        for p in sorted(root.glob("*/mixture.wav")):
            info = sf.info(str(p))
            candidates.append(("unknown", p, info))
    if not candidates: raise FileNotFoundError(f"No MUSDB mixture.wav files found under {root}")
    random.Random(seed).shuffle(candidates)
    has_official_splits = (root / "train").exists() or (root / "test").exists()
    if has_official_splits:
        pools = (("dev", [x for x in candidates if x[0] == "train"], dev_songs),
                 ("eval", [x for x in candidates if x[0] == "test"], eval_songs))
    else:
        pools = (("dev", candidates[:], dev_songs), ("eval", candidates[:], eval_songs))
    rows = []
    selected_paths = set()
    message_rng = random.Random(seed)
    used_messages = set()
    for split, items, desired_count in pools:
        accepted = 0
        for subset, path, info in items:
            if accepted >= desired_count: break
            if str(path.resolve()) in selected_paths: continue
            required = int(seconds * info.samplerate)
            if info.frames < required:
                skipped.append({"path": str(path), "split": split, "reason": "too_short", "available_frames": info.frames, "required_frames": required})
                continue
            max_start = info.frames - int(seconds * info.samplerate)
            start_rng = random.Random(f"{seed}:{path}")
            selected_audio, start = None, 0
            for _ in range(8):
                start = start_rng.randint(0, max_start) if max_start else 0
                with sf.SoundFile(str(path)) as source:
                    source.seek(start); selected_audio = source.read(required, dtype="float32", always_2d=True)
                if selected_audio.size and float((selected_audio ** 2).mean()) ** 0.5 > 1e-6: break
                selected_audio = None
            if selected_audio is None:
                skipped.append({"path": str(path), "split": split, "reason": "silent_candidate_windows"})
                continue
            message = message_rng.getrandbits(16)
            while message in used_messages: message = message_rng.getrandbits(16)
            used_messages.add(message)
            rows.append({"sample_id": path.parent.name, "source_path": str(path.resolve()), "song_id": path.parent.name,
                         "source_subset": subset, "split": split, "start_frame": start, "source_sample_rate": info.samplerate,
                         "sample_rate": sample_rate, "channels": 2, "duration_seconds": seconds,
                         "target_bits": [(message >> shift) & 1 for shift in range(15, -1, -1)],
                         "source_sha256": sha256_file(path), "seed": seed})
            selected_paths.add(str(path.resolve()))
            accepted += 1
    for row in rows:
        if sum(r["sample_id"] == row["sample_id"] for r in rows) > 1:
            row["sample_id"] = f"{row['source_subset']}_{row['sample_id']}"
    atomic_json(output, rows)
    atomic_json(output.with_name(output.stem + ".skipped.json"), skipped)
    counts = {split: sum(row["split"] == split for row in rows) for split in ("dev", "eval")}
    if counts != {"dev": dev_songs, "eval": eval_songs}:
        raise ValueError(f"Insufficient usable songs: {counts}; inspect {output.stem}.skipped.json")
    return rows

def read_manifest_audio(row: dict, sample_rate: int, channels: int, seconds: int):
    import torch
    x = load_audio(row["source_path"], sample_rate, channels)
    source_sr = int(row["source_sample_rate"])
    start = round(int(row["start_frame"]) * sample_rate / source_sr)
    length = seconds * sample_rate
    x = x[:, start:start+length]
    if x.shape[-1] != length: x = torch.nn.functional.pad(x, (0, length-x.shape[-1]))
    return x
