"""Read the portable MUSDB18-HQ manifest shipped with the course release."""

import json
import re
import wave
from pathlib import Path, PurePosixPath


def read_locked_manifest(path, payload_bits=16):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("A locked manifest must contain a non-empty list of samples")

    sample_ids = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each locked manifest entry must be an object")
        relative = row.get("source_path")
        parts = PurePosixPath(relative).parts if isinstance(relative, str) else ()
        if (len(parts) != 3 or parts[0] not in {"train", "test"} or parts[1] == ".."
                or parts[2] != "mixture.wav" or relative != "/".join(parts)
                or "\\" in relative):
            raise ValueError(f"Expected a dataset-relative MUSDB18-HQ mixture path, got {relative!r}")
        sample_id = row.get("sample_id")
        if sample_id != parts[1] or sample_id in sample_ids:
            raise ValueError(f"Invalid or repeated sample ID: {sample_id!r}")
        sample_ids.add(sample_id)
        expected_split = "dev" if parts[0] == "train" else "eval"
        if row.get("source_subset") != parts[0] or row.get("split") != expected_split:
            raise ValueError(f"Split does not match the source path for {sample_id}")
        source_hash = row.get("source_sha256")
        if not isinstance(source_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", source_hash):
            raise ValueError(f"Invalid source SHA-256 for {sample_id}")
        for field, minimum in (("start_frame", 0), ("source_sample_rate", 1), ("duration_seconds", 1)):
            value = row.get(field)
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid {field} for {sample_id}")
        bits = row.get("target_bits")
        if (not isinstance(bits, list) or len(bits) != payload_bits
                or any(type(bit) is not int or bit not in (0, 1) for bit in bits)):
            raise ValueError(f"Expected {payload_bits} binary target bits for {sample_id}")
    return rows


def verify_locked_audio(rows, duration_seconds, sha256_file):
    for row in rows:
        path = Path(row["source_path"])
        if sha256_file(path) != row["source_sha256"]:
            raise ValueError(f"Locked manifest SHA-256 mismatch: {path}")
        with wave.open(str(path), "rb") as audio:
            rate = audio.getframerate()
            if (rate != row["source_sample_rate"] or row["duration_seconds"] != duration_seconds
                    or row["start_frame"] + rate * duration_seconds > audio.getnframes()):
                raise ValueError(f"Locked clip window or sample rate is invalid: {path}")
    return {"status": "verified_locked_manifest", "checked_files": len(rows)}
