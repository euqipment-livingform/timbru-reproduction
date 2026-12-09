"""Fetch selected MUSDB18-HQ mixtures from the official ZIP using HTTP ranges.

Uses only Python's standard library. Output keeps the train/test/song/mixture.wav
layout consumed by Timbru. Interrupted compressed downloads can be resumed.
"""

import argparse
import hashlib
import http.client
import json
import random
import shutil
import struct
import time
import urllib.error
import urllib.request
import wave
import zipfile
import zlib
from pathlib import Path, PurePosixPath


URL = "https://zenodo.org/api/records/3338373/files/musdb18hq.zip/content"
ARCHIVE_SIZE = 22656664047
ARCHIVE_MD5 = "12d4f2ecd55245a4688754dd76363103"
CHUNK_SIZE = 128 * 1024


def open_range(start, end):
    request = urllib.request.Request(
        URL,
        headers={
            "Range": f"bytes={start}-{end}",
            "Accept-Encoding": "identity",
            "User-Agent": "Timbru-course-subset/1.0",
        },
    )
    response = urllib.request.urlopen(request, timeout=90)
    expected = f"bytes {start}-{end}/{ARCHIVE_SIZE}"
    if response.status != 206 or response.headers.get("Content-Range") != expected:
        response.close()
        raise ValueError("Server did not return the requested byte range")
    return response


def retry_delay(error, attempt):
    if isinstance(error, urllib.error.HTTPError):
        retry_after = error.headers.get("Retry-After", "")
        if retry_after.isdigit():
            return max(15, int(retry_after))
    return min(60, 5 * (attempt + 1))


def read_range(start, length):
    for attempt in range(8):
        try:
            with open_range(start, start + length - 1) as response:
                data = response.read(length)
            if len(data) != length:
                raise OSError("Incomplete metadata range")
            return data
        except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
            if attempt == 7:
                raise
            time.sleep(retry_delay(error, attempt))


class RemoteZipDirectory:
    """Provide the seek/read operations zipfile needs to inspect its directory."""

    def __init__(self):
        self.position = 0

    def seek(self, offset, whence=0):
        bases = {0: 0, 1: self.position, 2: ARCHIVE_SIZE}
        self.position = bases[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, amount=-1):
        if amount < 0:
            amount = ARCHIVE_SIZE - self.position
        amount = min(amount, ARCHIVE_SIZE - self.position)
        if amount == 0:
            return b""
        if amount < 0 or amount > 1024 * 1024:
            raise ValueError("Unexpected ZIP directory read size")
        data = read_range(self.position, amount)
        self.position += len(data)
        return data


def select_mixtures(archive, seed, dev_songs, eval_songs):
    rng = random.Random(seed)
    mixtures = []
    for info in archive.infolist():
        parts = PurePosixPath(info.filename).parts
        if len(parts) == 3 and parts[0] in {"train", "test"} and parts[2] == "mixture.wav":
            mixtures.append(info)
    selected = []
    for subset, count in (("train", dev_songs), ("test", eval_songs)):
        candidates = sorted(
            (info for info in mixtures if info.filename.startswith(subset + "/")),
            key=lambda info: info.filename,
        )
        selected.extend(rng.sample(candidates, count))
    return selected


def file_crc(path):
    crc = 0
    with path.open("rb") as source:
        for block in iter(lambda: source.read(CHUNK_SIZE), b""):
            crc = zlib.crc32(block, crc)
    return crc & 0xFFFFFFFF


def download_compressed(info, path, start):
    for attempt in range(8):
        current = path.stat().st_size if path.exists() else 0
        if current > info.compress_size:
            raise ValueError(f"Oversized partial download: {path}")
        if current == info.compress_size:
            return
        try:
            with open_range(start + current, start + info.compress_size - 1) as response:
                with path.open("ab") as target:
                    last_report = time.monotonic()
                    while current < info.compress_size:
                        block = response.read(min(CHUNK_SIZE, info.compress_size - current))
                        if not block:
                            raise OSError("Connection closed before the selected file completed")
                        target.write(block)
                        current += len(block)
                        if time.monotonic() - last_report >= 20:
                            print(f"  {current / 1e6:.1f}/{info.compress_size / 1e6:.1f} MB", flush=True)
                            last_report = time.monotonic()
            return
        except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
            if attempt == 7:
                raise
            delay = retry_delay(error, attempt)
            print(f"  Transfer interrupted, retrying in {delay}s: {error}", flush=True)
            time.sleep(delay)


def extract_mixture(info, output, local_archive=None, expected_sha256=None):
    destination = output.joinpath(*PurePosixPath(info.filename).parts)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size == info.file_size and file_crc(destination) == info.CRC:
            verify_sha256(destination, expected_sha256, info.filename)
            print(f"  Already verified: {destination}", flush=True)
            return destination
        raise ValueError(f"Existing file differs from the official ZIP: {destination}")
    if info.flag_bits & 1 or info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
        raise ValueError("Unsupported ZIP member encoding")
    temporary = destination.with_suffix(".wav.tmp")
    if local_archive is not None:
        try:
            with local_archive.open(info) as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target, length=CHUNK_SIZE)
            verify_sha256(temporary, expected_sha256, info.filename)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination
    header = read_range(info.header_offset, 30)
    fields = struct.unpack("<4s5H3I2H", header)
    if fields[0] != b"PK\x03\x04":
        raise ValueError("Invalid ZIP local header")
    data_start = info.header_offset + 30 + fields[-2] + fields[-1]
    compressed = destination.with_suffix(".wav.compressed.part")
    download_compressed(info, compressed, data_start)
    decoder = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
    try:
        with compressed.open("rb") as source, temporary.open("wb") as target:
            for block in iter(lambda: source.read(CHUNK_SIZE), b""):
                target.write(decoder.decompress(block) if decoder is not None else block)
            if decoder is not None:
                target.write(decoder.flush())
                if not decoder.eof:
                    raise ValueError("Incomplete DEFLATE stream")
        if temporary.stat().st_size != info.file_size or file_crc(temporary) != info.CRC:
            raise ValueError(f"ZIP CRC/size verification failed: {info.filename}")
        verify_sha256(temporary, expected_sha256, info.filename)
        temporary.replace(destination)
    except (ValueError, zlib.error):
        compressed.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)
        raise
    compressed.unlink()
    return destination


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_sha256(path, expected, label):
    if expected is not None and sha256_file(path) != expected:
        raise ValueError(f"Locked manifest SHA-256 mismatch: {label}")


def wave_data_offset(prefix):
    if len(prefix) < 12:
        return None
    if prefix[:4] != b"RIFF" or prefix[8:12] != b"WAVE":
        raise ValueError("Expected a RIFF/WAVE source")
    position = 12
    while position + 8 <= len(prefix):
        name, size = struct.unpack_from("<4sI", prefix, position)
        if name == b"data":
            return position + 8, size
        position += 8 + size + size % 2
    return None


def extract_clip(info, output, seconds):
    """Stream a ZIP member only until its first PCM seconds have been decoded."""
    import io

    destination = output.joinpath(*PurePosixPath(info.filename).parts)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = destination.with_suffix(".clip.json")
    if destination.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata["source_zip_crc32"] != f"{info.CRC:08x}"
                or metadata["seconds"] != seconds
                or metadata["sha256"] != sha256_file(destination)):
            raise ValueError(f"Existing clip metadata differs: {destination}")
        print(f"  Already verified clip: {destination}", flush=True)
        return destination
    if info.compress_type != zipfile.ZIP_DEFLATED or info.flag_bits & 1:
        raise ValueError("Clip mode requires an unencrypted DEFLATE member")
    header = struct.unpack("<4s5H3I2H", read_range(info.header_offset, 30))
    if header[0] != b"PK\x03\x04":
        raise ValueError("Invalid ZIP local header")
    start = info.header_offset + 30 + header[-2] + header[-1]
    cached = destination.with_suffix(".wav.prefix.part")
    decoder = zlib.decompressobj(-15)
    prefix = bytearray()
    layout = None
    required_end = None
    parameters = None

    def consume(block):
        nonlocal layout, required_end, parameters
        prefix.extend(decoder.decompress(block))
        if layout is None:
            layout = wave_data_offset(prefix)
            if layout is not None:
                with wave.open(io.BytesIO(prefix), "rb") as source:
                    parameters = source.getparams()
                if parameters.nchannels != 2 or parameters.framerate != 44100 or parameters.sampwidth != 2:
                    raise ValueError("Clip mode expects MUSDB18-HQ stereo 44.1 kHz PCM16")
                wanted = int(seconds * parameters.framerate) * parameters.nchannels * parameters.sampwidth
                if wanted > layout[1]:
                    raise ValueError("Source is shorter than the requested clip")
                required_end = layout[0] + wanted
        return required_end is not None and len(prefix) >= required_end

    ready = False
    if cached.exists():
        with cached.open("rb") as source:
            for block in iter(lambda: source.read(CHUNK_SIZE), b""):
                ready = consume(block)
                if ready:
                    break
    for attempt in range(8):
        if ready:
            break
        current = cached.stat().st_size if cached.exists() else 0
        if current >= info.compress_size:
            raise ValueError("Cached member ended before enough PCM frames were decoded")
        try:
            with open_range(start + current, start + info.compress_size - 1) as response:
                with cached.open("ab") as target:
                    last_report = time.monotonic()
                    while not ready:
                        block = response.read(min(CHUNK_SIZE, info.compress_size - current))
                        if not block:
                            raise OSError("Connection closed during prefix transfer")
                        target.write(block)
                        current += len(block)
                        ready = consume(block)
                        if time.monotonic() - last_report >= 20:
                            print(f"  Prefix transfer {current / 1e6:.2f} MB", flush=True)
                            last_report = time.monotonic()
            print(f"  Prefix transfer {current / 1e6:.2f} MB", flush=True)
        except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
            if attempt == 7:
                raise
            time.sleep(retry_delay(error, attempt))
    temporary = destination.with_suffix(".wav.tmp")
    with wave.open(str(temporary), "wb") as target:
        target.setnchannels(parameters.nchannels)
        target.setsampwidth(parameters.sampwidth)
        target.setframerate(parameters.framerate)
        target.writeframes(bytes(prefix[layout[0]:required_end]))
    metadata = {"source_member": info.filename, "source_zip_crc32": f"{info.CRC:08x}",
                "source_zip_crc_verified": False, "source_start_seconds": 0,
                "seconds": seconds, "sha256": sha256_file(temporary)}
    metadata_temporary = metadata_path.with_suffix(".json.tmp")
    metadata_temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metadata_temporary.replace(metadata_path)
    temporary.replace(destination)
    cached.unlink()
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data/MUSDB18-HQ")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-songs", type=int, default=5)
    parser.add_argument("--eval-songs", type=int, default=10)
    parser.add_argument("--manifest", type=Path, help="Download the exact files named in the locked course manifest")
    parser.add_argument("--phase", choices=("smoke", "dev", "eval"), help="Take only this phase from --manifest; default is all samples")
    parser.add_argument("--archive", type=Path, help="Extract from a local official musdb18hq.zip instead of HTTP ranges")
    parser.add_argument("--clip-seconds", type=int, help="Fetch only the first N seconds per song, recording the crop policy")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.dev_songs < 0 or args.eval_songs < 0:
        parser.error("Song counts must be non-negative")
    if args.clip_seconds is not None and args.clip_seconds < 1:
        parser.error("clip-seconds must be positive")
    records = []
    if args.phase and args.manifest is None:
        parser.error("--phase requires --manifest")
    if args.clip_seconds is not None and (args.manifest or args.archive):
        parser.error("--clip-seconds is only available for the legacy remote selection")
    locked = {}
    if args.manifest is not None:
        from timbru.manifest import read_locked_manifest

        rows = read_locked_manifest(args.manifest)
        if args.phase:
            split = "dev" if args.phase == "smoke" else args.phase
            rows = [row for row in rows if row["split"] == split]
        if args.phase == "smoke":
            rows = rows[:1]
        if not rows:
            raise ValueError(f"The locked manifest has no samples for {args.phase}")
        locked = {row["source_path"]: row["source_sha256"] for row in rows}
    with zipfile.ZipFile(args.archive if args.archive is not None else RemoteZipDirectory()) as archive:
        selected = ([archive.getinfo(name) for name in locked] if locked else
                    select_mixtures(archive, args.seed, args.dev_songs, args.eval_songs))
        total = sum(info.compress_size for info in selected)
        print(f"Selected {len(selected)} mixtures, compressed ZIP members {total / 1e6:.1f} MB", flush=True)
        for info in selected:
            print(f"  {info.filename}", flush=True)
        if args.plan_only:
            return
        args.output.mkdir(parents=True, exist_ok=True)
        for index, info in enumerate(selected, 1):
            print(f"[{index}/{len(selected)}] {info.filename}", flush=True)
            expected = locked.get(info.filename)
            path = (extract_clip(info, args.output, args.clip_seconds) if args.clip_seconds is not None else
                    extract_mixture(info, args.output, archive if args.archive is not None else None, expected))
            records.append({"path": info.filename, "source_bytes": info.file_size,
                            "output_bytes": path.stat().st_size,
                            "source_zip_crc32": f"{info.CRC:08x}",
                            "source_zip_crc_verified": args.clip_seconds is None,
                            "sha256": expected if expected is not None else sha256_file(path)})
            metadata = {"source": URL, "archive_md5": ARCHIVE_MD5,
                        "selection": "locked_manifest" if locked else "seeded",
                        "seed": None if locked else args.seed, "clip_seconds": args.clip_seconds,
                        "records": records}
            manifest = args.output / "subset_download.json"
            temporary = manifest.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(manifest)
    print(f"SUBSET_OK: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
