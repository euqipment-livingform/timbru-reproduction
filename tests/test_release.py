import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts import download_musdb_subset as downloader
from timbru.manifest import read_locked_manifest, verify_locked_audio


def locked_row(subset, name, audio):
    return {"sample_id": name, "source_subset": subset,
            "split": "dev" if subset == "train" else "eval",
            "source_path": f"{subset}/{name}/mixture.wav", "start_frame": 12,
            "source_sample_rate": 44100, "duration_seconds": 10,
            "target_bits": [0, 1] * 8, "source_sha256": hashlib.sha256(audio).hexdigest()}


class DownloadTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.manifest = self.root / "course manifest.json"
        self.archive = self.root / "local source.zip"
        self.output = self.root / "data folder"
        audio = (b"original audio", b"evaluation audio")
        self.rows = [locked_row("train", "A song's name", audio[0]), locked_row("test", "Another song", audio[1])]
        self.manifest.write_text(json.dumps(self.rows), encoding="utf-8")
        with zipfile.ZipFile(self.archive, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for row, content in zip(self.rows, audio):
                archive.writestr(row["source_path"], content)

    def download(self, *options):
        args = ["download_musdb_subset", "--manifest", str(self.manifest), "--output", str(self.output), *options]
        with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
            downloader.main()

    def test_local_zip_smoke_and_complete_download(self):
        archive = ("--archive", str(self.archive))
        self.download(*archive, "--phase", "smoke", "--plan-only")
        self.assertFalse(self.output.exists())
        self.download(*archive, "--phase", "smoke")
        self.assertTrue((self.output / self.rows[0]["source_path"]).exists())
        self.assertFalse((self.output / self.rows[1]["source_path"]).exists())
        self.download(*archive)
        metadata = json.loads((self.output / "subset_download.json").read_text())
        self.assertEqual([row["path"] for row in metadata["records"]], [row["source_path"] for row in self.rows])
        self.assertEqual([row["sha256"] for row in metadata["records"]], [row["source_sha256"] for row in self.rows])

    def test_remote_range_path_extracts_locked_member(self):
        content = self.archive.read_bytes()
        with patch.object(downloader, "ARCHIVE_SIZE", len(content)), \
             patch.object(downloader, "open_range", side_effect=lambda start, end: io.BytesIO(content[start:end + 1])):
            self.download("--phase", "eval")
        self.assertEqual((self.output / self.rows[1]["source_path"]).read_bytes(), b"evaluation audio")
        self.assertFalse((self.output / self.rows[0]["source_path"]).exists())

    def test_wrong_hash_does_not_publish_audio(self):
        self.rows[0]["source_sha256"] = "0" * 64
        self.manifest.write_text(json.dumps(self.rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.download("--archive", str(self.archive), "--phase", "smoke")
        self.assertFalse((self.output / self.rows[0]["source_path"]).exists())
        self.assertFalse(list(self.output.rglob("*.tmp")))

    def test_manifest_schema_rejects_damaged_inputs(self):
        row = self.rows[0]
        for bad in ([], [row, row], [dict(row, source_path="/train/a/mixture.wav")],
                    [dict(row, source_path="train/../mixture.wav")], [dict(row, start_frame=-1)],
                    [dict(row, source_sample_rate=0)], [dict(row, target_bits=[0])],
                    [dict(row, split="eval")], [{}]):
            with self.subTest(bad=bad):
                self.manifest.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_locked_manifest(self.manifest)
        self.manifest.write_text("[", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            read_locked_manifest(self.manifest)

    def test_window_verification_rejects_wrong_frame_or_hash(self):
        path = self.root / "sample.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((2, 2, 1000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x01\x00" * 2 * 2000)
        row = dict(self.rows[0], source_path=str(path), start_frame=1000, source_sample_rate=1000,
                   duration_seconds=1, source_sha256=downloader.sha256_file(path))
        self.assertEqual(verify_locked_audio([row], 1, downloader.sha256_file)["checked_files"], 1)
        with self.assertRaisesRegex(ValueError, "clip window"):
            verify_locked_audio([dict(row, start_frame=1001)], 1, downloader.sha256_file)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            verify_locked_audio([dict(row, source_sha256="0" * 64)], 1, downloader.sha256_file)
