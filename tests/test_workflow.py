"""Standard-library tests. ML dependencies and model execution are replaced explicitly."""

import argparse
import ast
import csv
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]


def functions(path, names, **bindings):
    """Execute actual function bodies without importing their optional ML modules."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    namespace = {"Path": Path, "json": json, "math": math, **bindings}
    exec(compile(module, str(ROOT / path), "exec"), namespace)
    return namespace


def summary_function():
    return functions("timbru/metrics.py", {"summarize_jsonl"})["summarize_jsonl"]


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    temporary.replace(path)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration(root):
    return {"project_root": str(root), "seed": 42, "payload_bits": 16, "device": "cuda:0",
            "clap": {"feature_mode": "normalized"}, "loss": {"adversarial_enabled": False, "perceptual_weight": 4},
            "models": {"clap_checkpoint": "models/clap.pt", "wavmark_checkpoint": "models/wavmark.pkl",
                       "dac_checkpoint": "models/dac.pth"},
            "optimization": {"residual_init": "zeros", "max_steps": 3000, "monitor_every": 100,
                             "checkpoint_every": 500, "patience_steps": 1000,
                             "attack_probabilities": [0.25] * 4, "monitor_attacks": [{"name": "none"}]},
            "data": {"dev_songs": 2, "eval_songs": 2, "musdb_root": "data/MUSDB18-HQ"}}


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "rows.jsonl"
        self.summarize = summary_function()

    def write(self, rows):
        self.path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    @staticmethod
    def row(method="Timbru", attack="none", sample="song", **changes):
        return {"run_id": "run", "sample_id": sample, "method": method, "attack": attack,
                "decode_ok": True, "exact_match": False, "ber": 0.25, **changes}

    def test_empty_and_all_execution_errors(self):
        self.write([])
        self.assertEqual(self.summarize(self.path)["status"], "no_valid_results")
        self.write([self.row(ber=None, execution_error="codec missing", decode_ok=False)])
        result = self.summarize(self.path)
        self.assertEqual(result["status"], "no_valid_results")
        stats = result["by_method_attack"]["Timbru"]["none"]
        self.assertIsNone(stats["mean_ber"])
        self.assertEqual(stats["execution_error_count"], 1)

    def test_paired_samples_and_reversed_order(self):
        attacks = ("none", "noise", "crop", "resample", "mp3", "aac", "dac")
        rows = [self.row(method, attack, sample) for method in ("Timbru", "WavMark")
                for sample in ("a", "b") for attack in attacks]
        rows.append(self.row(sample="unpaired"))
        self.write(rows)
        result = self.summarize(self.path)
        for stats in result["by_method"].values():
            self.assertEqual(stats["paired_sample_count"], 2)
            self.assertEqual(stats["selected_attacks_mean_ber"], 0.25)
        self.write(list(reversed(rows)))
        self.assertEqual(self.summarize(self.path), result)

    def test_normal_decode_failure_is_scored(self):
        self.write([self.row(ber=0.5, decode_ok=False)])
        stats = self.summarize(self.path)["by_method_attack"]["Timbru"]["none"]
        self.assertEqual(stats["mean_ber"], 0.5)
        self.assertEqual(stats["decode_failure_rate"], 1)
        self.assertEqual(stats["execution_error_count"], 0)

    def test_invalid_missing_truncated_and_duplicate_rows(self):
        invalid = [{}, None, [], self.row(ber=True), self.row(ber=float("nan")),
                   self.row(ber=float("inf")), self.row(ber=-0.1), self.row(ber=1.1),
                   self.row(decode_ok="true"), self.row(ber=None), self.row(exact_match=True),
                   self.row(execution_error="failed"), self.row(run_id="")]
        for row in invalid:
            with self.subTest(row=row):
                self.write([row])
                with self.assertRaises(ValueError):
                    self.summarize(self.path)
        self.write([self.row(), self.row()])
        with self.assertRaises(ValueError):
            self.summarize(self.path)
        self.path.write_text('{"ber":', encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            self.summarize(self.path)


class ConfigurationTests(unittest.TestCase):
    def test_default_config_uses_the_four_condition_protocol(self):
        config_text = (ROOT / "configs/default.yaml").read_text(encoding="utf-8")
        self.assertIn("attack_probabilities: [0.25, 0.25, 0.25, 0.25]", config_text)
        self.assertNotIn("mp3_bitrate:", config_text.split("optimization:", 1)[1].split("evaluation:", 1)[0])
        self.assertNotIn("{name: mp3,", config_text)

    def test_relocated_configuration_keeps_explicit_project_root(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "outputs/run/config.yaml"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(configuration(root)), encoding="utf-8")
            namespace = functions("timbru/config.py", {"load_config", "project_path"},
                                  yaml=types.SimpleNamespace(safe_load=json.load))
            cfg = namespace["load_config"](path)
            self.assertEqual(namespace["project_path"](cfg, "models/clap.pt"), root.resolve() / "models/clap.pt")

    def test_four_and_five_attack_protocols_and_invalid_probabilities(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            namespace = functions("timbru/config.py", {"load_config"},
                                  yaml=types.SimpleNamespace(safe_load=json.load))
            cfg = configuration(Path(folder))
            path.write_text(json.dumps(cfg))
            self.assertEqual(len(namespace["load_config"](path)["optimization"]["attack_probabilities"]), 4)
            cfg["optimization"]["attack_probabilities"] = [0.2] * 5
            cfg["optimization"]["mp3_bitrate"] = 32000
            cfg["optimization"]["monitor_attacks"] = [{"name": "none", "seed": 100},
                {"name": "noise", "seed": 101, "std": 0.01}, {"name": "crop", "seed": 102, "keep": 0.9},
                {"name": "resample", "seed": 103, "rate": 36000}, {"name": "mp3", "seed": 104, "bitrate": 32000}]
            path.write_text(json.dumps(cfg))
            self.assertEqual(len(namespace["load_config"](path)["optimization"]["attack_probabilities"]), 5)
            invalid = ([0.25] * 3, [0.2] * 5, [float("nan")] + [0.25] * 3,
                       [-0.1, 0.4, 0.3, 0.4], [0.2] * 4)
            for probabilities in invalid:
                with self.subTest(probabilities=probabilities):
                    broken = json.loads(json.dumps(cfg, allow_nan=True))
                    broken["optimization"]["attack_probabilities"] = probabilities
                    if len(probabilities) == 5:
                        broken["optimization"]["mp3_bitrate"] = 0
                    path.write_text(json.dumps(broken, allow_nan=True))
                    with self.assertRaises(ValueError):
                        namespace["load_config"](path)

    def test_training_sampler_supports_each_branch_and_mp3_parameters(self):
        class Scalar:
            def __init__(self, value): self.value = value
            def item(self): return self.value
        class TorchStub:
            float32 = "float32"
            def __init__(self): self.selected = 0
            def tensor(self, values, **kwargs): return values
            def multinomial(self, values, count, generator): return Scalar(self.selected)
            def rand(self, *args, **kwargs): return Scalar(0.5)
            def randint(self, high, shape, generator): return Scalar(1)
        torch = TorchStub()
        calls = []
        def apply(audio, name, params, generator, source_rate):
            calls.append((name, params, source_rate))
            return (name, params)
        def mp3(audio, bitrate, rate):
            calls.append(("mp3", bitrate, rate))
            return ("mp3_audio", {"bitrate": bitrate})
        namespace = functions("timbru/attacks.py", {"sample_training_attack"}, torch=torch,
                              apply_attack=apply, mp3_ste=mp3)
        cfg = {"audio": {"sample_rate": 44100}, "optimization": {
            "attack_probabilities": [0.2] * 5, "noise_std_range": [0.0, 0.02],
            "crop_keep_range": [0.7, 1.0], "resample_rates": [36000, 40000], "mp3_bitrate": 32000}}
        outputs = []
        for selected in range(5):
            torch.selected = selected
            outputs.append(namespace["sample_training_attack"]("wave", cfg, "rng"))
        self.assertEqual([item[1] for item in outputs], ["none", "noise", "crop", "resample", "mp3"])
        self.assertEqual(outputs[-1][2]["bitrate"], 32000)
        self.assertEqual(calls[-1], ("mp3", 32000, 44100))

    def test_evaluation_mp3_and_aac_use_shared_codec_roundtrip(self):
        class GeneratorStub:
            def manual_seed(self, seed): return self
        torch = types.SimpleNamespace(Generator=lambda **kwargs: GeneratorStub())
        calls = []
        def codec(audio, codec, bitrate, source_rate):
            calls.append((codec, bitrate, source_rate))
            return audio, {"codec": codec, "bitrate": bitrate}
        audio = object()
        cfg = {"evaluation": {"mp3_bitrate": 32000, "aac_bitrate": 64000}, "models": {}}
        namespace = functions("timbru/attacks.py", {"apply_file_attack"}, torch=torch,
                              codec_roundtrip=codec, project_path=lambda cfg, value: value)
        namespace["apply_file_attack"](audio, "mp3", cfg, source_rate=44100)
        namespace["apply_file_attack"](audio, "aac", cfg, source_rate=44100)
        self.assertEqual(calls, [("mp3", 32000, 44100), ("aac", 64000, 44100)])

    def test_mp3_ste_uses_codec_values_and_identity_surrogate(self):
        class Scalar:
            def __init__(self, value, gradient=0.0):
                self.value = value
                self.gradient = gradient

            def __add__(self, other):
                return Scalar(self.value + other.value, self.gradient + other.gradient)

            def __sub__(self, other):
                return Scalar(self.value - other.value, self.gradient - other.gradient)

            def detach(self):
                return Scalar(self.value)

        source = Scalar(0.75, gradient=1.0)
        metadata = {"bitrate": 32000}
        codec = Mock(return_value=(Scalar(0.25), metadata))
        ste = functions("timbru/attacks.py", {"mp3_ste"}, codec_roundtrip=codec)["mp3_ste"]
        result, actual_metadata = ste(source, 32000, 44100)
        codec.assert_called_once_with(source, "mp3", 32000, 44100)
        self.assertEqual(result.value, 0.25)
        self.assertEqual(result.gradient, 1.0)
        self.assertIs(actual_metadata, metadata)

    def test_codec_roundtrip_command_order_alignment_cleanup_and_errors(self):
        class FakeMatrix:
            def __init__(self, shape): self.shape = shape
            @property
            def ndim(self): return len(self.shape)
            def numpy(self): return self
            @property
            def T(self): return FakeMatrix(tuple(reversed(self.shape)))
            def copy(self): return self

        class FakeTensor:
            def __init__(self, shape): self.shape = shape; self.device = "cpu"; self.dtype = "float32"
            @property
            def ndim(self): return len(self.shape)
            def detach(self): return self
            def float(self): return self
            def cpu(self): return self
            @property
            def T(self): return FakeMatrix(tuple(reversed(self.shape)))
            def unsqueeze(self, dim): return FakeTensor((1, *self.shape))
            def to(self, device=None, dtype=None): return self
            def __getitem__(self, key):
                if isinstance(key, int):
                    return FakeTensor(self.shape[1:])
                selection = key[-1]
                length = len(range(*selection.indices(self.shape[-1])))
                return FakeTensor((*self.shape[:-1], length))

        class TensorFactory:
            def from_numpy(self, array): return FakeTensor(array.shape)
            def isfinite(self, tensor): return types.SimpleNamespace(all=lambda: True)
            nn = types.SimpleNamespace(functional=types.SimpleNamespace(
                pad=lambda tensor, padding: FakeTensor((*tensor.shape[:-1], tensor.shape[-1] + sum(padding)))))

        class SoundFileStub:
            channels = 2
            def write(self, path, data, rate, subtype):
                self.channels = data.shape[1]
                Path(path).write_bytes(b"pcm")
            def read(self, path, dtype, always_2d):
                channels = 1 if mode["bad_shape"] and self.channels == 2 else self.channels
                return FakeMatrix((mode["decoded_length"], channels)), 44100

        calls = []
        mode = {"fail": None, "empty": None, "bad_shape": False, "decoded_length": 5}
        def run(command, capture_output, text):
            calls.append(command)
            if "-version" in command:
                return types.SimpleNamespace(returncode=0, stdout="ffmpeg version fixture\n", stderr="")
            if mode["fail"] == ("encode" if len(calls) == 1 else "decode"):
                return types.SimpleNamespace(returncode=1, stdout="", stderr="fixture failure")
            if not (mode["empty"] == ("encode" if len(calls) == 1 else "decode")):
                Path(command[-1]).write_bytes(b"encoded")
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        class SubprocessStub:
            PIPE = -1
            def run(self, *args, **kwargs): return run(*args, **kwargs)

        sf = SoundFileStub()
        namespace = functions("timbru/attacks.py", {"codec_roundtrip"}, Path=Path, tempfile=tempfile,
            sf=sf, torch=TensorFactory(), torchaudio=types.SimpleNamespace(functional=types.SimpleNamespace()),
            subprocess=SubprocessStub(), ffmpeg_version=lambda: "ffmpeg version fixture")
        # The decoder output is opened by the stub reader; both codec commands must use the same temp folder.
        tensor = FakeTensor((1, 2, 5))
        output, metadata = namespace["codec_roundtrip"](tensor, "mp3", 32000, 44100)
        self.assertEqual(output.shape, tensor.shape)
        self.assertEqual(metadata["ffmpeg_version"], "ffmpeg version fixture")
        self.assertEqual(metadata["ffmpeg_encode_args"], ["-b:a", "32000"])
        self.assertEqual(calls[0][0], "ffmpeg")
        self.assertEqual(calls[1][0], "ffmpeg")
        self.assertEqual(calls[0][-1].rsplit("/", 1)[0], calls[1][6].rsplit("/", 1)[0])
        self.assertFalse(Path(calls[0][-1]).parent.exists(), "temporary codec directory should be removed")
        mono = FakeTensor((1, 1, 5))
        mono_output, _ = namespace["codec_roundtrip"](mono, "mp3", 32000, 44100)
        self.assertEqual(mono_output.shape, mono.shape)
        for shape in ((1, 5), (2, 5), (1, 1, 5), (1, 2, 5)):
            for decoded_length in (3, 7):
                mode["decoded_length"] = decoded_length
                with self.subTest(shape=shape, decoded_length=decoded_length):
                    aligned, _ = namespace["codec_roundtrip"](FakeTensor(shape), "mp3", 32000, 44100)
                    self.assertEqual(aligned.shape, shape)
        mode["decoded_length"] = 5
        with self.assertRaises(ValueError):
            namespace["codec_roundtrip"](FakeTensor((2, 2, 5)), "mp3", 32000, 44100)
        mode.update(fail=None, empty=None, bad_shape=True)
        with self.assertRaises(RuntimeError):
            namespace["codec_roundtrip"](tensor, "mp3", 32000, 44100)
        mode["bad_shape"] = False
        for fail, empty in (("encode", None), ("decode", None), (None, "encode"), (None, "decode")):
            calls.clear(); mode.update(fail=fail, empty=empty)
            with self.subTest(fail=fail, empty=empty), self.assertRaises(RuntimeError):
                namespace["codec_roundtrip"](tensor, "mp3", 32000, 44100)

    def test_fixed_monitor_calls_real_mp3_at_its_configured_bitrate(self):
        class GeneratorStub:
            def __init__(self, device): self.device = device
            def manual_seed(self, seed): self.seed = seed; return self
        class Projection:
            def min(self): return types.SimpleNamespace(item=lambda: -0.2)
            def max(self): return types.SimpleNamespace(item=lambda: 0.3)
        class Bits:
            def long(self): return self
        class Audio:
            def squeeze(self, dim): return self
        class TorchStub:
            Generator = GeneratorStub
        calls = []
        def codec(audio, name, bitrate, sample_rate):
            calls.append((name, bitrate, sample_rate))
            return audio, {"codec": name, "bitrate": bitrate}
        attacks = [{"name": "none"}, {"name": "noise", "seed": 101, "std": 0.01},
                   {"name": "crop", "seed": 102, "keep": 0.9}, {"name": "resample", "seed": 103, "rate": 36000},
                   {"name": "mp3", "seed": 104, "bitrate": 32000}]
        cfg = {"audio": {"sample_rate": 44100, "clap_sample_rate": 48000, "clap_max_seconds": 10},
               "optimization": {"monitor_attacks": attacks}, "clap": {"feature_scale": 1.0}}
        namespace = functions("timbru/optimizer.py", {"_monitor"}, torch=TorchStub,
            apply_attack=lambda audio, name, params, rng, rate: audio,
            codec_roundtrip=codec, clap_input=lambda audio, *args: audio,
            project=lambda feature, key, scale: Projection(), decode_bits=lambda projection: "decoded",
            bit_metrics=lambda prediction, bits: {"ber": 0.125, "exact_match": False})
        results = namespace["_monitor"](Audio(), "key", lambda audio, normalize: "features", Bits(), cfg)
        self.assertEqual(set(results), {"none", "noise", "crop", "resample", "mp3"})
        self.assertEqual(calls, [("mp3", 32000, 44100)])
        self.assertEqual(results["mp3"]["params"]["codec_metadata"]["bitrate"], 32000)

    def test_monitor_selection_patience_and_resume_attack_counts(self):
        names = {"restore_training_attack_counts", "validate_resume_protocol", "monitor_decision", "patience_expired"}
        helpers = functions("timbru/optimizer.py", names)
        restore = helpers["restore_training_attack_counts"]
        counts, known = restore({"none": 4, "noise": 2}, ["none", "noise"])
        self.assertEqual(counts, {"none": 4, "noise": 2})
        self.assertTrue(known)
        self.assertEqual(restore(None, ["none", "noise"]), (None, False))
        current = {"attack_names": ["none", "noise", "crop", "resample", "mp3"], "mp3_bitrate": 32000}
        helpers["validate_resume_protocol"](None, current)  # legacy checkpoints lack protocol metadata
        with self.assertRaises(ValueError):
            helpers["validate_resume_protocol"]({"attack_names": ["none"], "mp3_bitrate": None}, current)
        mean, recovery, checkpoint = helpers["monitor_decision"](
            {"none": {"ber": 0.0}, "mp3": {"ber": 0.2}}, 0.2, 0.5, 0.4)
        self.assertEqual(mean, 0.1)
        self.assertTrue(recovery)
        self.assertTrue(checkpoint)
        mean, recovery, checkpoint = helpers["monitor_decision"](
            {"none": {"ber": 0.1}, "mp3": {"ber": 0.1}}, 0.1, 0.5, 0.4)
        self.assertFalse(recovery)
        self.assertTrue(checkpoint)  # equal BER selects lower Mel loss
        self.assertFalse(helpers["patience_expired"](1099, 100, 1000))
        self.assertTrue(helpers["patience_expired"](1100, 100, 1000))

    def test_vae_loader_is_local_and_freezes_parameters(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Mock()
            model.to.return_value = model
            model.eval.return_value = model
            model.config = types.SimpleNamespace(downsampling_ratios=[2, 4, 4, 8, 8])
            parameter = Mock()
            model.parameters.return_value = [parameter]
            autoencoder = types.SimpleNamespace(from_pretrained=Mock(return_value=model))
            diffusers = types.ModuleType("diffusers")
            diffusers.AutoencoderOobleck = autoencoder
            torch = types.SimpleNamespace(tensor=lambda values: types.SimpleNamespace(
                prod=lambda: types.SimpleNamespace(item=lambda: math.prod(values))))
            namespace = functions("timbru/models.py", {"OobleckVAE"}, torch=torch,
                                  module_state_sha256=lambda value: "fixture_hash")
            with patch.dict(sys.modules, {"diffusers": diffusers}):
                namespace["OobleckVAE"]("repo", "vae", Path(folder), "cpu")
            autoencoder.from_pretrained.assert_called_once_with(folder, local_files_only=True, subfolder="vae")
            parameter.requires_grad_.assert_called_once_with(False)

    def test_wavmark_local_checkpoint_argument(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "local.pkl"
            path.write_bytes(b"fixture")
            model = Mock()
            model.to.return_value = model
            model.eval.return_value = model
            wavmark = types.SimpleNamespace(load_model=Mock(return_value=model))
            namespace = functions("timbru/baseline.py", {"load_wavmark_model"}, wavmark=wavmark,
                                  model_sha256=lambda value: "fixture_hash")
            loaded = namespace["load_wavmark_model"]("cpu", path)
            self.assertIs(loaded, model)
            wavmark.load_model.assert_called_once_with(path=str(path))
            with self.assertRaises(FileNotFoundError):
                namespace["load_wavmark_model"]("cpu", path.with_name("missing.pkl"))

    def test_dac_receives_local_path(self):
        fake_audio = Mock(device="cpu")
        cfg = {"evaluation": {}, "models": {"dac_checkpoint": "weights/dac.pth"}}
        decoder = Mock(return_value=("audio", "weights/dac.pth", 44100, "hash"))
        torch = types.SimpleNamespace(Generator=lambda **kwargs: types.SimpleNamespace(manual_seed=lambda seed: None))
        namespace = functions("timbru/attacks.py", {"apply_file_attack"}, torch=torch,
                              project_path=lambda config, path: Path(path), dac_reencode=decoder)
        audio, metadata = namespace["apply_file_attack"](fake_audio, "dac", cfg, source_rate=16000)
        decoder.assert_called_once_with(fake_audio, 16000, Path("weights/dac.pth"))
        self.assertEqual(audio, "audio")
        self.assertTrue(metadata["resampled_to_dac_rate"])


def load_runner():
    path = ROOT / "scripts/run_experiment.py"
    spec = importlib.util.spec_from_file_location("timbru_test_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.run_dir = self.root / "outputs/current"
        self.run_dir.mkdir(parents=True)
        (self.root / "timbru").mkdir()
        (self.root / "timbru/__init__.py").write_text("")
        (self.root / "scripts").mkdir()
        (self.root / "scripts/check_gradient.py").write_text("# fixture")
        (self.root / "models").mkdir()
        for name in ("clap.pt", "wavmark.pkl", "dac.pth"):
            (self.root / "models" / name).write_bytes(b"fixture")
        self.config = self.root / "source.yaml"
        self.config.write_text(json.dumps(configuration(self.root)))
        self.runner = load_runner()
        self.runner.ROOT = self.root
        config_namespace = functions("timbru/config.py", {"load_config", "project_path"},
                                     yaml=types.SimpleNamespace(safe_load=json.load))
        self.config_module = types.ModuleType("timbru.config")
        self.config_module.load_config = config_namespace["load_config"]
        self.config_module.project_path = config_namespace["project_path"]
        self.config_module.sha256_file = sha256_file
        self.yaml_module = types.ModuleType("yaml")
        self.yaml_module.safe_dump = lambda value, **kwargs: json.dumps(value)
        cli_tree = ast.parse((ROOT / "timbru/cli.py").read_text())
        handlers = {node.name: (lambda args: None) for node in cli_tree.body
                    if isinstance(node, ast.FunctionDef) and node.name.startswith("cmd_")}
        self.parser = functions("timbru/cli.py", {"build_parser"}, argparse=argparse, **handlers)["build_parser"]()
        self.commands = []
        self.rows = [{"sample_id": f"{split} Song {i}'s name", "split": split,
                      "source_path": str(self.root / f"{split}-{i}.wav"),
                      "start_frame": 44100, "source_sample_rate": 44100, "target_bits": [0, 1] * 8}
                     for split in ("dev", "eval") for i in range(2)]

    def four_monitor_configuration(self):
        cfg = configuration(self.root)
        cfg["optimization"]["monitor_attacks"] = [
            {"name": "none", "seed": 100}, {"name": "noise", "seed": 101, "std": 0.01},
            {"name": "crop", "seed": 102, "keep": 0.9}, {"name": "resample", "seed": 103, "rate": 36000}]
        return cfg

    def fake_command(self, arguments, run_dir, status):
        self.commands.append(list(map(str, arguments)))
        if arguments[:2] == ["-m", "pip"]:
            return
        if arguments[0] == "scripts/check_gradient.py":
            self.assertIn("--start-seconds", arguments)
            return
        args = self.parser.parse_args(list(map(str, arguments[2:])))
        if args.command == "check-env":
            atomic_json(args.output, {"test_double": True})
        elif args.command == "make-manifest":
            atomic_json(args.output, self.rows)
        elif args.command == "generate-key":
            key_path = Path(args.output)
            key_path.parent.mkdir(parents=True, exist_ok=True)
            key_path.write_bytes(b"mock key")
            atomic_json(key_path.with_suffix(key_path.suffix + ".json"), {"seed": args.seed if args.seed is not None else 42})
        elif args.command == "embed":
            rows = json.loads(Path(args.manifest).read_text())
            config = json.loads(Path(args.config).read_text())
            output = Path(args.output_dir)
            output.mkdir(parents=True)
            for row in rows:
                for suffix in ("timbru.wav", "reference.wav", "vae_reconstruction.wav"):
                    (output / f"{row['sample_id']}.{suffix}").write_bytes(b"test-double audio")
                monitor = {name: {"ber": 0.25, "exact_match": False} for name in ("none", "noise", "crop", "resample")}
                result = {"run_id": args.run_id, "sample_metadata": row, "target_bits": row["target_bits"],
                    "audio_path": str(output / f"{row['sample_id']}.timbru.wav"),
                    "reference_path": str(output / f"{row['sample_id']}.reference.wav"),
                    "steps": config["optimization"]["max_steps"], "optimization_seconds": 5.0,
                    "best_monitor_mean_ber": 0.25, "best_step": config["optimization"]["max_steps"],
                    "best_monitor_attack_metrics": monitor, "watermarked_si_snr_db": 2.0}
                atomic_json(output / f"{row['sample_id']}.result.json", result)
                log_rows = []
                for step in (1, config["optimization"]["max_steps"]):
                    log_rows.append({"run_id": args.run_id, "sample_id": row["sample_id"], "step": step,
                        "optimization_elapsed_seconds": step * 0.01, "total_loss": 1.0,
                        "message_loss": 0.5, "perceptual_loss": 0.125,
                        "monitor_perceptual_loss": 0.125, "monitor_mean_ber": 0.25,
                        "monitor_attack_metrics": monitor, "optimization_attack": "none"})
                (output / f"{row['sample_id']}.jsonl").write_text(
                    "".join(json.dumps(entry) + "\n" for entry in log_rows), encoding="utf-8")
        elif args.command == "baseline":
            output = Path(args.output_dir)
            output.mkdir()
            for row in json.loads(Path(args.manifest).read_text()):
                for suffix in ("wavmark.wav", "wavmark.reference.wav"):
                    (output / f"{row['sample_id']}.{suffix}").write_bytes(b"test-double audio")
                atomic_json(output / f"{row['sample_id']}.wavmark.json", {"test_double": True})
        elif args.command == "decode":
            self.assertFalse(hasattr(args, "bits"))
            atomic_json(args.output, {"bits": [[0, 1] * 8], "test_double": True})
        elif args.command == "evaluate":
            selected = json.loads((Path(args.config).parent / "manifest.selected.json").read_text())
            expected = next(row["target_bits"] for row in selected if row["sample_id"] == args.sample_id)
            self.assertEqual(args.bits, expected)
            self.assertIn(args.sample_id, args.audio)
            if args.method == "WavMark":
                self.assertTrue(args.reference.endswith(".wavmark.reference.wav"))
            output = Path(args.output)
            output.parent.mkdir(exist_ok=True)
            rows = [SummaryTests.row(args.method, attack, args.sample_id) for attack in
                    ("none", "noise", "crop", "resample", "mp3", "aac", "dac")]
            output.write_text("".join(json.dumps(row) + "\n" for row in rows))
        elif args.command == "summarize":
            summary = summary_function()(args.input)
            output = Path(args.output_dir)
            output.mkdir(parents=True, exist_ok=True)
            atomic_json(output / "summary.json", summary)

    def test_all_three_phase_routes_and_products(self):
        for phase, count in (("smoke", 1), ("dev", 2), ("eval", 2)):
            with self.subTest(phase=phase):
                self.commands.clear()
                run_dir = self.root / "outputs" / phase
                run_dir.mkdir()
                args = argparse.Namespace(phase=phase, run_dir=run_dir, config=self.config, perceptual_weight=16)
                status = {}
                with patch.dict(sys.modules, {"yaml": self.yaml_module, "timbru.config": self.config_module}), \
                     patch.object(self.runner, "run_command", side_effect=self.fake_command), contextlib.redirect_stdout(io.StringIO()):
                    self.runner.run_pipeline(args, status)
                selected = json.loads((run_dir / "manifest.selected.json").read_text())
                self.assertEqual(len(selected), count)
                expected_split = "eval" if phase == "eval" else "dev"
                self.assertTrue(all(row["split"] == expected_split for row in selected))
                cfg = json.loads((run_dir / "config.yaml").read_text())
                self.assertEqual(cfg["loss"]["perceptual_weight"], 16)
                self.assertEqual(cfg["optimization"]["max_steps"], 50 if phase == "smoke" else 3000)
                self.assertTrue((run_dir / "timing.json").is_file())
                summary = json.loads((run_dir / "summary/summary.json").read_text())
                self.assertEqual(summary["by_method"]["Timbru"]["paired_sample_count"], count)
                self.assertEqual(len(list((run_dir / "wavmark").glob("*.wavmark.json"))), count)
                self.assertEqual((run_dir / "independent_decode.json").exists(), phase == "smoke")
                self.assertEqual(self.commands[-1][2], "summarize")
                self.assertEqual(sum(command[0] == "scripts/check_gradient.py" for command in self.commands), phase == "smoke")

    def test_locked_manifest_routes_smoke_eval_and_probe_in_new_checkout(self):
        cfg = self.four_monitor_configuration()
        cfg["audio"] = {"duration_seconds": 1}
        self.config.write_text(json.dumps(cfg))
        data_root = self.root / cfg["data"]["musdb_root"]
        locked_rows = []
        for row in self.rows:
            subset = "train" if row["split"] == "dev" else "test"
            relative = Path(subset) / row["sample_id"] / "mixture.wav"
            audio = data_root / relative
            audio.parent.mkdir(parents=True)
            with wave.open(str(audio), "wb") as wav:
                wav.setparams((2, 2, 1000, 0, "NONE", "not compressed"))
                wav.writeframes(b"\x01\x00" * 2 * 2000)
            locked_rows.append(dict(row, source_path=relative.as_posix(), source_subset=subset,
                                    start_frame=123, source_sample_rate=1000, duration_seconds=1,
                                    source_sha256=sha256_file(audio)))
        manifest = self.root / "published course.json"
        atomic_json(manifest, locked_rows)
        for phase, indices, probe in (("smoke", [0], False), ("eval", [2, 3], False), ("dev", [2], True)):
            with self.subTest(phase=phase):
                self.commands.clear()
                run_dir = self.root / f"outputs/fixed-{phase}"
                run_dir.mkdir()
                args = argparse.Namespace(phase=phase, run_dir=run_dir, config=self.config, manifest=manifest,
                                          perceptual_weight=None)
                if probe:
                    args.sample_id = locked_rows[2]["sample_id"]
                    args.key_seeds = [47, 48]
                    args.target_id = "1010001110110001"
                with patch.dict(sys.modules, {"yaml": self.yaml_module, "timbru.config": self.config_module}), \
                     patch.object(self.runner, "run_command", side_effect=self.fake_command), contextlib.redirect_stdout(io.StringIO()):
                    self.runner.run_pipeline(args, {})
                selected = json.loads((run_dir / "manifest.selected.json").read_text())
                self.assertEqual([row["source_path"] for row in selected],
                                 [str((data_root / locked_rows[i]["source_path"]).resolve()) for i in indices])
                self.assertEqual([row["start_frame"] for row in selected], [123] * len(indices))
                self.assertFalse(any("make-manifest" in command for command in self.commands))
                self.assertEqual(json.loads((run_dir / "data_check.json").read_text())["checked_files"], len(indices))
                if probe:
                    self.assertEqual(selected[0]["target_bits"], list(map(int, args.target_id)))
                    self.assertTrue((run_dir / "comparison.csv").is_file())
                else:
                    self.assertTrue((run_dir / "summary" / "summary.json").is_file())

    def test_five_condition_smoke_runs_explicit_mp3_gradient_check(self):
        cfg = configuration(self.root)
        cfg["optimization"]["attack_probabilities"] = [0.2] * 5
        cfg["optimization"]["mp3_bitrate"] = 32000
        cfg["optimization"]["monitor_attacks"] = [
            {"name": "none", "seed": 100}, {"name": "noise", "seed": 101, "std": 0.01},
            {"name": "crop", "seed": 102, "keep": 0.9}, {"name": "resample", "seed": 103, "rate": 36000},
            {"name": "mp3", "seed": 104, "bitrate": 32000}]
        self.config.write_text(json.dumps(cfg))
        args = argparse.Namespace(phase="smoke", run_dir=self.run_dir, config=self.config, perceptual_weight=None)
        with patch.dict(sys.modules, {"yaml": self.yaml_module, "timbru.config": self.config_module}), \
             patch.object(self.runner, "run_command", side_effect=self.fake_command), contextlib.redirect_stdout(io.StringIO()):
            self.runner.run_pipeline(args, {})
        gradient_commands = [command for command in self.commands if command[0] == "scripts/check_gradient.py"]
        self.assertEqual(len(gradient_commands), 2)
        self.assertEqual(gradient_commands[1][-2:], ["--attack", "mp3"])
        self.commands.clear()
        failure_dir = self.root / "outputs/mp3_gradient_failure"
        failure_dir.mkdir()
        args.run_dir = failure_dir

        def fail_mp3_gradient(arguments, run_dir, status):
            if arguments[0] == "scripts/check_gradient.py" and arguments[-2:] == ["--attack", "mp3"]:
                raise subprocess.CalledProcessError(2, arguments)
            self.fake_command(arguments, run_dir, status)

        status = {}
        with patch.dict(sys.modules, {"yaml": self.yaml_module, "timbru.config": self.config_module}), \
             patch.object(self.runner, "run_command", side_effect=fail_mp3_gradient), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                self.runner.run_pipeline(args, status)
        self.assertEqual(status["stage"], "gradient_mp3")
        self.assertFalse(any("embed" in command or "baseline" in command or "summarize" in command
                             for command in self.commands))

    def test_multiseed_probe_is_sequential_and_exports_comparable_results(self):
        self.config.write_text(json.dumps(self.four_monitor_configuration()))
        (self.root / "models/wavmark.pkl").unlink()  # Multi-probe does not invoke WavMark.
        probe_dir = self.root / "outputs/probe"
        probe_dir.mkdir()
        sample_id = self.rows[0]["sample_id"]
        args = argparse.Namespace(phase="dev", run_dir=probe_dir, config=self.config,
                                  perceptual_weight=None, sample_id=sample_id, key_seeds=[42, 43])
        status = {}
        with patch.dict(sys.modules, {"yaml": self.yaml_module, "timbru.config": self.config_module}), \
             patch.object(self.runner, "run_command", side_effect=self.fake_command), contextlib.redirect_stdout(io.StringIO()):
            self.runner.run_pipeline(args, status)

        cfg = json.loads((probe_dir / "config.yaml").read_text())
        self.assertEqual(cfg["seed"], 42)
        self.assertEqual(cfg["optimization"]["attack_probabilities"], [0.25] * 4)
        self.assertEqual(cfg["optimization"]["patience_steps"], cfg["optimization"]["max_steps"] + 1)
        selected = json.loads((probe_dir / "manifest.selected.json").read_text())
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["sample_id"], sample_id)
        key_commands = [command for command in self.commands if len(command) > 2 and command[2] == "generate-key"]
        self.assertEqual([command[command.index("--seed") + 1] for command in key_commands], ["42", "43"])
        embeds = [command for command in self.commands if len(command) > 2 and command[2] == "embed"]
        self.assertEqual(len(embeds), 2)
        self.assertEqual(len({command[command.index("--manifest") + 1] for command in embeds}), 1)
        self.assertEqual(len({command[command.index("--run-id") + 1] for command in embeds}), 2)
        self.assertFalse(any(len(command) > 2 and command[2] == "baseline" for command in self.commands))
        for seed in (42, 43):
            seed_dir = probe_dir / "keys" / f"seed_{seed}"
            self.assertTrue((seed_dir / "key.pt").is_file())
            self.assertTrue((seed_dir / "key.pt.json").is_file())
            self.assertTrue((seed_dir / "summary/summary.json").is_file())
        curves = (probe_dir / "curves.csv").read_text().splitlines()
        comparisons = (probe_dir / "comparison.csv").read_text().splitlines()
        self.assertEqual(len(curves), 5)  # Header plus two monitor points per key.
        self.assertEqual(len(comparisons), 3)
        with (probe_dir / "curves.csv").open(encoding="utf-8", newline="") as handle:
            curve_rows = list(csv.DictReader(handle))
        self.assertEqual([int(row["step"]) for row in curve_rows], [1, 3000, 1, 3000])
        self.assertEqual([float(row["optimization_elapsed_seconds"]) for row in curve_rows], [0.01, 30.0, 0.01, 30.0])
        self.assertEqual([float(row["monitor_mean_ber"]) for row in curve_rows], [0.25] * 4)
        with (probe_dir / "comparison.csv").open(encoding="utf-8", newline="") as handle:
            comparison_rows = list(csv.DictReader(handle))
        self.assertEqual([int(row["actual_steps"]) for row in comparison_rows], [3000, 3000])
        self.assertEqual([float(row["eval_seven_attack_mean_ber"]) for row in comparison_rows], [0.25, 0.25])
        metadata = json.loads((probe_dir / "run_metadata.json").read_text())
        self.assertEqual(metadata["key_seeds"], [42, 43])
        self.assertEqual(metadata["completed_key_seeds"], [42, 43])
        self.assertIn("sample_std", metadata["probe_statistics"]["eval_seven_attack_mean_ber"])
        self.assertEqual(status["stage"], "probe_complete")

    def test_multiseed_failure_preserves_finished_probe_and_stops_loop(self):
        self.config.write_text(json.dumps(self.four_monitor_configuration()))
        probe_dir = self.root / "outputs/probe-failure"
        probe_dir.mkdir()
        args = argparse.Namespace(phase="dev", run_dir=probe_dir, config=self.config,
                                  perceptual_weight=None, sample_id=self.rows[0]["sample_id"],
                                  key_seeds=[42, 43, 44])
        def fail_second_embed(arguments, run_dir, status):
            if arguments[:3] == ["-m", "timbru.cli", "embed"] and "_seed_43" in str(arguments):
                self.commands.append(list(map(str, arguments)))
                raise subprocess.CalledProcessError(1, arguments)
            return self.fake_command(arguments, run_dir, status)
        with patch.dict(sys.modules, {"yaml": self.yaml_module, "timbru.config": self.config_module}), \
             patch.object(self.runner, "run_command", side_effect=fail_second_embed), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                self.runner.run_pipeline(args, {})
        self.assertTrue((probe_dir / "keys/seed_42/summary/summary.json").is_file())
        self.assertFalse((probe_dir / "keys/seed_44/key.pt").exists())

    def test_explicit_target_id_is_shared_across_songs_and_keys(self):
        self.config.write_text(json.dumps(self.four_monitor_configuration()))
        self.rows[1]["target_bits"] = [1, 0] * 8
        target_id = "0011010011001010"
        target_bits = [int(bit) for bit in target_id]
        for index in (0, 1):
            self.commands.clear()
            run_dir = self.root / "outputs" / f"fixed_target_{index}"
            run_dir.mkdir()
            args = argparse.Namespace(phase="dev", run_dir=run_dir, config=self.config,
                                      perceptual_weight=None, sample_id=self.rows[index]["sample_id"],
                                      key_seeds=[42, 43], target_id=target_id)
            with patch.dict(sys.modules, {"yaml": self.yaml_module, "timbru.config": self.config_module}), \
                 patch.object(self.runner, "run_command", side_effect=self.fake_command), contextlib.redirect_stdout(io.StringIO()):
                self.runner.run_pipeline(args, {})
            selected = json.loads((run_dir / "manifest.selected.json").read_text())
            self.assertEqual(selected, [dict(self.rows[index], target_bits=target_bits)])
            self.assertEqual(json.loads((run_dir / "manifest.all.json").read_text()), self.rows)
            metadata = json.loads((run_dir / "run_metadata.json").read_text())
            self.assertEqual(metadata["target_id_override"], target_id)
            self.assertEqual(metadata["identity"]["target_id_override"], target_id)
            self.assertEqual(metadata["global_training_seed"], 42)
            for seed in (42, 43):
                result = json.loads((run_dir / "keys" / f"seed_{seed}" / "timbru" /
                                     f"{args.sample_id}.result.json").read_text())
                self.assertEqual(result["target_bits"], target_bits)
            evaluations = [cmd for cmd in self.commands if len(cmd) > 2 and cmd[2] == "evaluate"]
            self.assertEqual(len(evaluations), 2)
            for cmd in evaluations:
                self.assertEqual(list(map(int, cmd[cmd.index("--bits") + 1:cmd.index("--sample-id")])), target_bits)

    def test_explicit_target_id_validates_payload_before_model_work(self):
        for target_id in ("", "0" * 15, "0" * 17, "0" * 15 + "2", "0" * 15 + "０"):
            args = argparse.Namespace(phase="dev", run_dir=self.run_dir, config=self.config,
                                      perceptual_weight=None, target_id=target_id)
            self.commands.clear()
            with self.subTest(target_id=target_id), \
                 patch.dict(sys.modules, {"yaml": self.yaml_module, "timbru.config": self.config_module}), \
                 patch.object(self.runner, "run_command", side_effect=self.fake_command):
                with self.assertRaisesRegex(ValueError, "exactly 16 binary digits"):
                    self.runner.run_pipeline(args, {})
            self.assertEqual(self.commands, [])

    def test_cli_rejects_empty_or_nonbinary_target_id(self):
        for index, target_id in enumerate(("", "114514", "0101 1010", "０" * 16)):
            run_dir = self.root / "outputs" / f"invalid_target_{index}"
            argv = ["run_experiment.py", "--phase", "dev", "--run-dir", str(run_dir), "--target-id", target_id]
            with self.subTest(target_id=target_id), patch.object(sys, "argv", argv), \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.runner.main()
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(run_dir.exists())

    def test_probe_export_rejects_empty_truncated_reversed_and_invalid_logs(self):
        self.config.write_text(json.dumps(self.four_monitor_configuration()))
        args = argparse.Namespace(phase="dev", run_dir=self.run_dir, config=self.config,
                                  perceptual_weight=None, sample_id=self.rows[0]["sample_id"], key_seeds=[42])
        with patch.dict(sys.modules, {"yaml": self.yaml_module, "timbru.config": self.config_module}), \
             patch.object(self.runner, "run_command", side_effect=self.fake_command), contextlib.redirect_stdout(io.StringIO()):
            self.runner.run_pipeline(args, {})
        metadata = json.loads((self.run_dir / "run_metadata.json").read_text())
        self.assertIsNone(metadata["probe_statistics"]["eval_seven_attack_mean_ber"]["sample_std"])
        seed_dir = self.run_dir / "keys/seed_42"
        path = seed_dir / "timbru" / f"{args.sample_id}.jsonl"
        original = path.read_text()
        rows = [json.loads(line) for line in original.splitlines()]
        missing = json.loads(json.dumps(rows))
        del missing[0]["optimization_elapsed_seconds"]
        nonfinite = json.loads(json.dumps(rows))
        nonfinite[0]["message_loss"] = float("nan")
        invalid_logs = ["", original[:-4],
                        "\n".join(json.dumps(row) for row in reversed(rows)),
                        "\n".join(json.dumps(row) for row in missing),
                        "\n".join(json.dumps(row) for row in nonfinite)]
        for text in invalid_logs:
            path.write_text(text)
            with self.subTest(log=text[:60]), self.assertRaises(ValueError):
                self.runner.collect_probe_result(42, args.sample_id, seed_dir, 3000, self.rows[0]["target_bits"])
        path.write_text(original)
        summary_path = seed_dir / "summary/summary.json"
        summary = json.loads(summary_path.read_text())
        del summary["by_method"]["Timbru"]["attack_mean_ber"]["mp3"]
        summary_path.write_text(json.dumps(summary))
        with self.assertRaises(ValueError):
            self.runner.collect_probe_result(42, args.sample_id, seed_dir, 3000, self.rows[0]["target_bits"])

    def test_probe_cli_rejects_duplicate_seeds_before_creating_run(self):
        run_dir = self.root / "outputs/duplicate-seeds"
        args = ["run_experiment.py", "--phase", "dev", "--run-dir", str(run_dir),
                "--sample-id", self.rows[0]["sample_id"], "--key-seeds", "42", "43", "42"]
        with patch.object(sys, "argv", args), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                self.runner.main()
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(run_dir.exists())

    def test_multiseed_rejects_sample_not_in_dev_manifest(self):
        self.config.write_text(json.dumps(self.four_monitor_configuration()))
        probe_dir = self.root / "outputs/missing-sample"
        probe_dir.mkdir()
        args = argparse.Namespace(phase="dev", run_dir=probe_dir, config=self.config,
                                  perceptual_weight=None, sample_id="not a dev song", key_seeds=[42, 43])
        with patch.dict(sys.modules, {"yaml": self.yaml_module, "timbru.config": self.config_module}), \
             patch.object(self.runner, "run_command", side_effect=self.fake_command), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Expected exactly one dev manifest row"):
                self.runner.run_pipeline(args, {})
        self.assertFalse((probe_dir / "keys").exists())
        self.assertFalse((probe_dir / "run_metadata.json").exists())

    def test_failure_stops_following_stages(self):
        args = argparse.Namespace(phase="smoke", run_dir=self.run_dir, config=self.config, perceptual_weight=None)
        def fail(arguments, run_dir, status):
            if "embed" in arguments:
                raise subprocess.CalledProcessError(1, arguments)
            self.fake_command(arguments, run_dir, status)
        with patch.dict(sys.modules, {"yaml": self.yaml_module, "timbru.config": self.config_module}), \
             patch.object(self.runner, "run_command", side_effect=fail), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                self.runner.run_pipeline(args, {})
        self.assertFalse(any("baseline" in command or "summarize" in command for command in self.commands))

    def test_missing_offline_checkpoint_fails_before_model_work(self):
        (self.root / "models/wavmark.pkl").unlink()
        args = argparse.Namespace(phase="dev", run_dir=self.run_dir, config=self.config, perceptual_weight=None)
        with patch.dict(sys.modules, {"yaml": self.yaml_module, "timbru.config": self.config_module}), \
             patch.object(self.runner, "run_command", side_effect=self.fake_command), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(FileNotFoundError):
                self.runner.run_pipeline(args, {})
        self.assertFalse(any("generate-key" in command for command in self.commands))

    def test_empty_or_wrong_split_manifest_is_rejected(self):
        for rows in ([], self.rows[:1], [*self.rows, self.rows[0]]):
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                self.runner.selected_rows(rows, "smoke", configuration(self.root))

    def test_invalid_weight_rejected_before_start(self):
        for value in ("nan", "inf", "-1"):
            args = ["run_experiment.py", "--phase", "dev", "--run-dir", str(self.run_dir), "--perceptual-weight", value]
            with patch.object(sys, "argv", args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.runner.main()
                self.assertEqual(error.exception.code, 2)

    def test_uploaded_data_checksum_and_invalid_metadata(self):
        data = self.root / "data/MUSDB18-HQ"
        data.mkdir(parents=True)
        audio = data / "fixture.wav"
        audio.write_bytes(b"fixture audio")
        metadata = data / "subset_download.json"
        atomic_json(metadata, {"records": [{"path": "fixture.wav", "sha256": sha256_file(audio)}]})
        self.assertEqual(self.runner.verify_bundled_data(data, sha256_file)["checked_files"], 1)
        atomic_json(metadata, {"completed": [{"path": "fixture.wav", "sha256": sha256_file(audio)}]})
        self.assertEqual(self.runner.verify_bundled_data(data, sha256_file)["checked_files"], 1)
        audio.write_bytes(b"truncated")
        with self.assertRaises(ValueError):
            self.runner.verify_bundled_data(data, sha256_file)
        for records in ([], [{"path": "../outside", "sha256": "invalid"}]):
            atomic_json(metadata, {"records": records})
            with self.assertRaises(ValueError):
                self.runner.verify_bundled_data(data, sha256_file)

    def test_failed_status_is_preserved(self):
        args = ["run_experiment.py", "--phase", "smoke", "--run-dir", str(self.run_dir)]
        with patch.object(sys, "argv", args), patch.object(self.runner, "run_pipeline", side_effect=RuntimeError("fixture failure")), \
             patch.object(self.runner.os, "chdir"), patch.object(self.runner.signal, "signal"), \
             patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.runner.main(), 1)
        status = json.loads((self.run_dir / "status.json").read_text())
        self.assertEqual(status["status"], "FAILED")
        self.assertIn("fixture failure", status["error"])

    def test_failed_subprocess_keeps_command_record(self):
        process = Mock(pid=1234)
        process.wait.return_value = 7
        status = {"stage": "fixture"}
        with patch.object(self.runner.subprocess, "Popen", return_value=process), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                self.runner.run_command(["-m", "pip", "check"], self.run_dir, status)
        self.assertEqual(status["child_pid"], None)
        self.assertTrue((self.run_dir / "commands.jsonl").is_file())


class LauncherTests(unittest.TestCase):
    def test_bash_syntax_and_arguments_with_spaces(self):
        subprocess.run(["bash", "-n", ROOT / "scripts/run_server.sh"], check=True)
        for phase in ("smoke", "dev", "eval"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory(prefix="Timbru project's ") as folder:
                root = Path(folder)
                scripts = root / "scripts"
                scripts.mkdir()
                shutil.copy(ROOT / "scripts/run_server.sh", scripts)
                (scripts / "run_experiment.py").write_text("import json,sys\nprint(json.dumps(sys.argv), flush=True)\n")
                environment = {**os.environ, "TIMBRU_PYTHON": sys.executable}
                source_config = str(root / "config's name.yaml")
                options = ["--config", source_config]
                if phase == "dev":
                    options += ["--target-id", "0011010011001010"]
                result = subprocess.run(["bash", scripts / "run_server.sh", phase, *options],
                                        env=environment, text=True, capture_output=True, check=True)
                runs = list((root / "outputs").glob(phase + "_*"))
                self.assertEqual(len(runs), 1)
                deadline = time.monotonic() + 5
                log = runs[0] / "run.log"
                while (not log.exists() or not log.read_text().strip()) and time.monotonic() < deadline:
                    time.sleep(0.01)
                arguments = json.loads(log.read_text())
                self.assertEqual(arguments[-len(options):], options)
                self.assertIn(str(runs[0]), result.stdout)
                self.assertTrue((runs[0] / "pid").read_text().strip().isdigit())


if __name__ == "__main__":
    unittest.main()
