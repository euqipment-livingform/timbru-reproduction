"""Run one offline smoke/development/evaluation stage through the existing CLI."""

import argparse
import csv
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import time
import statistics
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MONITOR_ATTACKS = ("none", "noise", "crop", "resample")
EVALUATION_ATTACKS = ("none", "noise", "crop", "resample", "mp3", "aac", "dac")


def write_json(path, value):
    # Status reporting must also work when the experiment dependencies fail to import.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def run_command(arguments, run_dir, status):
    command = [sys.executable, *map(str, arguments)]
    print("RUN", shlex.join(command), flush=True)
    with (run_dir / "commands.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"stage": status["stage"], "argv": command}) + "\n")
    process = subprocess.Popen(command, cwd=ROOT)
    status["child_pid"] = process.pid
    write_json(run_dir / "status.json", status)
    try:
        returncode = process.wait()
    except BaseException:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    status["last_child_pid"] = process.pid
    status["child_pid"] = None
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def selected_rows(rows, phase, cfg):
    expected = {"dev": int(cfg["data"]["dev_songs"]), "eval": int(cfg["data"]["eval_songs"])}
    counts = {split: sum(row["split"] == split for row in rows) for split in expected}
    if counts != expected:
        raise ValueError(f"Manifest split counts differ from the configuration: {counts} != {expected}")
    split = "eval" if phase == "eval" else "dev"
    selected = [row for row in rows if row["split"] == split]
    if phase == "smoke":
        selected = selected[:1]
    if not selected:
        raise ValueError(f"No samples selected for {phase}")
    return selected


def verify_bundled_data(data_root, sha256_file):
    metadata_path = data_root / "subset_download.json"
    if not metadata_path.exists():
        return {"status": "metadata_unavailable", "checked_files": 0}
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    records = metadata.get("records", metadata.get("completed"))
    if not isinstance(records, list) or not records:
        raise ValueError("Bundled data metadata must contain non-empty records")
    for record in records:
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Bundled data paths must stay inside the data directory")
        path = data_root / relative
        if sha256_file(path) != record["sha256"]:
            raise ValueError(f"Data checksum mismatch after upload: {path}")
    return {"status": "verified", "checked_files": len(records)}


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def collect_probe_result(seed, sample_id, seed_dir, max_steps, target_bits):
    result_path = seed_dir / "timbru" / f"{sample_id}.result.json"
    log_path = seed_dir / "timbru" / f"{sample_id}.jsonl"
    summary_path = seed_dir / "summary" / "summary.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not entries:
        raise ValueError(f"Probe log has no monitor rows: {log_path}")
    if result.get("sample_metadata", {}).get("sample_id") != sample_id or result.get("target_bits") != target_bits:
        raise ValueError(f"Probe result does not match the locked sample/message: {result_path}")
    if int(result.get("steps", -1)) != int(max_steps) or int(entries[-1].get("step", -1)) != int(max_steps):
        raise ValueError(f"Probe did not complete the common {max_steps}-step budget: {result_path}")
    curve_rows = []
    for entry in entries:
        for field in ("step", "optimization_elapsed_seconds", "total_loss", "message_loss", "perceptual_loss",
                      "monitor_perceptual_loss", "monitor_mean_ber", "monitor_attack_metrics"):
            if field not in entry:
                raise ValueError(f"Monitor log is missing {field}: {log_path}")
        metrics = entry["monitor_attack_metrics"]
        if set(metrics) != set(MONITOR_ATTACKS):
            raise ValueError(f"Monitor attack set differs from the four-condition protocol at step {entry['step']}")
        for field in ("optimization_elapsed_seconds", "total_loss", "message_loss", "perceptual_loss",
                      "monitor_perceptual_loss", "monitor_mean_ber"):
            value = entry[field]
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"Monitor log has a missing/non-finite {field}: {log_path}")
        curve = {"key_seed": seed, "sample_id": sample_id, "step": entry["step"],
                 "optimization_elapsed_seconds": entry["optimization_elapsed_seconds"],
                 "total_loss": entry["total_loss"], "message_loss": entry["message_loss"],
                 "perceptual_loss": entry["perceptual_loss"],
                 "monitor_perceptual_loss": entry["monitor_perceptual_loss"],
                 "monitor_mean_ber": entry["monitor_mean_ber"]}
        for attack in MONITOR_ATTACKS:
            if "ber" not in metrics[attack]:
                raise ValueError(f"Monitor log is missing {attack} BER: {log_path}")
            if not isinstance(metrics[attack]["ber"], (int, float)) or not math.isfinite(float(metrics[attack]["ber"])):
                raise ValueError(f"Monitor log has a non-finite {attack} BER: {log_path}")
            curve[f"monitor_ber_{attack}"] = metrics[attack]["ber"]
        curve_rows.append(curve)

    last = entries[-1]
    best_metrics = result.get("best_monitor_attack_metrics", {})
    if set(best_metrics) != set(MONITOR_ATTACKS):
        raise ValueError(f"Best-checkpoint metrics do not contain all four monitors: {result_path}")
    for field in ("optimization_seconds", "best_monitor_mean_ber", "watermarked_si_snr_db"):
        value = result.get(field)
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"Probe result has a missing/non-finite {field}: {result_path}")
    by_method = summary.get("by_method", {}).get("Timbru", {})
    by_attack = by_method.get("attack_mean_ber", {})
    summary_attack = summary.get("by_method_attack", {}).get("Timbru", {})
    if summary.get("status") != "ok" or by_method.get("rows") != len(EVALUATION_ATTACKS) or \
       by_method.get("execution_error_count") != 0 or by_method.get("paired_sample_count") != 1 or \
       by_method.get("selected_attacks_complete") is not True:
        raise ValueError(f"Seven-attack result is incomplete or has execution errors: {summary_path}")
    if set(by_attack) != set(EVALUATION_ATTACKS):
        raise ValueError(f"Seven-attack summary is incomplete: {summary_path}")
    if any("exact_match_rate" not in summary_attack.get(name, {}) for name in EVALUATION_ATTACKS):
        raise ValueError(f"Seven-attack exact-match metrics are incomplete: {summary_path}")
    for attack in EVALUATION_ATTACKS:
        if not isinstance(by_attack[attack], (int, float)) or not math.isfinite(float(by_attack[attack])):
            raise ValueError(f"Seven-attack summary has an invalid {attack} BER: {summary_path}")
        exact_rate = summary_attack[attack]["exact_match_rate"]
        if not isinstance(exact_rate, (int, float)) or not math.isfinite(float(exact_rate)):
            raise ValueError(f"Seven-attack summary has an invalid {attack} full-recovery rate: {summary_path}")
    comparison = {"key_seed": seed, "sample_id": sample_id, "actual_steps": result["steps"],
        "optimization_seconds": result["optimization_seconds"],
        "last_four_monitor_mean_ber": last["monitor_mean_ber"],
        "best_four_monitor_mean_ber": result["best_monitor_mean_ber"], "best_step": result["best_step"],
        "eval_seven_attack_mean_ber": by_method["selected_attacks_mean_ber"],
        "full_message_recovery_rate": sum(summary_attack[name]["exact_match_rate"] for name in EVALUATION_ATTACKS) / len(EVALUATION_ATTACKS),
        "watermarked_si_snr_db": result["watermarked_si_snr_db"]}
    for attack in MONITOR_ATTACKS:
        comparison[f"last_monitor_ber_{attack}"] = last["monitor_attack_metrics"][attack]["ber"]
        comparison[f"best_monitor_ber_{attack}"] = best_metrics[attack]["ber"]
    for attack in EVALUATION_ATTACKS:
        comparison[f"eval_ber_{attack}"] = by_attack[attack]
    return curve_rows, comparison


def probe_statistics(rows):
    output = {}
    metrics = [name for name in rows[0] if name not in {"key_seed", "sample_id"}]
    for metric in metrics:
        values = [float(row[metric]) for row in rows]
        output[metric] = {"mean": statistics.mean(values),
                          "sample_std": statistics.stdev(values) if len(values) > 1 else None,
                          "min": min(values), "max": max(values)}
    return output


def run_multi_probe(args, cfg, config_path, run_dir, selected_path, row, cli, call, status, metadata):
    sample_id = row["sample_id"]
    target_bits = row["target_bits"]
    max_steps = int(cfg["optimization"]["max_steps"])
    curve_fields = ["key_seed", "sample_id", "step", "optimization_elapsed_seconds", "total_loss",
                    "message_loss", "perceptual_loss", "monitor_perceptual_loss", "monitor_mean_ber"] + [
                    f"monitor_ber_{name}" for name in MONITOR_ATTACKS]
    comparison_fields = ["key_seed", "sample_id", "actual_steps", "optimization_seconds",
                         "last_four_monitor_mean_ber", "best_four_monitor_mean_ber", "best_step",
                         "eval_seven_attack_mean_ber", "full_message_recovery_rate", "watermarked_si_snr_db"]
    comparison_fields += [f"last_monitor_ber_{name}" for name in MONITOR_ATTACKS]
    comparison_fields += [f"best_monitor_ber_{name}" for name in MONITOR_ATTACKS]
    comparison_fields += [f"eval_ber_{name}" for name in EVALUATION_ATTACKS]
    curves, comparisons = [], []

    for seed in args.key_seeds:
        seed_dir = run_dir / "keys" / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        status["current_key_seed"] = seed
        status["stage"] = "generate_key"
        write_json(run_dir / "status.json", status)
        key_path = seed_dir / "key.pt"
        cli(f"generate_key_seed_{seed}", "generate-key", "--seed", seed, "--output", key_path)
        key_metadata_path = key_path.with_suffix(key_path.suffix + ".json")
        key_metadata = json.loads(key_metadata_path.read_text(encoding="utf-8"))
        if int(key_metadata.get("seed", -1)) != seed:
            raise ValueError(f"Generated key metadata does not match seed {seed}: {key_metadata_path}")

        status["stage"] = "embed_seed"
        write_json(run_dir / "status.json", status)
        child_run_id = f"{run_dir.name}_seed_{seed}"
        timbru_dir = seed_dir / "timbru"
        cli(f"embed_seed_{seed}", "embed", "--manifest", selected_path, "--sample-id", sample_id,
            "--key", key_path, "--run-id", child_run_id, "--output-dir", timbru_dir)

        result_path = timbru_dir / f"{sample_id}.result.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        status["stage"] = "evaluate_seed"
        write_json(run_dir / "status.json", status)
        result_dir = seed_dir / "results"
        attacks_path = result_dir / "attacks.jsonl"
        cli(f"evaluate_seed_{seed}", "evaluate", "--method", "Timbru", "--audio", result["audio_path"],
            "--reference", result["reference_path"], "--key", key_path, "--bits", *map(str, target_bits),
            "--sample-id", sample_id, "--run-id", child_run_id, "--output", attacks_path)
        status["stage"] = "summarize_seed"
        write_json(run_dir / "status.json", status)
        summary_dir = seed_dir / "summary"
        call(f"summarize_seed_{seed}", ["-m", "timbru.cli", "summarize", attacks_path, "--output-dir", summary_dir])

        curve_rows, comparison = collect_probe_result(seed, sample_id, seed_dir, max_steps, target_bits)
        curves.extend(curve_rows)
        comparisons.append(comparison)
        write_csv(run_dir / "curves.csv", curves, curve_fields)
        write_csv(run_dir / "comparison.csv", comparisons, comparison_fields)
        metadata["completed_key_seeds"] = [item["key_seed"] for item in comparisons]
        metadata["probe_statistics"] = probe_statistics(comparisons)
        write_json(run_dir / "run_metadata.json", metadata)

    status["current_key_seed"] = None
    status["stage"] = "probe_complete"
    write_json(run_dir / "status.json", status)


def run_pipeline(args, status):
    import yaml
    from timbru.config import load_config, project_path, sha256_file

    run_dir = args.run_dir
    cfg = {key: value for key, value in load_config(args.config).items() if not key.startswith("_")}
    cfg["project_root"] = str(ROOT)
    target_id = getattr(args, "target_id", None)
    if target_id is not None and (len(target_id) != int(cfg["payload_bits"]) or any(bit not in "01" for bit in target_id)):
        raise ValueError(f"--target-id must contain exactly {cfg['payload_bits']} binary digits")
    if args.perceptual_weight is not None:
        cfg["loss"]["perceptual_weight"] = args.perceptual_weight
    if args.phase == "smoke":
        cfg["optimization"].update(max_steps=50, monitor_every=10, checkpoint_every=10)
    key_seeds = getattr(args, "key_seeds", None)
    if key_seeds:
        if len(cfg["optimization"]["attack_probabilities"]) != 4:
            raise ValueError("Multi-probe runs require the four-condition none/noise/crop/resample protocol")
        if {item["name"] for item in cfg["optimization"]["monitor_attacks"]} != set(MONITOR_ATTACKS):
            raise ValueError("Multi-probe runs require one fixed monitor for each of none/noise/crop/resample")
        cfg["seed"] = 42
        cfg["optimization"]["patience_steps"] = int(cfg["optimization"]["max_steps"]) + 1
    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    cfg = load_config(config_path)

    def call(stage, arguments):
        status["stage"] = stage
        write_json(run_dir / "status.json", status)
        run_command(arguments, run_dir, status)

    def cli(stage, command, *arguments):
        call(stage, ["-m", "timbru.cli", command, "--config", config_path, *arguments])

    call("dependencies", ["-m", "pip", "check"])
    cli("environment", "check-env", "--output", run_dir / "environment.json")
    missing = []
    required_checkpoints = [("clap_checkpoint", None), ("dac_checkpoint", "models/dac_44khz_8kbps.pth")]
    if not key_seeds:
        required_checkpoints.append(("wavmark_checkpoint", "models/wavmark.pkl"))
    for name, default in required_checkpoints:
        asset = project_path(cfg, cfg["models"].get(name, default))
        if not asset.is_file():
            missing.append(str(asset))
    if missing:
        raise FileNotFoundError("Upload the missing offline checkpoints: " + ", ".join(missing))

    status["stage"] = "data_integrity"
    write_json(run_dir / "status.json", status)
    data_root = project_path(cfg, cfg["data"]["musdb_root"])
    manifest_path = run_dir / "manifest.all.json"
    locked_manifest = getattr(args, "manifest", None)
    if locked_manifest is None:
        data_check = verify_bundled_data(data_root, sha256_file)
        write_json(run_dir / "data_check.json", data_check)
        cli("manifest", "make-manifest", "--output", manifest_path)
        manifest_rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        from timbru.manifest import read_locked_manifest, verify_locked_audio

        portable_rows = read_locked_manifest(locked_manifest, payload_bits=int(cfg["payload_bits"]))
        manifest_rows = [dict(row, source_path=str(data_root / row["source_path"])) for row in portable_rows]
        write_json(manifest_path, manifest_rows)
    rows = selected_rows(manifest_rows, args.phase, cfg)
    requested_sample_id = getattr(args, "sample_id", None)
    if requested_sample_id is not None:
        pool = manifest_rows if locked_manifest is not None and key_seeds else rows
        matches = [row for row in pool if row["sample_id"] == requested_sample_id]
        if len(matches) != 1:
            scope = "locked" if pool is manifest_rows else "dev"
            raise ValueError(f"Expected exactly one {scope} manifest row for sample_id {requested_sample_id!r}; found {len(matches)}")
        rows = matches
    if locked_manifest is not None:
        data_check = verify_locked_audio(rows, cfg["audio"]["duration_seconds"], sha256_file)
        data_check["locked_manifest_sha256"] = sha256_file(locked_manifest)
        write_json(run_dir / "data_check.json", data_check)
    if key_seeds and not requested_sample_id:
        raise ValueError("--key-seeds requires an explicit --sample-id")
    if target_id is not None:
        rows = [dict(row, target_bits=[int(bit) for bit in target_id]) for row in rows]
    selected_path = run_dir / "manifest.selected.json"
    write_json(selected_path, rows)
    source_hashes = {str(path.relative_to(ROOT)): sha256_file(path)
                     for path in sorted((ROOT / "timbru").glob("*.py"))}
    source_hashes["scripts/check_gradient.py"] = sha256_file(ROOT / "scripts/check_gradient.py")
    source_hashes["scripts/run_experiment.py"] = sha256_file(Path(__file__))
    identity = {"phase": args.phase, "config_sha256": sha256_file(config_path),
                "manifest_sha256": sha256_file(selected_path), "source_sha256": source_hashes,
                "sample_id": requested_sample_id, "key_seeds": key_seeds, "target_id_override": target_id}
    matching = []
    for previous in sorted((ROOT / "outputs").glob("*/run_metadata.json")):
        try:
            metadata = json.loads(previous.read_text(encoding="utf-8"))
            previous_status = json.loads(previous.with_name("status.json").read_text(encoding="utf-8"))
            if metadata.get("identity") == identity and previous_status.get("status") == "SUCCEEDED":
                matching.append(str(previous.parent))
        except (OSError, json.JSONDecodeError):
            continue
    run_metadata = {"identity": identity, "matching_completed_runs": matching,
                    "source_config": str(Path(args.config).resolve()), "sample_ids": [row["sample_id"] for row in rows],
                    "sample_id": requested_sample_id, "key_seeds": key_seeds or [],
                    "target_id_override": target_id,
                    "global_training_seed": cfg["seed"], "data_subset": str(project_path(cfg, cfg["data"]["musdb_root"]))}
    write_json(run_dir / "run_metadata.json", run_metadata)
    if matching:
        print("Matching completed runs:", *matching, sep="\n", flush=True)

    if key_seeds:
        run_multi_probe(args, cfg, config_path, run_dir, selected_path, rows[0], cli, call, status, run_metadata)
        return

    key_path = run_dir / "key.pt"
    cli("key", "generate-key", "--output", key_path)
    if args.phase == "smoke":
        row = rows[0]
        gradient_arguments = ["scripts/check_gradient.py", "--config", config_path, "--audio", row["source_path"],
                              "--start-seconds", row["start_frame"] / row["source_sample_rate"], "--key", key_path]
        call("gradient", gradient_arguments)
        if len(cfg["optimization"]["attack_probabilities"]) == 5:
            call("gradient_mp3", [*gradient_arguments, "--attack", "mp3"])

    cli("timbru_embed", "embed", "--manifest", selected_path, "--key", key_path,
        "--run-id", run_dir.name, "--output-dir", run_dir / "timbru")
    cli("wavmark_embed", "baseline", "--manifest", selected_path, "--output-dir", run_dir / "wavmark")
    if args.phase == "smoke":
        sample_id = rows[0]["sample_id"]
        cli("independent_decode", "decode", "--audio", run_dir / "timbru" / f"{sample_id}.timbru.wav",
            "--key", key_path, "--output", run_dir / "independent_decode.json")

    result_paths = []
    for row in rows:
        sample_id = row["sample_id"]
        bits = list(map(str, row["target_bits"]))
        for method, folder, suffix, reference_suffix in (
                ("Timbru", "timbru", "timbru.wav", "reference.wav"),
                ("WavMark", "wavmark", "wavmark.wav", "wavmark.reference.wav")):
            result_path = run_dir / "results" / f"{sample_id}.{method}.jsonl"
            arguments = ["--method", method, "--audio", run_dir / folder / f"{sample_id}.{suffix}",
                         "--reference", run_dir / folder / f"{sample_id}.{reference_suffix}",
                         "--bits", *bits, "--sample-id", sample_id, "--run-id", run_dir.name,
                         "--output", result_path]
            if method == "Timbru":
                arguments.extend(["--key", key_path])
            cli(f"evaluate_{method}_{sample_id}", "evaluate", *arguments)
            result_paths.append(result_path)
    # summarize has its own parser and receives no --config argument.
    call("summary", ["-m", "timbru.cli", "summarize", *result_paths, "--output-dir", run_dir / "summary"])
    estimates = []
    for row in rows:
        result = json.loads((run_dir / "timbru" / f"{row['sample_id']}.result.json").read_text(encoding="utf-8"))
        seconds, steps = result["optimization_seconds"], result["steps"]
        estimates.append({"sample_id": row["sample_id"], "optimization_seconds": seconds, "steps": steps,
                          "linear_3000_step_seconds": seconds / steps * 3000})
    write_json(run_dir / "timing.json", estimates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "dev", "eval"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--manifest", type=Path, help="Locked manifest with source paths relative to the configured MUSDB18-HQ root")
    parser.add_argument("--perceptual-weight", type=float)
    parser.add_argument("--sample-id")
    parser.add_argument("--target-id", help="Explicit binary payload shared by all selected samples and keys")
    parser.add_argument("--key-seeds", nargs="+", type=int,
                        help="Explicit key seeds for a sequential single-sample dev comparison")
    args = parser.parse_args()
    if args.target_id is not None and (not args.target_id or any(bit not in "01" for bit in args.target_id)):
        parser.error("--target-id must be a non-empty binary string, for example 1010001110110001")
    if args.sample_id is not None and (args.phase != "dev" or not args.sample_id.strip()):
        parser.error("--sample-id requires a non-empty sample ID and --phase dev")
    if args.key_seeds is not None:
        if args.phase != "dev":
            parser.error("--key-seeds is supported only with --phase dev")
        if not args.sample_id:
            parser.error("--key-seeds requires an explicit --sample-id")
        if len(args.key_seeds) != len(set(args.key_seeds)):
            parser.error("--key-seeds values must be unique; duplicate seeds would target the same output directory")
    if args.perceptual_weight is not None and (not math.isfinite(args.perceptual_weight) or args.perceptual_weight < 0):
        parser.error("perceptual-weight must be finite and non-negative")
    args.run_dir = args.run_dir.resolve()
    args.config = args.config.resolve()
    if args.manifest is not None:
        args.manifest = args.manifest.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if (args.run_dir / "status.json").exists():
        raise FileExistsError("Use a new run directory; the existing status and results are preserved")
    os.chdir(ROOT)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    status = {"phase": args.phase, "status": "RUNNING", "stage": "startup", "pid": os.getpid(),
              "sample_id": args.sample_id, "key_seeds": args.key_seeds or [], "current_key_seed": None,
              "child_pid": None, "started_at": datetime.now(timezone.utc).isoformat()}
    write_json(args.run_dir / "status.json", status)
    started = time.monotonic()

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        run_pipeline(args, status)
        status["status"] = "SUCCEEDED"
    except KeyboardInterrupt as error:
        status.update(status="INTERRUPTED", error=str(error))
    except Exception as error:
        status.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        import traceback
        traceback.print_exc()
    finally:
        status.update(ended_at=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic() - started)
        write_json(args.run_dir / "status.json", status)
    print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)
    return 0 if status["status"] == "SUCCEEDED" else 1


if __name__ == "__main__":
    sys.exit(main())
