from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path
import torch
from .audio import clap_input, save_audio, load_audio
from .attacks import apply_attack, codec_roundtrip, sample_training_attack
from .config import atomic_json, sha256_file
from .losses import MultiScaleMelLoss, weighted_total
from .watermark import message_loss, project, decode_bits, bit_metrics

def atomic_torch_save(obj, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)

def _move_optimizer_state(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value): state[key] = value.to(device)

def restore_training_attack_counts(saved_counts, attack_names):
    if isinstance(saved_counts, dict) and set(saved_counts) == set(attack_names):
        return {name: int(saved_counts[name]) for name in attack_names}, True
    return None, False

def validate_resume_protocol(saved_protocol, current_protocol):
    if saved_protocol is not None and saved_protocol != current_protocol:
        raise ValueError("Resume refused: training attack protocol differs from the checkpoint")

def monitor_decision(attack_metrics, best_ber, best_perceptual, monitor_perceptual):
    mean_ber = sum(item["ber"] for item in attack_metrics.values()) / len(attack_metrics)
    recovery_improved = mean_ber < best_ber
    checkpoint_improved = recovery_improved or (mean_ber == best_ber and monitor_perceptual < best_perceptual)
    return mean_ber, recovery_improved, checkpoint_improved

def patience_expired(step, last_recovery_improvement, patience_steps):
    return step - last_recovery_improvement >= patience_steps

def _monitor(audio, key, clap, bits, cfg):
    audio_cfg = cfg["audio"]
    results = {}
    for attack in cfg["optimization"]["monitor_attacks"]:
        name = attack["name"]
        params = {k: v for k, v in attack.items() if k not in ("name", "seed")}
        rng = torch.Generator(device="cpu").manual_seed(int(attack.get("seed", 0)))
        if name == "mp3":
            attacked, codec_metadata = codec_roundtrip(audio, "mp3", int(params["bitrate"]), int(audio_cfg["sample_rate"]))
            params = params | {"codec_metadata": codec_metadata}
        else:
            attacked = apply_attack(audio, name, params, rng, audio_cfg["sample_rate"])
        adapted = clap_input(attacked.squeeze(0), audio_cfg["sample_rate"], audio_cfg["clap_sample_rate"], audio_cfg["clap_max_seconds"])
        feature = clap(adapted, normalize=True)
        projection = project(feature, key, float(cfg["clap"]["feature_scale"]))
        metric = bit_metrics(decode_bits(projection), bits.long())
        results[name] = {"ber": metric["ber"], "exact_match": metric["exact_match"],
                         "projection_min": float(projection.min().item()), "projection_max": float(projection.max().item()),
                         "params": params}
    return results

def embed_one(audio: torch.Tensor, bits: torch.Tensor, key: torch.Tensor, vae, clap, cfg: dict,
              output_dir: str | Path, sample_id: str, run_id: str, resume: bool = False,
              sample_metadata: dict | None = None) -> dict:
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    device = key.device
    audio = audio.to(device).unsqueeze(0)
    bits = bits.reshape(-1).to(device=device, dtype=torch.long)
    if bits.numel() != int(cfg["payload_bits"]) or not torch.all((bits == 0) | (bits == 1)):
        raise ValueError(f"Expected exactly {cfg['payload_bits']} binary target bits")
    config_json = json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, sort_keys=True, ensure_ascii=False, default=str)
    bits_cpu = bits.detach().cpu().contiguous()
    signature_payload = ((config_json + sample_id).encode("utf-8") + audio.detach().cpu().contiguous().numpy().tobytes()
                         + key.detach().cpu().contiguous().numpy().tobytes() + bits_cpu.numpy().tobytes())
    run_signature = hashlib.sha256(signature_payload).hexdigest()
    config_snapshot = output_dir / "config_snapshot.json"
    if config_snapshot.exists():
        previous = json.loads(config_snapshot.read_text(encoding="utf-8"))
        if previous.get("config_json") != config_json and resume:
            raise ValueError("Resume refused: configuration differs from saved run snapshot")
    else:
        atomic_json(config_snapshot, {"run_id": run_id, "config_json": config_json})

    opt_cfg, loss_cfg, audio_cfg = cfg["optimization"], cfg["loss"], cfg["audio"]
    attack_names = ["none", "noise", "crop", "resample"] + (["mp3"] if len(opt_cfg["attack_probabilities"]) == 5 else [])
    training_protocol = {"attack_names": attack_names,
                         "mp3_bitrate": int(opt_cfg["mp3_bitrate"]) if "mp3" in attack_names else None}
    latent, length = vae.encode(audio)
    delta = torch.nn.Parameter(torch.zeros_like(latent))
    optimizer = torch.optim.Adam([delta], lr=float(opt_cfg["learning_rate"]))
    mel = MultiScaleMelLoss().to(device)
    rng = torch.Generator(device="cpu").manual_seed(int(cfg["seed"]))
    state_path = output_dir / f"{sample_id}.state.pt"
    log_path = output_dir / f"{sample_id}.jsonl"
    best_path = output_dir / f"{sample_id}.best.pt"
    if not resume and any(p.exists() for p in (state_path, best_path, log_path)):
        raise FileExistsError(f"Run artifacts already exist for {sample_id}; use a new run directory or pass --resume")
    start_step, best_ber, best_perceptual, best_step, last_recovery_improvement = 0, float("inf"), float("inf"), 0, 0
    best_attack_metrics = {}
    training_attack_counts = {name: 0 for name in attack_names}
    training_attack_counts_known = True
    if resume:
        if not state_path.exists(): raise FileNotFoundError(f"No resumable checkpoint exists: {state_path}")
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state["run_id"] != run_id or state["sample_id"] != sample_id or state.get("run_signature") != run_signature:
            raise ValueError("Checkpoint identity mismatch (run, sample, audio, key, message, model weights, or configuration changed)")
        validate_resume_protocol(state.get("training_protocol"), training_protocol)
        delta.data.copy_(state["delta"].to(device))
        optimizer.load_state_dict(state["optimizer"]); _move_optimizer_state(optimizer, device)
        start_step = state["step"]
        best_ber, best_perceptual, best_step = state["best_ber"], state["best_perceptual"], state["best_step"]
        last_recovery_improvement = state["last_recovery_improvement"]
        best_attack_metrics = state.get("best_attack_metrics", {})
        training_attack_counts, training_attack_counts_known = restore_training_attack_counts(
            state.get("training_attack_counts"), attack_names)
        if not training_attack_counts_known:
            # Legacy checkpoints did not track sampled attacks; report coverage as unknown.
            training_attack_counts = None
            training_attack_counts_known = False
        rng.set_state(state["torch_rng"].cpu())
        if state.get("best_delta") is not None:
            atomic_torch_save({"delta": state["best_delta"], "step": best_step, "ber": best_ber,
                               "perceptual": best_perceptual, "attack_metrics": best_attack_metrics,
                               "target_bits": bits_cpu, "run_signature": run_signature}, best_path)
        if log_path.exists():
            retained = []
            for line in log_path.read_text(encoding="utf-8").splitlines():
                if not line.strip(): continue
                entry = json.loads(line)
                if int(entry.get("step", 0)) <= start_step: retained.append(json.dumps(entry))
            log_path.write_text("\n".join(retained) + ("\n" if retained else ""), encoding="utf-8")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device); torch.cuda.synchronize(device)
    t0 = time.perf_counter(); step = start_step

    def save_resume_state(step_to_save):
        best_delta = torch.load(best_path, map_location="cpu", weights_only=False)["delta"] if best_path.exists() else None
        atomic_torch_save({"run_id": run_id, "sample_id": sample_id, "run_signature": run_signature,
                           "training_protocol": training_protocol,
                           "target_bits": bits_cpu, "step": step_to_save, "delta": delta.detach().cpu(),
                           "optimizer": optimizer.state_dict(), "best_ber": best_ber,
                           "best_perceptual": best_perceptual, "best_step": best_step,
                           "last_recovery_improvement": last_recovery_improvement,
                           "best_attack_metrics": best_attack_metrics, "best_delta": best_delta,
                           "training_attack_counts": training_attack_counts,
                           "training_attack_counts_known": training_attack_counts_known,
                           "torch_rng": rng.get_state().cpu()}, state_path)

    # Establish a valid recovery point before the first optimizer update. Later
    # checkpoints are written only after a complete monitored step and log row.
    # If interrupted between checkpoints, the previous state file remains the
    # authoritative step/RNG/optimizer snapshot and later log rows are trimmed
    # on resume.
    save_resume_state(start_step)

    try:
        for step in range(start_step + 1, int(opt_cfg["max_steps"]) + 1):
            watermarked = vae.decode(latent + delta, length)
            attacked, attack_name, attack_params = sample_training_attack(watermarked, cfg, rng)
            adapted = clap_input(attacked.squeeze(0), audio_cfg["sample_rate"], audio_cfg["clap_sample_rate"], audio_cfg["clap_max_seconds"])
            features = clap(adapted, normalize=True)
            projections = project(features, key, float(cfg["clap"]["feature_scale"]))
            lm = message_loss(projections, bits.float().reshape(1, -1), float(loss_cfg["message_margin"]))
            lp = mel(watermarked, audio)
            total = weighted_total(lm, lp, float(loss_cfg["message_weight"]), float(loss_cfg["perceptual_weight"]))
            optimizer.zero_grad(set_to_none=True); total.backward()
            if delta.grad is None or not torch.isfinite(delta.grad).all():
                raise RuntimeError("Residual gradient is missing or non-finite")
            optimizer.step()
            if training_attack_counts is not None:
                training_attack_counts[attack_name] += 1

            should_monitor = step % int(opt_cfg["monitor_every"]) == 0 or step == 1 or step == int(opt_cfg["max_steps"])
            if should_monitor:
                with torch.no_grad():
                    monitor_audio = vae.decode(latent + delta, length)
                    attack_metrics = _monitor(monitor_audio, key, clap, bits, cfg)
                    monitor_lp = float(mel(monitor_audio, audio).item())
                    mean_ber, recovery_improved, checkpoint_improved = monitor_decision(
                        attack_metrics, best_ber, best_perceptual, monitor_lp)
                    if recovery_improved: last_recovery_improvement = step
                    if checkpoint_improved:
                        best_ber, best_perceptual, best_step = mean_ber, monitor_lp, step
                        best_attack_metrics = attack_metrics
                        atomic_torch_save({"delta": delta.detach().cpu(), "step": step, "ber": best_ber,
                                           "perceptual": best_perceptual, "attack_metrics": best_attack_metrics,
                                           "target_bits": bits_cpu, "run_signature": run_signature}, best_path)
                    flat_projection = attack_metrics.get("none", {})
                    record = {"run_id": run_id, "sample_id": sample_id, "step": step,
                              "total_loss": float(total.item()), "message_loss": float(lm.item()),
                              "perceptual_loss": float(lp.item()), "monitor_mean_ber": mean_ber,
                              "monitor_attack_metrics": attack_metrics, "monitor_perceptual_loss": monitor_lp,
                              "optimization_elapsed_seconds": time.perf_counter() - t0,
                              "projection_min": flat_projection.get("projection_min"),
                              "projection_max": flat_projection.get("projection_max"),
                              "feature_norm": float(features.norm(dim=-1).mean().item()),
                              "optimization_attack": attack_name, "optimization_attack_params": attack_params,
                              "training_attack_counts": training_attack_counts,
                              "training_attack_counts_known": training_attack_counts_known,
                              "training_protocol": training_protocol,
                              "recovery_improved": recovery_improved}
                    with log_path.open("a", encoding="utf-8") as f: f.write(json.dumps(record) + "\n")
                    if step % int(opt_cfg["checkpoint_every"]) == 0: save_resume_state(step)
                    if patience_expired(step, last_recovery_improvement, int(opt_cfg["patience_steps"])): break
    except KeyboardInterrupt:
        # Keep the last complete atomic checkpoint. The in-memory optimizer,
        # residual, and RNG may represent different points within this step.
        raise

    save_resume_state(step)
    if not best_path.exists(): raise RuntimeError("Optimization ended before a monitor checkpoint was created")
    delta.data.copy_(torch.load(best_path, map_location="cpu", weights_only=False)["delta"].to(device))
    with torch.no_grad(): reconstruction = vae.decode(latent, length); final_audio = vae.decode(latent + delta, length)

    reference_path = output_dir / f"{sample_id}.reference.wav"
    reconstruction_path = output_dir / f"{sample_id}.vae_reconstruction.wav"
    wav_path = output_dir / f"{sample_id}.timbru.wav"
    reference_meta = save_audio(reference_path, audio, audio_cfg["sample_rate"], audio_cfg["save_subtype"])
    reconstruction_meta = save_audio(reconstruction_path, reconstruction, audio_cfg["sample_rate"], audio_cfg["save_subtype"])
    watermarked_meta = save_audio(wav_path, final_audio, audio_cfg["sample_rate"], audio_cfg["save_subtype"])
    # Metrics use the actual PCM16 artifacts after reloading, with strict alignment.
    reloaded_reference = load_audio(reference_path, audio_cfg["sample_rate"], audio_cfg["channels"])
    reloaded_reconstruction = load_audio(reconstruction_path, audio_cfg["sample_rate"], audio_cfg["channels"])
    reloaded_watermarked = load_audio(wav_path, audio_cfg["sample_rate"], audio_cfg["channels"])
    from .metrics import si_snr
    quality = {"vae_reconstruction_si_snr_db": si_snr(reloaded_reference, reloaded_reconstruction),
               "watermarked_si_snr_db": si_snr(reloaded_reference, reloaded_watermarked)}
    if device.type == "cuda": torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    runtime_info = {"device": str(device), "dtype": str(audio.dtype), "torch_version": torch.__version__,
                    "cuda_runtime": torch.version.cuda,
                    "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    result = {"run_id": run_id, "sample_id": sample_id, "method": "Timbru", "audio_path": str(wav_path),
              "reference_path": str(reference_path), "vae_reconstruction_path": str(reconstruction_path),
              "target_bits": bits_cpu.tolist(), "sample_metadata": sample_metadata or {},
              "run_signature": run_signature, "model_sha256": cfg.get("runtime_model_sha256", {}),
              "reference_sha256": sha256_file(reference_path), "reconstruction_sha256": sha256_file(reconstruction_path),
              "audio_sha256": sha256_file(wav_path), "steps": step, "best_step": best_step,
              "best_monitor_mean_ber": best_ber, "best_monitor_attack_metrics": best_attack_metrics,
              "training_protocol": training_protocol,
              "training_attack_counts": training_attack_counts,
              "training_attack_counts_known": training_attack_counts_known,
              "optimization_seconds": elapsed, "cuda_peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
              "runtime": runtime_info,
              **quality, "save_metadata": {"reference": reference_meta, "reconstruction": reconstruction_meta, "watermarked": watermarked_meta}}
    atomic_json(output_dir / f"{sample_id}.result.json", result)
    return result
