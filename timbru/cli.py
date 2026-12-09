from __future__ import annotations
import argparse, json, platform, shutil, time
import importlib.metadata
from pathlib import Path
import torch
from .config import load_config, project_path, seed_everything, atomic_json, sha256_file

def read_json(path): return json.loads(Path(path).read_text(encoding="utf-8"))

def cmd_env(args):
    cfg = load_config(args.config); device_name = args.device or cfg["device"]
    info = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available(), "requested_device": device_name}
    if torch.cuda.is_available(): info["gpu"] = torch.cuda.get_device_name(torch.device(device_name) if device_name.startswith("cuda") else 0)
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(torch.device(device_name) if device_name.startswith("cuda") else 0)
        info["gpu_total_memory_bytes"] = int(prop.total_memory)
    for k in ("vae_local_path", "clap_checkpoint", "wavmark_checkpoint", "dac_checkpoint"):
        if k not in cfg["models"]: continue
        p = project_path(cfg, cfg["models"][k]); info[k] = {"path": str(p), "exists": p.exists()}
    info["roberta_local_path"] = str(project_path(cfg, "roberta-base"))
    info["roberta_local_exists"] = project_path(cfg, "roberta-base").is_dir()
    info["ffmpeg"] = shutil.which("ffmpeg")
    packages = {"torch": "torch", "torchaudio": "torchaudio", "diffusers": "diffusers", "transformers": "transformers",
                "laion-clap": "laion-clap", "descript-audio-codec": "descript-audio-codec",
                "descript-audiotools": "descript-audiotools", "wavmark": "wavmark", "soundfile": "soundfile"}
    info["package_versions"] = {}
    for package, dist_name in packages.items():
        try: info["package_versions"][package] = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError: info["package_versions"][package] = None
    if args.output: atomic_json(args.output, info)
    print(json.dumps(info, indent=2, ensure_ascii=False))

def cmd_manifest(args):
    from .dataset import make_manifest
    cfg = load_config(args.config); data = cfg["data"]
    out = Path(args.output) if args.output else project_path(cfg, data["manifest_dir"]) / f"{args.split}.json"
    rows = make_manifest(args.root or project_path(cfg, data["musdb_root"]), out, args.seed if args.seed is not None else cfg["seed"],
                         data["dev_songs"], data["eval_songs"], cfg["audio"]["sample_rate"], cfg["audio"]["duration_seconds"])
    print(f"Wrote {len(rows)} rows to {out}")

def cmd_key(args):
    from .models import resolve_device, ClapEncoder
    from .watermark import generate_key, save_key
    cfg = load_config(args.config); device = resolve_device(args.device or cfg["device"])
    clap = ClapEncoder(project_path(cfg, cfg["models"]["clap_checkpoint"]), cfg["models"]["clap_architecture"], device)
    # Derive dimension from a fixed zero waveform without changing model parameters.
    x = torch.zeros((1, cfg["audio"]["clap_sample_rate"] * cfg["audio"]["clap_max_seconds"]), device=device)
    with torch.no_grad(): dim = int(clap(x).shape[-1])
    key = generate_key(dim, args.bits or cfg["payload_bits"], args.seed if args.seed is not None else cfg["seed"], device)
    out = Path(args.output) if args.output else project_path(cfg, "models/timbru_key.pt")
    save_key(out, key, args.seed if args.seed is not None else cfg["seed"], {"feature_dim": dim, "payload_bits": key.shape[0], "clap_architecture": cfg["models"]["clap_architecture"], "checkpoint": str(project_path(cfg, cfg["models"]["clap_checkpoint"])), "clap_weights_sha256": clap.weights_sha256})
    print(f"Saved key {key.shape} to {out}")

def load_stack(cfg, device):
    from .models import load_models
    return load_models(cfg, device)

def load_clap_only(cfg, device):
    from .models import ClapEncoder
    return ClapEncoder(project_path(cfg, cfg["models"]["clap_checkpoint"]), cfg["models"]["clap_architecture"], device)

def cmd_embed(args):
    from .audio import load_audio, fixed_duration_clip
    from .dataset import read_manifest_audio
    from .models import resolve_device
    from .optimizer import embed_one
    from .watermark import load_key
    cfg = load_config(args.config); seed_everything(cfg["seed"]); device = resolve_device(args.device or cfg["device"])
    rows = read_json(args.manifest) if args.manifest else [{"sample_id": Path(args.input).stem, "source_path": args.input,
        "source_sample_rate": cfg["audio"]["sample_rate"], "start_frame": 0, "target_bits": args.bits or [0,1]*8, "split": "single"}]
    if args.sample_id: rows = [r for r in rows if r["sample_id"] == args.sample_id]
    if not rows: raise ValueError("No manifest rows selected")
    vae, clap = load_stack(cfg, device); key, key_metadata = load_key(args.key or project_path(cfg, "models/timbru_key.pt"), device)
    if key_metadata.get("clap_weights_sha256") and key_metadata["clap_weights_sha256"] != clap.weights_sha256:
        raise ValueError("Key was generated with a different CLAP checkpoint")
    cfg["runtime_model_sha256"] = {"vae": vae.weights_sha256, "clap": clap.weights_sha256}
    out_dir = Path(args.output_dir) if args.output_dir else project_path(cfg, "outputs") / (args.run_id or time.strftime("%Y%m%dT%H%M%S"))
    run_id = args.run_id or out_dir.name
    for row in rows:
        if args.manifest:
            audio = read_manifest_audio(row, cfg["audio"]["sample_rate"], cfg["audio"]["channels"], cfg["audio"]["duration_seconds"])
            clip_info = {"start_sample": round(row["start_frame"] * cfg["audio"]["sample_rate"] / row["source_sample_rate"]), "start_seconds": row["start_frame"] / row["source_sample_rate"], "sample_rate": cfg["audio"]["sample_rate"], "duration_seconds": cfg["audio"]["duration_seconds"]}
        else:
            raw = load_audio(row["source_path"], cfg["audio"]["sample_rate"], cfg["audio"]["channels"])
            audio, clip_info = fixed_duration_clip(raw, cfg["audio"]["sample_rate"], cfg["audio"]["duration_seconds"], args.start_seconds)
        row["clip_info"] = clip_info
        bits = torch.tensor(row.get("target_bits", args.bits or [0,1]*8), dtype=torch.float32)
        result = embed_one(audio, bits, key, vae, clap, cfg, out_dir, row["sample_id"], run_id, args.resume, row)
        print(json.dumps(result, ensure_ascii=False))

def cmd_decode(args):
    from .audio import load_audio, clap_input
    from .models import resolve_device
    from .watermark import load_key, project, decode_bits
    cfg = load_config(args.config); device = resolve_device(args.device or cfg["device"])
    clap = load_clap_only(cfg, device); key, metadata = load_key(args.key, device)
    if metadata.get("clap_weights_sha256") and metadata["clap_weights_sha256"] != clap.weights_sha256:
        raise ValueError("Key and loaded CLAP checkpoint hashes differ")
    audio = load_audio(args.audio, cfg["audio"]["sample_rate"], cfg["audio"]["channels"]).to(device)
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device); torch.cuda.synchronize(device)
    decode_start = time.perf_counter()
    with torch.no_grad():
        feature = clap(clap_input(audio, cfg["audio"]["sample_rate"], cfg["audio"]["clap_sample_rate"], cfg["audio"]["clap_max_seconds"]), normalize=cfg["clap"]["feature_mode"] == "normalized")
        p = project(feature, key, cfg["clap"]["feature_scale"]); bits = decode_bits(p)
    if device.type == "cuda": torch.cuda.synchronize(device)
    result = {"audio": str(Path(args.audio).resolve()), "key_metadata": metadata, "projections": p.cpu().tolist(), "bits": bits.cpu().tolist(),
              "decode_seconds": time.perf_counter()-decode_start, "clap_weights_sha256": clap.weights_sha256,
              "cuda_peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    print(json.dumps(result, indent=2))
    if args.output: atomic_json(args.output, result)

def cmd_eval(args):
    from .audio import load_audio, clap_input
    from .attacks import apply_file_attack
    from .models import resolve_device
    from .watermark import load_key, project, decode_bits
    from .metrics import score_decode, si_snr
    cfg = load_config(args.config); device = resolve_device(args.device or cfg["device"])
    if args.method == "Timbru" and not args.key: raise ValueError("--key is required for Timbru evaluation")
    key, key_metadata = load_key(args.key, device) if args.method == "Timbru" else (None, {})
    clap = load_clap_only(cfg, device) if args.method == "Timbru" else None
    if clap is not None and key_metadata.get("clap_weights_sha256") and key_metadata["clap_weights_sha256"] != clap.weights_sha256:
        raise ValueError("Key and loaded CLAP checkpoint hashes differ")
    if len(args.bits) != int(cfg["payload_bits"]) or any(bit not in (0,1) for bit in args.bits):
        raise ValueError(f"Exactly {cfg['payload_bits']} binary target bits are required")
    sidecar = (Path(args.audio).with_name(f"{args.sample_id}.result.json") if args.method == "Timbru"
               else Path(args.audio).with_name(f"{args.sample_id}.wavmark.json"))
    if not sidecar.exists(): raise FileNotFoundError(f"Run metadata is required to verify clip alignment: {sidecar}")
    artifact = read_json(sidecar)
    if artifact.get("audio_sha256") != sha256_file(args.audio): raise ValueError("Embedded audio hash does not match its run metadata")
    if artifact.get("reference_sha256") != sha256_file(args.reference): raise ValueError("Reference clip hash does not match its run metadata")
    if artifact.get("target_bits") != args.bits: raise ValueError("Evaluation target bits differ from the bits used during embedding")
    if args.method == "Timbru":
        source = load_audio(args.reference, cfg["audio"]["sample_rate"], cfg["audio"]["channels"])
        original = load_audio(args.audio, cfg["audio"]["sample_rate"], cfg["audio"]["channels"])
        attack_rate = cfg["audio"]["sample_rate"]
    else:
        import torchaudio
        from .baseline import load_wavmark_model
        checkpoint = project_path(cfg, cfg["models"].get("wavmark_checkpoint", "models/wavmark.pkl"))
        wavmark_model = load_wavmark_model(device, checkpoint)
        source = load_audio(args.reference, 16000, 1)
        original, attack_rate = torchaudio.load(args.audio)
        original = original.mean(dim=0, keepdim=True)
        if attack_rate != 16000: original = torchaudio.functional.resample(original, attack_rate, 16000); attack_rate = 16000
    if source.shape != original.shape:
        raise ValueError(f"Reference clip and embedded audio must have identical aligned [C,T] shapes; got {tuple(source.shape)} and {tuple(original.shape)}")
    attacks = args.attacks.split(",")
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    rows=[]
    for attack in attacks:
        try:
            if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
            attack_input = original.to(device) if attack == "dac" else original
            altered, params = apply_file_attack(attack_input, attack, cfg, args.seed, attack_rate)
            decode_seconds = None; decoder_info = None
            if args.method == "Timbru":
                if device.type == "cuda": torch.cuda.synchronize(device)
                decode_start = time.perf_counter()
                with torch.no_grad():
                    feature=clap(clap_input(altered.to(device), cfg["audio"]["sample_rate"], cfg["audio"]["clap_sample_rate"], cfg["audio"]["clap_max_seconds"]), normalize=cfg["clap"]["feature_mode"] == "normalized")
                    pred=decode_bits(project(feature,key,cfg["clap"]["feature_scale"]))[0].cpu()
                if device.type == "cuda": torch.cuda.synchronize(device)
                decode_seconds = time.perf_counter()-decode_start
            else:
                from .baseline import wavmark_decode_array
                pred, decoder_info, decode_seconds = wavmark_decode_array(altered.squeeze(0), 16000, wavmark_model)
            target=torch.tensor(args.bits,dtype=torch.long)
            if attack == "crop":
                offset = int(params["start_sample"]); aligned_reference = source[..., offset:offset+altered.shape[-1]]
            else:
                offset = 0; aligned_reference = source
            quality = si_snr(aligned_reference.cpu(), altered.cpu())
            row={"run_id":args.run_id,"sample_id":args.sample_id,"method":args.method,"attack":attack,"attack_params":params,
                 **score_decode(pred,target,failure_ber=cfg["evaluation"]["ber_on_decode_failure"]),
                 "si_snr_db":quality,"alignment_offset_samples":offset,"decode_seconds":decode_seconds,
                 "cuda_peak_memory_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
                 "decoder_info":decoder_info,"clap_weights_sha256":clap.weights_sha256 if clap is not None else None,
                 "wavmark_weights_sha256":getattr(wavmark_model,"_timbru_weight_sha256",None) if args.method=="WavMark" else None}
        except Exception as exc:
            row={"run_id":args.run_id,"sample_id":args.sample_id,"method":args.method,"attack":attack,"decode_ok":False,
                 "ber":None,"exact_match":False,"execution_error":str(exc)}
        rows.append(row)
    out.write_text("".join(json.dumps(r,default=str)+"\n" for r in rows),encoding="utf-8")
    print(json.dumps(rows,indent=2,default=str))
    if any(row.get("execution_error") is not None for row in rows):
        raise SystemExit(1)

def cmd_baseline(args):
    from .audio import load_audio
    from .dataset import read_manifest_audio
    from .baseline import wavmark_encode, load_wavmark_model
    cfg=load_config(args.config); rows=read_json(args.manifest); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    device = torch.device(args.device or cfg["device"])
    if device.type == "cuda" and not torch.cuda.is_available(): raise RuntimeError("Requested CUDA device is unavailable")
    checkpoint = project_path(cfg, cfg["models"].get("wavmark_checkpoint", "models/wavmark.pkl"))
    wavmark_model = load_wavmark_model(device, checkpoint)
    for row in rows:
        if args.split and row.get("split") != args.split: continue
        if args.sample_id and row.get("sample_id") != args.sample_id: continue
        audio=read_manifest_audio(row,cfg["audio"]["sample_rate"],cfg["audio"]["channels"],cfg["audio"]["duration_seconds"])
        dst=out/f"{row['sample_id']}.wavmark.wav"
        metadata=wavmark_encode(audio,row["target_bits"],dst,wavmark_model)
        result={"sample_id":row["sample_id"],"method":"WavMark","target_bits":row["target_bits"],
                "sample_metadata":row,"wavmark_weights_sha256":metadata["wavmark_weights_sha256"],**metadata}
        atomic_json(out/f"{row['sample_id']}.wavmark.json",result); print(json.dumps(result))

def cmd_summary(args):
    from .metrics import summarize_jsonl
    summary=summarize_jsonl(args.input)
    if args.output_dir:
        import csv
        out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
        atomic_json(out/"summary.json",summary)
        with (out/"by_attack.csv").open("w",newline="",encoding="utf-8") as f:
            fields=["method","attack","rows","scored_rows","coverage_rate","mean_ber","decode_failure_count","decode_failure_rate","execution_error_count","exact_match_rate"]
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
            for method, attacks in summary["by_method_attack"].items():
                for attack, stats in attacks.items(): writer.writerow({"method":method,"attack":attack,**stats})
        with (out/"by_method.csv").open("w",newline="",encoding="utf-8") as f:
            fields=["method","rows","scored_rows","coverage_rate","execution_error_count","paired_sample_count","selected_attacks_complete","selected_attacks_mean_ber"]
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
            for method, stats in summary["by_method"].items(): writer.writerow({k:stats.get(k) for k in fields} | {"method":method})
    print(json.dumps(summary,indent=2))

def build_parser():
    p=argparse.ArgumentParser(prog="timbru",description="Timbru reproduction tools"); sub=p.add_subparsers(dest="command",required=True)
    def base(name, help):
        q=sub.add_parser(name,help=help); q.add_argument("--config",default="configs/default.yaml"); return q
    q=base("check-env","Inspect runtime and expected model files"); q.add_argument("--device"); q.add_argument("--output"); q.set_defaults(func=cmd_env)
    q=base("make-manifest","Create deterministic MUSDB18-HQ dev/eval manifest"); q.add_argument("--root"); q.add_argument("--output"); q.add_argument("--split",default="manifest"); q.add_argument("--seed",type=int); q.set_defaults(func=cmd_manifest)
    q=base("generate-key","Generate and save orthogonal CLAP key"); q.add_argument("--output"); q.add_argument("--bits",type=int); q.add_argument("--seed",type=int); q.add_argument("--device"); q.set_defaults(func=cmd_key)
    q=base("embed","Optimize and save watermarked audio"); source=q.add_mutually_exclusive_group(required=True); source.add_argument("--manifest"); source.add_argument("--input"); q.add_argument("--start-seconds",type=float,default=0.0); q.add_argument("--sample-id"); q.add_argument("--bits",nargs="+",type=int); q.add_argument("--key"); q.add_argument("--output-dir"); q.add_argument("--run-id"); q.add_argument("--device"); q.add_argument("--resume",action="store_true"); q.set_defaults(func=cmd_embed)
    q=base("decode","Independently decode one audio file"); q.add_argument("--audio",required=True); q.add_argument("--key",required=True); q.add_argument("--output"); q.add_argument("--device"); q.set_defaults(func=cmd_decode)
    q=base("baseline","Run official WavMark high-level embedding on a manifest"); q.add_argument("--manifest",required=True); q.add_argument("--output-dir",required=True); q.add_argument("--split"); q.add_argument("--sample-id"); q.add_argument("--device"); q.set_defaults(func=cmd_baseline)
    q=base("evaluate","Evaluate saved audio against deterministic attacks"); q.add_argument("--method",choices=["Timbru","WavMark"],default="Timbru"); q.add_argument("--audio",required=True); q.add_argument("--reference",required=True); q.add_argument("--key"); q.add_argument("--bits",nargs="+",type=int,required=True); q.add_argument("--attacks",default="none,noise,crop,resample,mp3,aac,dac"); q.add_argument("--sample-id",required=True); q.add_argument("--run-id",required=True); q.add_argument("--seed",type=int,default=0); q.add_argument("--output",required=True); q.add_argument("--device"); q.set_defaults(func=cmd_eval)
    q=base("summarize","Summarize one or more JSONL result files"); q.add_argument("input",nargs="+"); q.add_argument("--output-dir"); q.set_defaults(func=cmd_summary)
    return p

def main():
    args=build_parser().parse_args(); args.func(args)

if __name__ == "__main__": main()
