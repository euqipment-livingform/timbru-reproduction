import json
import math
from pathlib import Path
import torch
from .watermark import bit_metrics

def _as_channels(audio: torch.Tensor) -> torch.Tensor:
    if audio.ndim == 1: return audio.unsqueeze(0)
    if audio.ndim == 2: return audio
    if audio.ndim == 3 and audio.shape[0] == 1: return audio[0]
    raise ValueError(f"Expected [T], [C,T], or [1,C,T] audio, got {tuple(audio.shape)}")

def si_snr(reference: torch.Tensor, estimate: torch.Tensor, eps: float = 1e-8) -> float:
    ref, est = _as_channels(reference).float(), _as_channels(estimate).float()
    if ref.shape != est.shape:
        raise ValueError(f"SI-SNR requires time-aligned equal [C,T] shapes; got {tuple(ref.shape)} and {tuple(est.shape)}")
    channel_scores = []
    for ref_ch, est_ch in zip(ref, est):
        ref_ch = ref_ch - ref_ch.mean(); est_ch = est_ch - est_ch.mean()
        target = (torch.dot(est_ch, ref_ch) / (torch.dot(ref_ch, ref_ch) + eps)) * ref_ch
        noise = est_ch - target
        channel_scores.append(10 * torch.log10((target.square().sum() + eps) / (noise.square().sum() + eps)))
    return float(torch.stack(channel_scores).mean())

def score_decode(predicted: torch.Tensor | None, target: torch.Tensor, decode_ok: bool = True, failure_ber: float = 0.5) -> dict:
    if not decode_ok or predicted is None:
        return {"decode_ok": False, "ber": failure_ber, "exact_match": False, "bit_errors": None}
    return {"decode_ok": True, **bit_metrics(predicted.cpu(), target.cpu())}

def summarize_jsonl(path: str | Path | list[str | Path], required_attacks: tuple[str, ...] =
                    ("none", "noise", "crop", "resample", "mp3", "aac", "dac")) -> dict:
    paths = path if isinstance(path, list) else [path]
    lines = [line for item in paths for line in Path(item).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [json.loads(line) for line in lines]
    seen = set()
    for row in rows:
        required = ("run_id", "sample_id", "method", "attack", "decode_ok", "ber", "exact_match")
        if not isinstance(row, dict) or any(name not in row for name in required):
            raise ValueError("Result row is missing required fields")
        if any(not isinstance(row[name], str) or not row[name].strip() for name in required[:4]):
            raise ValueError("Result identifiers must be non-empty strings")
        if not isinstance(row["decode_ok"], bool) or not isinstance(row["exact_match"], bool):
            raise ValueError("decode_ok and exact_match must be booleans")
        ber = row["ber"]
        if ber is None:
            if row.get("execution_error") is None or row["decode_ok"] or row["exact_match"]:
                raise ValueError("Null BER requires an execution error and failed decoding")
        else:
            if isinstance(ber, bool) or not isinstance(ber, (int, float)) or not math.isfinite(ber) or not 0 <= ber <= 1:
                raise ValueError("BER must be a finite number between 0 and 1")
            if row.get("execution_error") is not None or row["exact_match"] != (row["decode_ok"] and ber == 0):
                raise ValueError("Result status and BER are inconsistent")
        key = (row.get("run_id"), row.get("sample_id"), row.get("method"), row.get("attack"))
        if key in seen: raise ValueError(f"Duplicate result key: {key}")
        seen.add(key)

    methods = sorted({str(row.get("method", "unknown")) for row in rows})
    by_method_attack = {}
    by_method = {}
    paired_candidates = {}
    for method in methods:
        method_rows = [r for r in rows if str(r.get("method", "unknown")) == method]
        attacks = sorted({str(r.get("attack", "unknown")) for r in method_rows} | set(required_attacks))
        attack_stats = {}
        sample_sets = []
        for attack in attacks:
            group = [r for r in method_rows if str(r.get("attack", "unknown")) == attack]
            scored = [r for r in group if isinstance(r.get("ber"), (int, float))]
            execution_errors = sum(r.get("execution_error") is not None or r.get("ber") is None for r in group)
            decode_attempts = sum(r.get("ber") is not None for r in group)
            normal_failures = sum(r.get("ber") is not None and not bool(r.get("decode_ok")) for r in group)
            ids = {(str(r.get("run_id")), str(r.get("sample_id"))) for r in scored}
            if attack in required_attacks: sample_sets.append(ids)
            attack_stats[attack] = {
                "rows": len(group), "scored_rows": len(scored), "execution_error_count": execution_errors,
                "coverage_rate": len(scored) / len(group) if group else 0.0,
                "mean_ber": sum(float(r["ber"]) for r in scored) / len(scored) if scored else None,
                "exact_match_rate": sum(bool(r.get("exact_match")) for r in scored) / len(scored) if scored else None,
                "decode_failure_count": normal_failures,
                "decode_failure_rate": normal_failures / decode_attempts if decode_attempts else None,
            }
        all_seven = bool(required_attacks) and len(sample_sets) == len(required_attacks) and all(sample_sets)
        paired_ids = set.intersection(*sample_sets) if all_seven else set()
        paired_by_attack = {}
        for attack in required_attacks:
            group = [r for r in method_rows if r.get("attack") == attack and (str(r.get("run_id")), str(r.get("sample_id"))) in paired_ids and isinstance(r.get("ber"), (int, float))]
            paired_by_attack[attack] = sum(float(r["ber"]) for r in group) / len(group) if group else None
        complete = bool(paired_ids) and all(value is not None for value in paired_by_attack.values())
        paired_candidates[method] = paired_ids if complete else set()
        all_method_rows = [r for r in method_rows if isinstance(r.get("ber"), (int, float))]
        method_summary = {
            "rows": len(method_rows), "scored_rows": len(all_method_rows),
            "execution_error_count": sum(r.get("execution_error") is not None or r.get("ber") is None for r in method_rows),
            "coverage_rate": len(all_method_rows) / len(method_rows) if method_rows else 0.0,
            "selected_attacks": list(required_attacks), "paired_sample_count": len(paired_ids),
            "paired_run_sample_ids": [list(x) for x in sorted(paired_ids)], "attack_mean_ber": paired_by_attack,
            "selected_attacks_mean_ber": sum(paired_by_attack.values()) / len(required_attacks) if complete else None,
            "selected_attacks_complete": complete,
        }
        by_method_attack[method] = attack_stats
        by_method[method] = method_summary
    if methods:
        comparison_pairs = (set.intersection(*(paired_candidates[m] for m in methods))
                            if len(methods) > 1 and all(paired_candidates[m] for m in methods)
                            else (paired_candidates[methods[0]] if len(methods) == 1 else set()))
        for method in methods:
            method_rows = [r for r in rows if str(r.get("method", "unknown")) == method]
            attack_mean_ber = {}
            for attack in required_attacks:
                selected = [r for r in method_rows if r.get("attack") == attack
                            and (str(r.get("run_id")), str(r.get("sample_id"))) in comparison_pairs
                            and isinstance(r.get("ber"), (int, float))]
                attack_mean_ber[attack] = sum(float(r["ber"]) for r in selected) / len(selected) if selected else None
            complete = bool(comparison_pairs) and all(v is not None for v in attack_mean_ber.values())
            by_method[method].update({"paired_run_sample_ids": [list(x) for x in sorted(comparison_pairs)],
                                      "paired_sample_count": len(comparison_pairs),
                                      "attack_mean_ber": attack_mean_ber,
                                      "selected_attacks_mean_ber": sum(attack_mean_ber.values()) / len(required_attacks) if complete else None,
                                      "selected_attacks_complete": complete,
                                      "comparison_coverage_shared_across_methods": len(methods) > 1})
    return {"status": "no_valid_results" if not any(isinstance(r.get("ber"), (int, float)) for r in rows) else "ok",
            "row_count": len(rows), "required_attacks": list(required_attacks),
            "by_method_attack": by_method_attack, "by_method": by_method}
