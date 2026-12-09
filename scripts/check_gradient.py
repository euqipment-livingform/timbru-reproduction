import argparse, json
import torch
from timbru.audio import load_audio, clap_input, fixed_duration_clip
from timbru.config import load_config, project_path
from timbru.models import load_models, resolve_device
from timbru.losses import MultiScaleMelLoss
from timbru.watermark import load_key, project, message_loss
from timbru.attacks import codec_roundtrip, mp3_ste

def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",default="configs/default.yaml"); p.add_argument("--audio",required=True); p.add_argument("--start-seconds",type=float,default=0.0); p.add_argument("--key",required=True); p.add_argument("--device"); p.add_argument("--attack",choices=("none", "mp3"),default="none"); a=p.parse_args()
    cfg=load_config(a.config); device=resolve_device(a.device or cfg["device"]); vae,clap=load_models(cfg,device); key,key_meta=load_key(a.key,device)
    if key_meta.get("clap_weights_sha256") and key_meta["clap_weights_sha256"] != clap.weights_sha256: raise ValueError("Key was generated with a different CLAP checkpoint")
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device); torch.cuda.synchronize(device)
    raw=load_audio(a.audio,cfg["audio"]["sample_rate"],cfg["audio"]["channels"])
    clip,clip_info=fixed_duration_clip(raw,cfg["audio"]["sample_rate"],cfg["audio"]["duration_seconds"],a.start_seconds)
    audio=clip.to(device)[None]
    latent,length=vae.encode(audio); delta=torch.nn.Parameter(torch.zeros_like(latent)); decoded=vae.decode(latent+delta,length)
    attack_metadata = {}
    attacked = decoded
    ste_gradient_ok = None
    ste_forward_ok = None
    if a.attack == "mp3":
        attacked, attack_metadata = mp3_ste(decoded, int(cfg["optimization"]["mp3_bitrate"]), int(cfg["audio"]["sample_rate"]))
        if attacked.shape != decoded.shape or attacked.device != decoded.device or attacked.dtype != decoded.dtype:
            raise RuntimeError("MP3 STE changed message-path shape, device, or dtype")
        compressed, _ = codec_roundtrip(decoded, "mp3", int(cfg["optimization"]["mp3_bitrate"]), int(cfg["audio"]["sample_rate"]))
        ste_forward_ok = bool(torch.allclose(attacked.detach(), compressed, atol=1e-6, rtol=1e-5))
        if not ste_forward_ok:
            raise RuntimeError("MP3 STE forward differs from the real codec output")
        surrogate_grad = torch.autograd.grad(attacked.sum(), decoded, retain_graph=True)[0]
        ste_gradient_ok = bool(torch.allclose(surrogate_grad, torch.ones_like(decoded), atol=1e-6, rtol=0.0))
        if not ste_gradient_ok:
            raise RuntimeError("MP3 STE did not provide the identity surrogate gradient")
    feature=clap(clap_input(attacked.squeeze(0),cfg["audio"]["sample_rate"],cfg["audio"]["clap_sample_rate"],cfg["audio"]["clap_max_seconds"]))
    bits=torch.tensor([[0,1]*8],device=device,dtype=torch.float32); lm=message_loss(project(feature,key,cfg["clap"]["feature_scale"]),bits,cfg["loss"]["message_margin"])
    lp=MultiScaleMelLoss().to(device)(decoded,audio)
    lm.backward(retain_graph=True)
    if delta.grad is None: raise RuntimeError("Message loss is disconnected from the residual")
    grad_m=delta.grad.detach().clone()
    delta.grad=None
    lp.backward()
    if delta.grad is None: raise RuntimeError("Perceptual loss is disconnected from the residual")
    grad_p=delta.grad.detach().clone()
    result={"latent_shape":list(latent.shape),"decoded_shape":list(decoded.shape),"feature_shape":list(feature.shape),
            "message_loss":float(lm.item()),"perceptual_loss":float(lp.item()),"message_grad_norm":float(grad_m.norm().item()),
            "perceptual_grad_norm":float(grad_p.norm().item()),"clip_info":clip_info,"message_grad_finite":bool(torch.isfinite(grad_m).all()),
            "attack":a.attack,"attack_metadata":attack_metadata,"ste_identity_gradient_ok":ste_gradient_ok,
            "ste_forward_matches_codec":ste_forward_ok,
            "message_grad_nonzero":bool(grad_m.norm().item() > 0),
            "perceptual_grad_finite":bool(torch.isfinite(grad_p).all()),"model_parameters_frozen":all(not x.requires_grad for x in list(vae.model.parameters())+list(clap.model.parameters())),
            "vae_weights_sha256":vae.weights_sha256,"clap_weights_sha256":clap.weights_sha256,
            "cuda_peak_memory_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
            "gpu_name":torch.cuda.get_device_name(device) if device.type=="cuda" else None}
    print(json.dumps(result,indent=2));
    if not result["message_grad_finite"] or not result["perceptual_grad_finite"] or not result["model_parameters_frozen"] or not result["message_grad_nonzero"]:
        raise SystemExit(2)
if __name__=="__main__": main()
