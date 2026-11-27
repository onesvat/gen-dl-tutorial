"""A short clip from a small video model (Wan 2.1 T2V 1.3B, Apache-2.0, not gated) for VideoTokens.

Also checks the calculator formula in VideoTokens against the real model:
  latent frames = 1 + (F − 1)/4,  latent space = H/8 × W/8,  16 channels,  patch (1, 2, 2) → token count.

Requires: ffmpeg with libx264 and libvpx-vp9 on PATH.
Outputs:  slides/public/assets/wan/{clip.mp4, clip.webm, poster.webp, f*.webp, meta.json}
Usage:    uv run python wan_clip.py [frames=81]
          (everything on the GPU if > 14 GB VRAM is free; otherwise block-level group offload)
"""

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanPipeline
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "slides" / "public" / "assets" / "wan"
MODEL = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
PROMPT = ("Seagulls flying around the Galata Tower in Istanbul at golden hour, slow cinematic drone shot "
          "orbiting the tower, warm sunlight, the Bosphorus in the background, highly detailed")
NEG = "blurry, low quality, distorted, static, text, watermark, worst quality, deformed"
H, W, F, STEPS, CFG, SEED = 480, 832, 81, 40, 5.0, 7


def main():
    # Also works when the GPU is shared with other jobs: the text encoder and VAE stay on the CPU
    # and transformer blocks are moved to the GPU one at a time (group offload).
    import sys
    nf = int(sys.argv[1]) if len(sys.argv) > 1 else F
    OUT.mkdir(parents=True, exist_ok=True)
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(MODEL, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler.config.flow_shift = 3.0  # recommended for 480p
    t0 = time.time()
    with torch.no_grad():
        pe, ne = pipe.encode_prompt(prompt=PROMPT, negative_prompt=NEG, do_classifier_free_guidance=True, device="cpu")
    print(f"text encoder (CPU): {time.time() - t0:.0f} s", flush=True)
    pipe.text_encoder = None
    torch.cuda.empty_cache()
    free_gb = torch.cuda.mem_get_info()[0] / 2**30
    full_gpu = free_gb > 14
    if full_gpu:  # GPU free: keep everything on it (fast)
        pipe.transformer.to("cuda")
    else:  # move block by block (diffusers group offload): one block + activations on the GPU at a time
        pipe.transformer.enable_group_offload(onload_device=torch.device("cuda"), offload_device=torch.device("cpu"),
                                              offload_type="block_level", num_blocks_per_group=1, use_stream=True)
    print(f"free VRAM {free_gb:.1f} GB → {'full GPU' if full_gpu else 'group offload'}", flush=True)

    shapes = {}
    tr = pipe.transformer
    def grab(m, a, kw):
        shapes.setdefault("latent", list((kw["hidden_states"] if "hidden_states" in kw else a[0]).shape))
    h = tr.register_forward_pre_hook(grab, with_kwargs=True)
    t1 = time.time()
    pipe.vae = None  # execution device = the transformer's device (cuda); the VAE is handled separately
    zlat = pipe(prompt_embeds=pe.to("cuda", torch.bfloat16), negative_prompt_embeds=ne.to("cuda", torch.bfloat16),
               height=H, width=W, num_frames=nf, num_inference_steps=STEPS, guidance_scale=CFG,
               generator=torch.Generator("cpu").manual_seed(SEED), output_type="latent").frames
    dt = time.time() - t1
    h.remove()
    print(f"denoising (GPU): {dt:.0f} s, latent {list(zlat.shape)}", flush=True)
    dev = "cuda" if full_gpu else "cpu"
    if full_gpu:
        pipe.transformer.to("cpu")
        vae.to("cuda")
        vae.enable_tiling()
    torch.cuda.empty_cache()
    # decode (fp32): same scaling as diffusers' WanPipeline
    with torch.no_grad():
        z = zlat.to(dev, torch.float32)
        mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, -1, 1, 1, 1)
        std = 1.0 / torch.tensor(vae.config.latents_std, device=dev).view(1, -1, 1, 1, 1)
        z = z / std + mean
        t2 = time.time()
        video = vae.decode(z, return_dict=False)[0].float().cpu()
        print(f"VAE decode ({dev}): {time.time() - t2:.0f} s", flush=True)
    frames = ((video[0].permute(1, 2, 3, 0).clamp(-1, 1) + 1) / 2).numpy()  # (F, H, W, 3) ∈ [0, 1]
    frames = (np.clip(frames, 0, 1) * 255).astype(np.uint8)  # (F, H, W, 3)

    raw = OUT / "frames.raw"
    raw.write_bytes(frames.tobytes())
    base = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "16", "-i", str(raw)]
    subprocess.run(base + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(OUT / "clip.mp4")], check=True)
    subprocess.run(base + ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "32", str(OUT / "clip.webm")], check=True)
    raw.unlink()
    Image.fromarray(frames[0]).save(OUT / "poster.webp", quality=85)
    for k in np.linspace(0, len(frames) - 1, 5).astype(int):
        Image.fromarray(frames[k]).resize((W // 2, H // 2), Image.LANCZOS).save(OUT / f"f{k:02d}.webp", quality=85)

    lat = shapes["latent"]  # (B, C, T', H', W')
    p = tr.config.patch_size
    tokens = (lat[2] // p[0]) * (lat[3] // p[1]) * (lat[4] // p[2])
    meta = {
        "model": MODEL, "prompt": PROMPT, "size": [H, W], "frames": nf, "fps": 16, "steps": STEPS, "cfg": CFG, "seed": SEED,
        "seconds": round(dt, 1), "seconds_note": "denoising only (GPU)", "mode": "full GPU" if full_gpu else "group offload", "latent_shape": lat, "patch": list(p), "tokens": tokens,
        "formula_tokens": (1 + (nf - 1) // 4) * (H // 16) * (W // 16),
        "transformer_params": sum(x.numel() for x in tr.parameters()),
        "layers": tr.config.num_layers, "heads": tr.config.num_attention_heads, "head_dim": tr.config.attention_head_dim,
        "gpu": torch.cuda.get_device_name(0), "latent_out": list(zlat.shape),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
