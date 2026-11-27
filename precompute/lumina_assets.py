"""Real-model images from Lumina-Image-2.0 (flow matching DiT, 16-channel FLUX VAE).

d18   step sweep (FlowSteps): same seed, Euler steps ∈ {1, 2, 4, 8, 16, 30}
flow  one 30-step run (FlowSteps): decode(x_t) and decode(x̂_data) at every step;
      x̂_data from consecutive latents: v = (x_{i+1} − x_i)/(σ_{i+1} − σ_i), x̂ = x_i − σ_i v
vae16 VaeCompress comparison: same photo → 16×64×64 latent (channels, ablation, PSNR)

Convention: in diffusers σ = 1 is noise, σ = 0 is data. The slides use t = 1 − σ (t = 0 noise, t = 1 data).
Requires: `sd_assets.py d9` before `vae16` (it reuses d9/input.webp and d9/meta.json).
Outputs:  slides/public/assets/lumina/ and slides/public/assets/sd/d9/flux_*
Usage:    uv run python lumina_assets.py [d18] [flow] [vae16]   (no arguments: all)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import Lumina2Pipeline
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "slides" / "public" / "assets" / "lumina"
D9 = ROOT.parent / "slides" / "public" / "assets" / "sd" / "d9"
MODEL = "Alpha-VLLM/Lumina-Image-2.0"
PROMPT = "Galata Tower in Istanbul at golden hour, seagulls in the sky, photograph, highly detailed"
DEV = "cuda"
SIZE = 1024
GUIDANCE = 4.0  # Lumina2Pipeline default


def load():
    pipe = Lumina2Pipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(DEV)


def to_pil(img, size=None):
    a = ((img.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    im = Image.fromarray(a)
    return im.resize((size, size), Image.LANCZOS) if size else im


@torch.no_grad()
def decode(pipe, lat):
    v = pipe.vae
    return v.decode((lat / v.config.scaling_factor + v.config.shift_factor).to(v.dtype)).sample[0]


def init_latents(pipe, seed):
    g = torch.Generator(DEV).manual_seed(seed)
    return torch.randn((1, 16, SIZE // 8, SIZE // 8), generator=g, device=DEV, dtype=torch.bfloat16)


def info(pipe):
    tr = pipe.transformer
    n = sum(p.numel() for p in tr.parameters())
    te = sum(p.numel() for p in pipe.text_encoder.parameters())
    c = tr.config
    lat = SIZE // 8
    meta = {
        "transformer_params": n, "text_encoder_params": te, "hidden": c.hidden_size, "layers": c.num_layers,
        "refiner_layers": c.num_refiner_layers, "heads": c.num_attention_heads, "kv_heads": c.num_kv_heads,
        "patch": c.patch_size, "latent": [16, lat, lat], "tokens": (lat // c.patch_size) ** 2,
        "vae_scaling": pipe.vae.config.scaling_factor, "vae_shift": pipe.vae.config.shift_factor,
        "scheduler_shift": pipe.scheduler.config.shift,
    }
    print("info:", meta)
    return meta


def d18(pipe):
    d = OUT / "d18"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for steps in [1, 2, 4, 8, 16, 30]:
        torch.cuda.synchronize()
        t0 = time.time()
        im = pipe(PROMPT, num_inference_steps=steps, guidance_scale=GUIDANCE, latents=init_latents(pipe, 7), height=SIZE, width=SIZE).images[0]
        torch.cuda.synchronize()
        sec = time.time() - t0
        im.resize((384, 384), Image.LANCZOS).save(d / f"steps{steps}.webp", quality=85)
        rows.append({"steps": steps, "sec": round(sec, 2)})
        print(f"  {steps:2d} steps: {sec:.1f} s")
    meta = {"prompt": PROMPT, "size": SIZE, "guidance": GUIDANCE, "runs": rows, **info(pipe)}
    (d / "meta.json").write_text(json.dumps(meta))


def flow(pipe, steps=30):
    d = OUT / "flow"
    d.mkdir(parents=True, exist_ok=True)
    lats = [init_latents(pipe, 7)]

    def cb(p, i, t, kw):
        lats.append(kw["latents"].clone())
        return {}

    im = pipe(PROMPT, num_inference_steps=steps, guidance_scale=GUIDANCE, latents=lats[0].clone(), height=SIZE, width=SIZE,
              callback_on_step_end=cb, callback_on_step_end_tensor_inputs=["latents"]).images[0]
    im.save(OUT / "galata_lumina.webp", quality=90)
    sig = pipe.scheduler.sigmas.float().cpu().numpy()  # steps+1 values, last = 0
    frames = []
    for i in range(steps):
        x, xn = lats[i].float(), lats[i + 1].float()
        v = (xn - x) / float(sig[i + 1] - sig[i])
        xhat = x - float(sig[i]) * v
        to_pil(decode(pipe, x), 256).save(d / f"xt_{i:02d}.webp", quality=82)
        to_pil(decode(pipe, xhat), 256).save(d / f"x1_{i:02d}.webp", quality=82)
        frames.append({"i": i, "sigma": round(float(sig[i]), 4), "t": round(1 - float(sig[i]), 4), "vnorm": round(v.std().item(), 4)})
    (d / "meta.json").write_text(json.dumps({"prompt": PROMPT, "steps": steps, "frames": frames}))
    print(f"flow: {steps} steps, σ: {np.round(sig[:6], 3).tolist()} …")


@torch.no_grad()
def vae16(pipe):
    v = pipe.vae
    im = Image.open(D9 / "input.webp").convert("RGB")
    x = torch.from_numpy(np.asarray(im)).permute(2, 0, 1)[None].to(DEV, v.dtype) / 127.5 - 1
    lat = (v.encode(x).latent_dist.mean - v.config.shift_factor) * v.config.scaling_factor  # 1×16×64×64
    rec = decode(pipe, lat)
    to_pil(rec).save(D9 / "flux_recon.webp", quality=90)
    mse = ((rec.float().clamp(-1, 1) - x[0].float()) ** 2).mean().item()
    psnr = float(10 * np.log10(4 / mse))
    for c in range(16):
        ch = lat[0, c].float()
        lo, hi = ch.quantile(0.01).item(), ch.quantile(0.99).item()
        Image.fromarray(((ch - lo) / (hi - lo)).clamp(0, 1).mul(255).byte().cpu().numpy()).save(D9 / f"flux_ch{c:02d}.png")
        abl = lat.clone()
        abl[0, c] = ch.mean()
        to_pil(decode(pipe, abl), 256).save(D9 / f"flux_abl{c:02d}.webp", quality=85)
    m = json.loads((D9 / "meta.json").read_text())
    m["flux"] = {"latent": [16, 64, 64], "values": 16 * 64 * 64, "psnr": round(psnr, 2)}
    (D9 / "meta.json").write_text(json.dumps(m))
    print("vae16:", m["flux"], "SD-VAE psnr:", m["psnr"])


if __name__ == "__main__":
    which = sys.argv[1:] or ["d18", "flow", "vae16"]
    pipe = load()
    for w in which:
        globals()[w](pipe)
