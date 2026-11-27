"""Real-model images from Stable Diffusion 1.5.

d7   denoising strip (DenoiseStrip): DDIM 50 steps, decode(x_t) and decode(x̂₀) at every step
d8   CFG grid (CfgGrid): same seed, w ∈ {0, 1, 3, 7.5, 15}, two seeds
d9   compression (VaeCompress): photo → VAE encoder → 4×64×64 latent (per channel) → decoder, PSNR
d10  cross-attention maps (LdmArch): attention map of every prompt token during the d7 run
d11  DiT input (PatchifyDemo): 4×32×32 latent of a 256×256 image (false-colour PNG)

Outputs: slides/public/assets/sd/
Usage:   uv run python sd_assets.py [d7] [d8] [d9] [d10] [d11]   (no arguments: all)
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "slides" / "public" / "assets" / "sd"
PHOTO = ROOT.parent / "slides" / "public" / "assets" / "foto.jpg"
MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
PROMPT = "Galata Tower in Istanbul at golden hour, seagulls in the sky, photograph, highly detailed"
DEV = "cuda"


def load():
    pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float16, variant="fp16", safety_checker=None)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(DEV)


def to_pil(img: torch.Tensor, size: int | None = None) -> Image.Image:
    a = ((img.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    im = Image.fromarray(a)
    return im.resize((size, size), Image.LANCZOS) if size else im


@torch.no_grad()
def decode(pipe, lat):
    return pipe.vae.decode(lat / pipe.vae.config.scaling_factor).sample[0]


@torch.no_grad()
def embed(pipe, prompt):
    ids = pipe.tokenizer(prompt, padding="max_length", max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids
    return pipe.text_encoder(ids.to(DEV))[0]


@torch.no_grad()
def denoise(pipe, seed, w, steps=50, on_step=None):
    """Hand-written CFG + DDIM loop; on_step(i, t, x_t, x̂₀) is called at every step."""
    cond, unc = embed(pipe, PROMPT), embed(pipe, "")
    g = torch.Generator(DEV).manual_seed(seed)
    lat = torch.randn((1, 4, 64, 64), generator=g, device=DEV, dtype=torch.float16)
    sch = pipe.scheduler
    sch.set_timesteps(steps)
    for i, t in enumerate(sch.timesteps):
        e = pipe.unet(torch.cat([lat, lat]), t, encoder_hidden_states=torch.cat([unc, cond])).sample
        eu, ec = e.chunk(2)
        eps = eu + w * (ec - eu)  # ε̃ = ε_∅ + w(ε_c − ε_∅)
        out = sch.step(eps, t, lat)
        if on_step:
            on_step(i, int(t), lat, out.pred_original_sample)
        lat = out.prev_sample
    return lat


def d7(pipe):
    d = OUT / "d7"
    d.mkdir(parents=True, exist_ok=True)
    ab = pipe.scheduler.alphas_cumprod
    meta = []

    def on_step(i, t, xt, x0):
        to_pil(decode(pipe, xt), 256).save(d / f"xt_{i:02d}.webp", quality=82)
        to_pil(decode(pipe, x0), 256).save(d / f"x0_{i:02d}.webp", quality=82)
        meta.append({"i": i, "t": t, "sigma": round(float((1 - ab[t]).sqrt()), 4)})

    lat = denoise(pipe, seed=7, w=7.5, on_step=on_step)
    to_pil(decode(pipe, lat)).save(d / "final.webp", quality=90)
    to_pil(decode(pipe, lat)).save(OUT / "galata_sd15.png")
    (d / "meta.json").write_text(json.dumps({"prompt": PROMPT, "w": 7.5, "steps": 50, "scheduler": "DDIM", "frames": meta}))
    print(f"d7: {len(meta)} steps, {sum(f.stat().st_size for f in d.iterdir()) // 1024} KB")


def d8(pipe):
    d = OUT / "d8"
    d.mkdir(parents=True, exist_ok=True)
    ws, seeds = [0, 1, 3, 7.5, 15], [7, 21]
    for s in seeds:
        for w in ws:
            to_pil(decode(pipe, denoise(pipe, s, w)), 320).save(d / f"s{s}_w{w}.webp", quality=85)
    (d / "meta.json").write_text(json.dumps({"prompt": PROMPT, "ws": ws, "seeds": seeds, "steps": 50, "scheduler": "DDIM"}))
    print(f"d8: {len(ws) * len(seeds)} images")


@torch.no_grad()
def d9(pipe):
    d = OUT / "d9"
    d.mkdir(parents=True, exist_ok=True)
    src = PHOTO if PHOTO.exists() else OUT / "galata_sd15.png"
    im = Image.open(src).convert("RGB")
    s = min(im.size)
    im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2)).resize((512, 512), Image.LANCZOS)
    im.save(d / "input.webp", quality=90)
    x = torch.from_numpy(np.asarray(im)).permute(2, 0, 1)[None].to(DEV, torch.float16) / 127.5 - 1
    lat = pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor  # 1×4×64×64
    rec = decode(pipe, lat)
    to_pil(rec).save(d / "recon.webp", quality=90)
    mse = ((rec.float().clamp(-1, 1) - x[0].float()) ** 2).mean().item()
    psnr = 10 * np.log10(4 / mse)  # peak-to-peak = 2 on [-1, 1]
    stats = []
    for c in range(4):
        ch = lat[0, c].float()
        lo, hi = ch.quantile(0.01).item(), ch.quantile(0.99).item()
        a = ((ch - lo) / (hi - lo)).clamp(0, 1).mul(255).byte().cpu().numpy()
        Image.fromarray(a).save(d / f"ch{c}.png")
        stats.append({"mean": round(ch.mean().item(), 3), "std": round(ch.std().item(), 3)})
        # Channel ablation: fix channel c to its mean → what does the decoder lose?
        abl = lat.clone()
        abl[0, c] = ch.mean()
        to_pil(decode(pipe, abl), 256).save(d / f"abl{c}.webp", quality=85)
    meta = {"source": src.name, "pixels": 512 * 512 * 3, "latent": [4, 64, 64], "values": 4 * 64 * 64, "psnr": round(float(psnr), 2), "channels": stats}
    (d / "meta.json").write_text(json.dumps(meta))
    print("d9:", meta)


class StoreAttn:
    """Same as diffusers' AttnProcessor, but stores the cross-attention probabilities (conditional branch)."""

    def __init__(self, store):
        self.store = store

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, **kw):
        cross = encoder_hidden_states is not None
        q = attn.head_to_batch_dim(attn.to_q(hidden_states))
        ctx = encoder_hidden_states if cross else hidden_states
        k, v = attn.head_to_batch_dim(attn.to_k(ctx)), attn.head_to_batch_dim(attn.to_v(ctx))
        probs = attn.get_attention_scores(q, k, None)  # (2·heads, HW, 77)
        if cross:
            hw = probs.shape[1]
            r = int(hw ** 0.5)
            if r in (16, 32):  # informative resolutions; conditional branch = second half
                h = attn.heads
                m = probs[h:].mean(0).float().T.reshape(-1, 1, r, r)  # (77, 1, r, r)
                m = torch.nn.functional.interpolate(m, size=64, mode="bilinear", align_corners=False)
                self.store.append(m[:, 0])
        out = attn.batch_to_head_dim(torch.bmm(probs, v))
        return attn.to_out[1](attn.to_out[0](out))


@torch.no_grad()
def d10(pipe):
    d = OUT / "d10"
    d.mkdir(parents=True, exist_ok=True)
    store = []
    pipe.unet.set_attn_processor(StoreAttn(store))
    lat = denoise(pipe, seed=7, w=7.5)
    pipe.unet.set_attn_processor(__import__("diffusers").models.attention_processor.AttnProcessor2_0())
    to_pil(decode(pipe, lat), 384).save(d / "image.webp", quality=88)
    maps = torch.stack(store).mean(0)  # (77, 64, 64)
    ids = pipe.tokenizer(PROMPT).input_ids  # [SOT, ..., EOT]
    toks = []
    for j, tid in enumerate(ids[1:-1], start=1):
        word = pipe.tokenizer.decode([tid]).strip()
        m = maps[j]
        m = (m - m.min()) / (m.max() - m.min() + 1e-8)
        Image.fromarray(m.mul(255).byte().cpu().numpy()).save(d / f"tok{j:02d}.png")
        toks.append({"i": j, "word": word, "mass": round(float(maps[j].mean()), 5)})
    (d / "meta.json").write_text(json.dumps({"prompt": PROMPT, "tokens": toks, "layers": len(store) // 50, "steps": 50,
                                            "shapes": {"Q": "HW × d (d=320…1280)", "K,V": "77 × 768 (CLIP)"}}))
    print("d10:", [t["word"] for t in toks], f"{len(store)} maps (layers×steps)")


@torch.no_grad()
def d11(pipe):
    d = OUT / "d11"
    d.mkdir(parents=True, exist_ok=True)
    src = PHOTO if PHOTO.exists() else OUT / "galata_sd15.png"
    im = Image.open(src).convert("RGB")
    s = min(im.size)
    im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2)).resize((256, 256), Image.LANCZOS)
    im.save(d / "input.webp", quality=88)
    x = torch.from_numpy(np.asarray(im)).permute(2, 0, 1)[None].to(DEV, torch.float16) / 127.5 - 1
    lat = pipe.vae.encode(x).latent_dist.mean[0].float()  # 4×32×32
    rgb = []
    for c in range(3):
        ch = lat[c]
        lo, hi = ch.quantile(0.01), ch.quantile(0.99)
        rgb.append(((ch - lo) / (hi - lo)).clamp(0, 1))
    Image.fromarray(torch.stack(rgb, -1).mul(255).byte().cpu().numpy()).save(d / "latent_rgb.png")
    print("d11: latent", list(lat.shape))


if __name__ == "__main__":
    which = sys.argv[1:] or ["d7", "d8", "d9", "d10", "d11"]
    pipe = load()
    for w in which:
        globals()[w](pipe)
