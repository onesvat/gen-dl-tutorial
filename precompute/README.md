# precompute/

Python scripts that produce everything in `slides/public/assets/` that the browser cannot compute on its own:
the pretrained toy networks (exported as JSON / raw float32) and the images and video from real open-weight
models. The slides only read these files; you do not need to run anything here to view or present the deck.
See also the high-level guide in [../docs/repository/precompute.md](../docs/repository/precompute.md).

## Setup

Requirements: Python 3.12 (pinned in `.python-version`), [uv](https://docs.astral.sh/uv/), and for the real-model
scripts an NVIDIA GPU. The assets in this repository were made on one RTX 3090 (24 GB); measured costs are in
[Hardware requirements](#hardware-requirements).

```bash
cd precompute
uv sync                     # creates .venv from uv.lock (PyTorch, diffusers, transformers, …)
uv run python prefetch.py   # optional: download the three real models up front (~53 GB)
```

`uv.lock` pins PyTorch 2.14.1 built for **CUDA 13.0**, which needs an NVIDIA driver ≥ 580. With an older
driver, `torch.cuda.is_available()` is false: the three toy scripts then fall back to the CPU, the real-model
scripts stop. Install a PyTorch wheel that matches your driver in that case (see pytorch.org), keeping the
other locked packages.

The real-model scripts download weights from the Hugging Face Hub on first use (none of the three models is
gated). `prefetch.py` fetches exactly the files the pipelines load and reports the size on disk; on 26 November
2026 that was 2.7 GB for SD 1.5 (fp16 variant), 21.3 GB for Lumina-Image-2.0 and 28.9 GB for Wan 2.1 (mostly
its fp32 UMT5 text encoder), 52.9 GB in `~/.cache/huggingface` in total.

## Scripts and run order

Every script writes straight into `../slides/public/assets/`, overwriting what is there. Run them in this order;
the arrows are hard dependencies.

| # | Command | Writes | Used by | Notes |
|---|---|---|---|---|
| 1 | `uv run python vae_mnist.py` | `vae/decoder.bin`, `vae/decoder.json`, `vae/latents.json` | `VaeLatentDemo` | Downloads MNIST to `precompute/data/`. 60 epochs, 2D latent. |
| 2 | `uv run python ddpm_2d.py` | `ddpm/<dataset>.json`, `ddpm/cfg.json`, `ddpm_2d_report.json` | `DdpmSampler`, `CfgDemo`, `FmCompare` | 5 unconditional ε-nets + 1 class-conditional (CFG) net, 40k iterations each. |
| 3 | `uv run python fm_2d.py` | `fm/<dataset>.json`, `fm_2d_report.json` | `FmCompare` | **Needs step 2** (DDIM baseline). 5 velocity nets. |
| 4 | `uv run python sd_assets.py` | `sd/d7 … d11`, `sd/galata_sd15.png` | `DenoiseStrip`, `CfgGrid`, `VaeCompress`, `LdmArch`, `PatchifyDemo`, `ForwardDiffusion` | Stable Diffusion 1.5, fp16. Sub-tasks: `d7 d8 d9 d10 d11`. |
| 5 | `uv run python lumina_assets.py` | `lumina/d18`, `lumina/flow`, `lumina/galata_lumina.webp`, `sd/d9/flux_*` | `FlowSteps`, `VaeCompress` | Lumina-Image-2.0 (2.6B DiT), bf16, 1024². **`vae16` needs `sd_assets.py d9`.** |
| 6 | `uv run python wan_clip.py` | `wan/clip.mp4`, `wan/clip.webm`, `wan/poster.webp`, `wan/f*.webp`, `wan/meta.json` | `VideoTokens` | Wan 2.1 T2V 1.3B, 81 frames at 480×832, 40 steps. Needs `ffmpeg` with libx264 and libvpx-vp9. |

The real-model scripts accept sub-task names, e.g. `uv run python sd_assets.py d8` or
`uv run python lumina_assets.py d18 flow`. Without arguments they run everything.

`wan_clip.py` checks free VRAM: above 14 GB it keeps the transformer on the GPU; otherwise it falls back to
diffusers block-level group offload, which runs with a few GB free but is much slower (not measured).

## Hardware requirements

Measured with `measure.py` on one RTX 3090 (24 GB), driver 580.196.07, PyTorch 2.14.1 + CUDA 13.0,
26–27 November 2026, weights already in the cache. Raw records: [`measurements/`](measurements/).

The two VRAM columns measure different things. *PyTorch reserved* is the peak held by PyTorch's allocator
(`torch.cuda.max_memory_reserved`); this is what has to fit. *Device* is the peak whole-GPU usage sampled every
0.2 s, minus what other processes used before the script started (about 3 GB here, recorded as
`used_by_others_at_start_gb`). It adds the CUDA context and non-PyTorch allocations but can miss short peaks,
so it is sometimes lower than the reserved value. Plan for the larger of the two plus ~0.5 GB.

| Script | Wall time | Peak VRAM (PyTorch reserved) | Peak VRAM (device, whole process) | Peak host RAM | Download |
|---|---|---|---|---|---|
| `vae_mnist.py` | 30 s | 0.4 GB | 0.6 GB | 1.3 GB | MNIST, 64 MB on disk |
| `ddpm_2d.py` | 5.2 min | < 0.1 GB | 0.3 GB | 1.2 GB | — |
| `fm_2d.py` | 4.4 min | < 0.1 GB | 0.2 GB | 1.3 GB | — |
| `sd_assets.py` | 45 s | 4.8 GB | 4.3 GB | 2.4 GB | 2.7 GB |
| `lumina_assets.py` | 2.2 min | 14.8 GB | 16.4 GB | 20.6 GB | 21.3 GB |
| `wan_clip.py` | 8.2 min | 5.4 GB | 5.6 GB | 31.5 GB | 28.9 GB |

What this means in practice:

- **The toy scripts** (`vae_mnist`, `ddpm_2d`, `fm_2d`) need almost no GPU memory and also run on the CPU
  (they pick CUDA if available). `vae_mnist.py` on the CPU of the same machine took 62 s and reached a test −ELBO
  of 139.8 vs 138.4 on the GPU (the last `epoch 60` line the script prints); the weights differ because the CPU and CUDA random streams differ, so the
  exported files are not identical. `ddpm_2d.py` and `fm_2d.py` were not tried on the CPU.
- **`sd_assets.py`** peaks at 4.8 GB, so an 8 GB GPU should be enough (not tried).
- **`lumina_assets.py`** peaks at 16.4 GB of VRAM and ~21 GB of host RAM: in practice a 24 GB GPU. A 16 GB card
  would need CPU offload, which the script does not do.
- **`wan_clip.py`** uses little VRAM but needs **~32 GB of host RAM**: the fp32 UMT5 text encoder runs on the CPU.
  The script only takes the fast all-on-GPU path when more than 14 GB are free at start (see above), although the
  measured peak on that path was 5.6 GB; the threshold is conservative and could be lowered.
- Disk: ~53 GB of model weights in `~/.cache/huggingface`, plus ~10 MB of outputs.

## What each script does

**`vae_mnist.py`** — MLP VAE (784 → 512 → 256 → z∈ℝ², and back), Bernoulli likelihood, Adam + cosine LR.
Exports only the decoder (float32, row order `W0 b0 W1 b1 W2 b2`, `W` stored in×out) and the latent means of
3000 test images. It prints a reference decode at z = (0, 0) so you can check `slides/lib/vaeDecoder.ts`.

**`ddpm_2d.py`** — ε-prediction DDPM on 2D toy data (`gauss8`, `moons`, `spiral`, `smiley`, `checker`),
T = 1000, linear β 1e-4 → 0.02. Network: input `[x, y, sin(f·t/T), cos(f·t/T)]` with 8 log-spaced frequencies
→ 3 × 64 SiLU → 2. EMA (decay 0.999) of the weights is exported. The CFG model adds a 3-class one-hot input and
drops the label with p = 0.15. The report gives the sliced Wasserstein-1 distance to fresh data for DDPM with
1000/100/20/10/5 steps and DDIM with 10 steps (`floor` = distance between two real samples).

**`fm_2d.py`** — conditional flow matching with the straight path `x_t = (1−t)x0 + t·x1`, target `x1 − x0`,
same network shape as the DDPM nets. The report compares Euler (FM) and DDIM (diffusion) from the same noise
at 1–50 steps: precision (fraction of samples within the 95th-percentile nearest-neighbour radius of real data),
path straightness (|end − start| / path length, 200 steps) and the median distance between the two endpoints.

**`sd_assets.py`** — a hand-written CFG + DDIM loop on SD 1.5 so that every intermediate `x_t` and `x̂₀` can be
decoded (`d7`); a w ∈ {0, 1, 3, 7.5, 15} grid for two seeds (`d8`); VAE encode/decode of the Galata photo with
per-channel images and channel ablations (`d9`); cross-attention probabilities averaged over the 16² and 32²
layers and all 50 steps, one map per prompt token (`d10`); the 4×32×32 latent of a 256² crop (`d11`).

**`lumina_assets.py`** — the same seed with 1, 2, 4, 8, 16, 30 Euler steps (`d18`); one 30-step run with
decoded `x_t` and the model's data estimate `x̂ = x_t − σ·v`, where v is recovered from consecutive latents
(`flow`); the FLUX VAE (16 channels) on the same photo as `d9` for the 4- vs 16-channel comparison (`vae16`).
diffusers uses σ = 1 for noise; the slides use t = 1 − σ.

**`wan_clip.py`** — text-to-video with Wan 2.1 T2V 1.3B. It records the latent shape the transformer actually
receives and checks it against the formula in the `VideoTokens` calculator
(frames' = 1 + (F − 1)/4, space /8, patch (1, 2, 2)); both give 32 760 tokens for 81 × 480 × 832.

## Reproducibility

All scripts fix their seeds (`torch.manual_seed(0)`, `numpy.random.default_rng(…)`, explicit generators for
sampling).

**Tested.** On 26–27 November 2026 all six scripts were run again from a fresh copy of this directory (new
`.venv` from `uv.lock`, empty output folders) on the machine that made the committed assets, and the results were
compared with `verify.py`:

- toy scripts: all 14 exported files and both reports identical, byte for byte;
- real-model scripts: 255 of 258 files identical, byte for byte. The other three differ only in non-content
  fields: the `sec`/`seconds` timings stored in `lumina/d18/meta.json` and `wan/meta.json`, and the container of
  `wan/clip.webm` (its decoded frames have identical MD5 checksums).

**On other hardware.** cuDNN/cuBLAS kernels are not guaranteed to be bit-identical across GPU models, drivers or
library versions, so expect numerically close rather than identical results. To check your run against the
committed files:

```bash
git clone https://github.com/onesvat/gen-dl-tutorial.git /tmp/repro   # a second copy: the scripts overwrite its assets
cd /tmp/repro/precompute && uv sync
uv run python measure.py vae_mnist.py          # runs the script and records time and memory in measurements/
# … the other scripts, in the order above …
cd <this repository>/precompute
uv run python verify.py /tmp/repro/slides/public/assets           # PSNR per image, max |Δ| per JSON/weights file
uv run python verify.py /tmp/repro/slides/public/assets vae ddpm fm   # or only some folders
```

Other notes:

- `uv.lock` pins every Python dependency. The model revisions are not pinned; if a Hub repository changes,
  outputs can change.
- Prompts, seeds, step counts and guidance scales are stored next to the outputs in each `meta.json`.

## Model licenses

| Model | Hub id | License |
|---|---|---|
| Stable Diffusion 1.5 | `stable-diffusion-v1-5/stable-diffusion-v1-5` | CreativeML OpenRAIL-M |
| Lumina-Image-2.0 | `Alpha-VLLM/Lumina-Image-2.0` | Apache-2.0. Its components: the FLUX.1 VAE (`black-forest-labs/FLUX.1-dev` in `vae/config.json`; BFL releases the autoencoder weights under Apache-2.0) and the Gemma 2 2B text encoder (`google/gemma-2-2b`, Gemma Terms of Use) |
| Wan 2.1 T2V 1.3B | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | Apache-2.0 |

Generated images and video stay subject to these licenses; see [../LICENSE-CONTENT.md](../LICENSE-CONTENT.md).
