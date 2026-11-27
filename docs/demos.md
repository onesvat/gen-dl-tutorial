# Demo map

Every interactive element in the deck: which slide shows it, which component renders it, what browser code it
uses, which precomputed assets it loads, and which script makes those assets. Slide numbers follow the order in
`slides/slides.md` (open `http://localhost:3030/<n>`). Slide titles are in Turkish. The English deck `slides/slides.en.md`
has the same slides in the same order (`just dev-en`, `http://localhost:3031/<n>`), so the numbers below apply to both;
the demo components are shared and switch their UI language by deck (`slides/lib/i18n.ts`).

**Kind:** *live* = trained in the browser · *pretrained* = weights from `precompute/` · *real model* = images or
video from an open-weight model · *analytic* = closed-form maths, no network · *static* = diagram.

## Main talk

| # | Topic | Component | Kind | Browser code (`slides/lib/`) | Assets (`slides/public/assets/`) | Produced by (`precompute/`) |
|---|---|---|---|---|---|---|
| 5 | Common framework: noise → data | `DistributionMorph` | analytic | `datasets`, `plot` | — | — |
| 7 | GAN training instability, mode coverage | `GanDemo` | live | `gan`, `gan.worker` (→ `nn`), `datasets`, `plot` | — | — |
| 9 | VAE latent space explorer (MNIST) | `VaeLatentDemo` | pretrained | `vaeDecoder`, `rng`, `plot` | `vae/` | `vae_mnist.py` |
| 12 | Forward diffusion on an image and a 1D density | `ForwardDiffusion` | analytic | `schedules`, `rng`, `plot` | `foto.jpg`, `sd/galata_sd15.png` | `sd_assets.py d7` (fallback image) |
| 15 | DDPM / DDIM sampling, quality vs. steps | `DdpmSampler` | pretrained | `ddpm`, `ddpmPool` (→ `ddpm.worker`), `datasets`, `gan` (mode coverage), `plot` | `ddpm/<dataset>.json` | `ddpm_2d.py` |
| 16 | Real denoising trajectory: x_t and x̂₀ | `DenoiseStrip` | real model | — | `sd/d7/` | `sd_assets.py d7` |
| 18 | CFG scale sweep, same noise | `CfgGrid` | real model | — | `sd/d8/` | `sd_assets.py d8` |
| 21 | VAE compression, channel ablation, SD-VAE vs FLUX-VAE | `VaeCompress` | real model | — | `sd/d9/` | `sd_assets.py d9`, `lumina_assets.py vae16` |
| 22 | Patchify and DiT token cost | `PatchifyDemo` | analytic + real latent | `plot` | `sd/d11/` | `sd_assets.py d11` |
| 23 | DiT block (adaLN-Zero) | `DitBlockDiagram` | static | — | — | — |
| 27 | DDIM vs flow matching from the same noise; train v_θ live | `FmCompare` | pretrained + live | `ddpm`, `fm`, `fm.worker`, `schedules`, `datasets`, `plot` | `ddpm/`, `fm/` | `ddpm_2d.py`, `fm_2d.py` |
| 29 | Modern text-to-image pipeline (clickable) | `PipelineNav` | navigation | — | — | — |
| 29 | Flow matching on a real model: step sweep, x_t vs x̂₁ | `FlowSteps` | real model | — | `lumina/` | `lumina_assets.py d18 flow` |
| 31 | Video token calculator + Wan 2.1 clip | `VideoTokens` | analytic + real model | — | `wan/` | `wan_clip.py` |

## Appendix (Q&A demos)

| # | Topic | Component | Kind | Browser code | Assets | Produced by |
|---|---|---|---|---|---|---|
| 36 | Reparameterisation z = μ + σ·ε | `ReparamDemo` | analytic | `plot` | — | — |
| 37 | Single-pixel error gain √(1−ᾱ)/√ᾱ | `PixelCalc` | analytic | `schedules`, `plot` | — | — |
| 38 | 2D classifier-free guidance: fidelity vs diversity | `CfgDemo` | pretrained | `ddpm`, `ddpmPool`, `datasets`, `plot` | `ddpm/cfg.json` | `ddpm_2d.py` |
| 39 | Latent diffusion data flow + cross-attention maps | `LdmArch` | real model | — | `sd/d10/` | `sd_assets.py d10` |
| 40 | adaLN-Zero modulation on a toy token | `AdaLNDemo` | analytic | `rng` | — | — |
| 41 | DiT scaling: Gflops vs FID | `DitScaling` | static (paper data) | — | — | Peebles & Xie 2023, Table 4 |
| 42 | Euler on one pair: straight path vs circular arc | `PairEuler` | analytic | — | — | — |
| 43 | Crossing pairs and reflow in 1D | `FlowReflow` | live | `nn`, `fm`, `rng`, `plot` | — | — |

Every component with UI text also imports `i18n` (not listed).

## Helpers used across slides

| Component | Purpose |
|---|---|
| `Derivation` | The `∑` button: a step-by-step derivation panel; arrow keys advance the derivation while it is open. |
| `FlowRow` | A row of boxes and arrows for data-flow diagrams (`kind`: noise / data / net / op). |
| `global-top.vue` | "Return" buttons after jumping from the pipeline overview or into the appendix. |
| `lib/i18n.ts` | `t(tr, en)` picks the string for the running deck; `fmtInt` formats integers per language. |

## Keeping browser and Python in sync

The pretrained 2D networks are plain MLPs exported as JSON (`sizes`, `W`, `b`). The input encoding
`[x, y, sin(f·t_n), cos(f·t_n)]` with `f_k = exp(linspace(0, ln 200, 8))`, the linear β schedule and the datasets
are defined twice, in `precompute/ddpm_2d.py` / `fm_2d.py` and in `slides/lib/ddpm.ts`, `fm.ts`, `schedules.ts`,
`datasets.ts`. Change both sides together, then regenerate the assets.
