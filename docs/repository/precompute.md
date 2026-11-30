# Precomputed assets

`precompute/README.md` is the reference for commands, measured time and memory, and licences. This page explains how the
scripts work and how they relate to the browser.

## Order and dependencies

```text
vae_mnist.py ─────────────────────────────► assets/vae
ddpm_2d.py ───────────────────────────────► assets/ddpm
      └─► fm_2d.py (loads the ε-networks) ─► assets/fm
sd_assets.py ─────────────────────────────► assets/sd
      └─► lumina_assets.py vae16 (reuses d9) ► assets/lumina, assets/sd/d9/flux_*
wan_clip.py ──────────────────────────────► assets/wan
```

You need none of them to view, present or edit the slides: the generated files are committed.

## The toy networks

`ddpm_2d.py` and `fm_2d.py` train the same architecture: 18 inputs, three hidden layers of 64 SiLU units, 2 outputs. That is
$18\cdot64+64+2(64\cdot64+64)+64\cdot2+2=9\,666$ parameters. Both use 40 000 iterations, batch size 4096, Adam with a
one-cycle schedule with peak rate $2\cdot10^{-3}$, and an exponential moving average with decay 0.999, which is the
network that is exported.

| | `ddpm_2d.py` | `fm_2d.py` |
|---|---|---|
| input | $\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon$ | $(1-t)x_0+t x_1$ |
| target | $\varepsilon$ | $x_1-x_0$ |
| time | integer $1\dots1000$ | uniform in $[0,1]$ |
| meaning of $x_0$ | data | noise |

The conditional network of `ddpm_2d.py` drops its label with probability 0.15, which trains the unconditional network in
the same weights.

Exported JSON contains `sizes`, `W`, `b` (rounded to six decimals, `W` transposed to input × output), `nfreq` and the
evaluation numbers. `ddpm_2d_report.json` holds sliced Wasserstein-1 distances; the entry `floor` is the distance between
two independent real samples, the best value a sampler can be expected to reach. `fm_2d_report.json` holds precision per step
count, straightness and the distance between the endpoints of both methods for the same noise.

## The real-model scripts

`sd_assets.py` does not call the diffusers pipeline as a whole. `denoise` is a hand-written loop, so each intermediate
$x_t$ and $\hat x_0$ can be decoded:

```python
e = pipe.unet(torch.cat([lat, lat]), t, encoder_hidden_states=torch.cat([unc, cond])).sample
eu, ec = e.chunk(2)
eps = eu + w * (ec - eu)
out = sch.step(eps, t, lat)
```

For the attention maps, `StoreAttn` replaces the attention processor, keeps the probabilities of the conditional half
at resolutions 16² and 32², and averages over heads, layers and steps.

`lumina_assets.py` recovers the velocity from consecutive latents, $v=(x_{i+1}-x_i)/(\sigma_{i+1}-\sigma_i)$, and then the data
estimate $\hat x=x_i-\sigma_i v$. diffusers counts $\sigma=1$ as noise; the slides use $t=1-\sigma$.

`wan_clip.py` records the latent shape that the transformer receives and compares it with the formula used by the
`VideoTokens` demo. Both give 32 760 tokens for 81 frames at 480 × 832.

## Measuring and verifying

- `measure.py script.py [args]` runs a script in the same process and writes wall time, peak GPU memory and peak host
  memory to `measurements/`.
- `verify.py <other assets folder>` compares another run with the committed files: bytes first, then pixel differences
  and PSNR for images, the largest numeric difference for JSON, and the same for raw float arrays. It fails if a file is missing.

The results of a complete re-run are in
[precompute/README.md](https://github.com/onesvat/gen-dl-tutorial/blob/main/precompute/README.md#reproducibility).

## Keeping both sides in sync

These definitions exist twice. Change both and regenerate.

| Definition | Python | TypeScript |
|---|---|---|
| time embedding | `temb` in `ddpm_2d.py`, `temb01` in `fm_2d.py` | `Net.eps` in `ddpm.ts`, `FREQS` in `fm.ts` |
| linear β schedule | `betas`, `ab` in `ddpm_2d.py` | `alphaBar` in `schedules.ts` |
| datasets | `sample` in `ddpm_2d.py` | `one` in `datasets.ts` |
| respacing and updates | `ddpm_sample` | `timesteps`, `sample` in `ddpm.ts` |
| decoder layout | end of `vae_mnist.py` | `loadDecoder` in `vaeDecoder.ts` |

The datasets agree as distributions, not point by point: the two languages use different random generators.

To check a change to a network definition, sample in the demo and look at the "on data" percentage. A mismatch in the
embedding or schedule lowers it visibly.
