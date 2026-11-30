# slides/

The [Slidev](https://sli.dev) deck and the code behind its interactive demos.
The deck exists in two languages: `slides.md` (Turkish, the original) and `slides.en.md` (English translation, same 43 slides).
Code and comments are English.

## Commands

Requires Node 22+ and pnpm (`just` is optional; every recipe is a plain `pnpm exec` call).

```bash
pnpm install
just dev              # Turkish dev server with hot reload: http://localhost:3030
just dev-en           # English dev server: http://localhost:3031 (can run next to `just dev`)
just build            # Turkish static site in dist/ (empties dist/, including dist/en)
just build /gen-dl-tutorial/   # same, for a sub-path such as GitHub Pages
just build-en         # English static site in dist/en (base /en/)
just build-all        # both: Turkish at dist/, English at dist/en/ (build-all /gen-dl-tutorial/ for a sub-path)
just serve            # serve dist/ offline: http://localhost:4317 (English at /en/)
just pdf              # export slides.pdf (first run: pnpm exec playwright install chromium)
just pdf-en           # export slides.en.pdf
just check            # with `just dev` running: visit every slide, report KaTeX/overflow/console errors
just check-en         # same for `just dev-en` (http://localhost:3031)
```

The same commands exist as pnpm scripts: `dev`, `dev:en`, `build`, `build:en`, `export`, `export:en`, `check`, `check:en`.
`scripts/check.mjs` takes any URL (`node scripts/check.mjs http://localhost:4317/en` checks a built English deck).

**Build order.** `slidev build` empties its output directory, and the Turkish build writes to `dist/`, which contains
`dist/en/`. Build Turkish first and English second (`just build-all` does this); the English build only empties `dist/en`.

Keyboard: arrow keys or space to move, `o` for the slide overview.
Demo slides take mouse input; after a demo control is used, focus is released so a presentation
remote keeps changing slides (`setup/main.ts`).

## Layout

```
slides/
├── slides.md              # all slides, Turkish (Markdown + Vue components + KaTeX)
├── slides.en.md           # English translation of slides.md (same slides, layouts and components)
├── components/            # one Vue SFC per demo or diagram (auto-registered by Slidev); UI text is bilingual
├── lib/                   # framework-free TypeScript: tiny MLP + Adam, samplers, datasets, plotting; i18n.ts picks the UI language
├── setup/main.ts          # app hook: releases focus after demo interactions
├── global-top.vue         # "return" buttons for the pipeline overview and the appendix demos
├── styles/                # theme (colour language: orange = noise, blue = data/signal) and fonts
├── public/assets/         # precomputed weights and real-model images (see ../precompute)
└── scripts/               # check.mjs (Playwright smoke test), serve.py (offline server for dist/)
```

## How the demos work

All machine learning in the browser is in `lib/` and has no dependencies:

| File | Role |
|---|---|
| `nn.ts` | Small MLP (SiLU/ReLU/tanh/LeakyReLU) with manual backprop and Adam. Used for every live-trained demo. |
| `rng.ts` | Seeded PRNG + Box–Muller, so a demo looks the same every time it opens. |
| `datasets.ts` | 2D toy distributions (8 Gaussians, moons, spiral, smiley, checkerboard), all on the scale of N(0, I). |
| `schedules.ts` | DDPM linear (Ho et al., 2020) and cosine (Nichol & Dhariwal, 2021) schedules for ᾱ_t. |
| `ddpm.ts` | Inference MLP for the pretrained ε-networks, respaced DDPM/DDIM sampler with CFG, precision metric. |
| `ddpm.worker.ts`, `ddpmPool.ts` | Splits particles across Web Workers so 1000-step sampling stays smooth. |
| `fm.ts`, `fm.worker.ts` | Flow matching: velocity net, Euler sampler, in-browser trainer posting EMA weights. |
| `gan.ts`, `gan.worker.ts` | GAN training loop (saturating / non-saturating G loss), mode-coverage metric. |
| `vaeDecoder.ts` | Loads `assets/vae/decoder.bin` and runs the MNIST decoder in plain JS. |
| `plot.ts` | HiDPI canvas helpers. |
| `i18n.ts` | UI language of the running deck (`t(tr, en)`, `fmtInt`). Components only, not Web Workers. |

Three kinds of demos:

- **Live-trained** (GAN, flow matching "train v_θ from scratch", reflow): the network is trained in the browser while you
  watch, GAN and flow matching in a Web Worker. Nothing is downloaded.
- **Analytic / toy** (distribution morph, forward diffusion, reparameterisation, single-pixel calculator, adaLN-Zero,
  single-pair Euler, patchify and video-token calculators): closed-form maths, no network.
- **Precomputed** (DDPM sampler, 2D CFG, VAE latent explorer, flow vs. DDIM comparison and every real-model image):
  weights or images come from `public/assets/`, produced by `../precompute/`. The network definitions in
  `lib/ddpm.ts` and `lib/fm.ts` mirror the Python ones exactly; keep them in sync if you change either side.

The full slide → component → asset → script map is in [../docs/demos.md](../docs/demos.md), and architectural guides are in [../docs/repository/slides.md](../docs/repository/slides.md) and [../docs/repository/browser-ml.md](../docs/repository/browser-ml.md).

## Languages

Both decks share every component. `slides.en.md` sets `lang: en` in its headmatter; Slidev puts custom headmatter keys
into `configs`, which `lib/i18n.ts` reads. Without `lang: en` (the Turkish deck) everything stays Turkish.
Components write `{{ t('▶ v_θ sıfırdan eğit', '▶ train v_θ from scratch') }}`; dataset labels have a `labelEn` field.
Numbers use `fmtInt` (space-separated thousands in Turkish, commas in English). When you change a slide or a component string, change it in
both decks. Slide aliases (`routeAlias`) are identical in both files. Both decks load the same images from `public/assets/`; their captions and labels come from the components.

## Notes

- `pnpm.overrides` pins the `markdown-it` version used by `@comark/markdown-it`.
- The deck is light-only (`colorSchema: light`); the dark cover and section slides use the `dark-slide` class.
