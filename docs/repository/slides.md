# Slides and demos

## How a deck is put together

`slides/slides.md` and `slides/slides.en.md` are Slidev documents. Slides are separated by `---`. The first block is
*headmatter* for the whole deck:

| Key | Value | Effect |
|---|---|---|
| `canvasWidth` | 1280 | slides are laid out on a 1280 × 720 canvas and scaled to the window |
| `lang` | `tr` or `en` | read by `lib/i18n.ts` to choose the interface language |
| `colorSchema` | `light` | the demos paint light canvases, so there is no dark mode |
| `fonts.provider` | `none` | fonts come from npm packages; the deck works offline |
| `mdc` | `true` | enables Slidev's inline component syntax |

Some slides set a `routeAlias` (`gan`, `vae`, `diffusion`, `flow`, `ek-cfg`, …). Aliases are stable addresses: the deck
opens at `/<alias>` as well as at `/<number>`, and `PipelineNav` and the return buttons in `global-top.vue` navigate by
alias. Keep aliases identical in both decks.

Slidev registers every file in `slides/components/` automatically, so a slide writes `<GanDemo />` without an import.

## Colour language

`slides/styles/theme.css` defines the palette and `lib/plot.ts` repeats it for canvas drawing. The meaning is fixed:
**orange is noise, blue is data or signal**, dark ink is a network. Use the same meaning in new figures.

## The components

| Component | What it teaches | Notable implementation detail |
|---|---|---|
| `DistributionMorph` | generation as transport of a distribution | pairs noise and data samples and interpolates |
| `GanDemo` | instability and mode collapse | trains both networks in `gan.worker.ts`; heat map is $\sigma(D(x))$ on a 56 × 44 grid |
| `VaeLatentDemo` | structure of a 2D latent space | decodes one 28 × 28 image per pointer position with `vaeDecoder.ts` |
| `ReparamDemo` | reparameterisation and the KL term | fixed quantiles of $\varepsilon$, so only $\mu,\sigma$ move the samples |
| `ForwardDiffusion` | forward process | tries the photo, then an SD 1.5 image, then a drawn scene |
| `PixelCalc` | error gain $\sqrt{1-\bar\alpha_t}/\sqrt{\bar\alpha_t}$ | closed form |
| `DdpmSampler` | DDPM and DDIM sampling | worker pool, see [browser ML](browser-ml.md#worker-pool) |
| `CfgDemo` | classifier-free guidance in 2D | class-conditional network with a null label |
| `DenoiseStrip`, `CfgGrid`, `LdmArch` | a real model at work | images from `sd_assets.py` |
| `VaeCompress` | latent compression | 4-channel SD VAE against 16-channel FLUX VAE |
| `PatchifyDemo`, `AdaLNDemo`, `DitBlockDiagram`, `DitScaling` | diffusion transformers | scaling numbers quoted from the DiT paper, Table 4 |
| `PairEuler`, `FlowReflow`, `FmCompare`, `FlowSteps` | flow matching | `FlowReflow` trains twice in the browser |
| `VideoTokens` | token cost of video | formula checked against the shape recorded by `wan_clip.py` |
| `Derivation` | the `∑` panel | each top-level element of its slot is one step |
| `FlowRow`, `PipelineNav` | diagrams and navigation | `PipelineNav` stores the return slide in `sessionStorage` |

`Derivation` takes over the arrow keys while it is open, so that a presentation remote advances the derivation and not
the slide. `setup/main.ts` solves the opposite problem: it removes keyboard focus from a button or slider after use, so
that the next key press changes the slide.

## Life cycle of a demo

A typical precomputed demo follows this order:

1. `onMounted` sizes the canvas with `setupCanvas`, which accounts for the pixel density of the screen (at most 2×).
2. The component fetches its assets from `import.meta.env.BASE_URL + 'assets/…'`. Using `BASE_URL` is what makes the
   same build work at `/`, at `/gen-dl-tutorial/` and at `/gen-dl-tutorial/en/`.
3. A `watch` on each control recomputes and redraws.
4. `onSlideLeave` pauses animation, and `onUnmounted` terminates workers.

## The same demos in this documentation

The pages of [How generative AI works](../guide/index.md) mount these components through `docs/.vitepress/theme/Demo.vue`.
Three adaptations are made in `docs/.vitepress/config.mts`:

- `@slidev/client` is replaced by a small stub, because there is no slide navigation here.
- `lib/i18n.ts` is replaced by an English-only version.
- `BASE_URL` inside slide files is replaced by the address of the deck, so assets are loaded from the deck and are not
  stored twice.

Components are scaled with CSS `zoom` to the page width. **Expand** shows them at full size.
