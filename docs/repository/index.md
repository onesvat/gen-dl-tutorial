# How this repository works

This document explains the repository from the code up: what each part does, how the parts depend on each other, and
how to change them safely. If you want to learn the subject instead, read
[How generative AI works](../guide/index.md).

## What the repository contains

The repository is a talk, in two languages, whose figures are running programs.

| Part | Path | Language | Runs where |
|---|---|---|---|
| Slide decks | `slides/slides.md` (Turkish), `slides/slides.en.md` (English) | Markdown + Vue, [Slidev](https://sli.dev) | browser |
| Demo components | `slides/components/*.vue` | Vue 3 + TypeScript | browser |
| Numerical code | `slides/lib/*.ts` | TypeScript, no dependencies | browser and Web Workers |
| Asset generation | `precompute/*.py` | Python 3.12, PyTorch, diffusers | your machine, mostly on a GPU |
| Generated assets | `slides/public/assets/` | JSON, raw float32, images, video | loaded by the browser |
| Documentation | `docs/` | Markdown, [VitePress](https://vitepress.dev) | GitHub and the docs site |

Nothing runs on a server. The published site is a folder of static files on GitHub Pages.

## The dependency chain

Every demo is the end of a chain with at most five links:

```text
slides/slides.md, slides/slides.en.md      a slide contains <FmCompare />
        │
        ▼
slides/components/FmCompare.vue            user interface and drawing
        │ imports
        ▼
slides/lib/{ddpm,fm,schedules,…}.ts        mathematics: networks, samplers, schedules
        │ fetches at run time
        ▼
slides/public/assets/{ddpm,fm}/moons.json  trained weights
        ▲
        │ written by
precompute/{ddpm_2d,fm_2d}.py              training
```

[Demo map](../demos.md) lists the chain for each demo. There are four lengths of chain:

1. **Static.** Component only: `DitBlockDiagram`, `DitScaling`.
2. **Analytic.** Component and `lib/`: `ForwardDiffusion`, `PixelCalc`, `ReparamDemo`, `PairEuler`, and others.
3. **Live training.** Component, `lib/` and a training loop: `GanDemo`, `FlowReflow`, and the training button of `FmCompare`.
4. **Precomputed.** The whole chain: `DdpmSampler`, `CfgDemo`, `VaeLatentDemo`, `FmCompare`, and every demo that shows a real model.

## Design decisions

**Precompute what needs a GPU, compute the rest live.** Two-dimensional networks with 64 hidden units run fast enough
in JavaScript to sample on demand. Stable Diffusion does not, so its outputs are stored as images.

**One definition, two languages.** The network input, the noise schedule and the datasets exist once in Python and once
in TypeScript. This duplication is the main maintenance risk; see [Keeping both sides in sync](precompute.md#keeping-both-sides-in-sync).

**One set of components, two decks.** Both decks and this documentation mount the same Vue files. Only text differs.

**Fixed seeds.** Browser demos use a seeded generator (`lib/rng.ts`), and Python scripts fix their seeds, so results can
be compared between runs.

## Reading order

| You want to | Read |
|---|---|
| understand or change a slide or demo | [Slides and demos](slides.md) |
| understand the numerical code in the browser | [Machine learning in the browser](browser-ml.md) |
| regenerate weights, images or video | [Precomputed assets](precompute.md) |
| build, check, publish or translate | [Build, languages and publishing](build.md) |
| add a demo or fix a problem | [Recipes and troubleshooting](recipes.md) |
