# Content license

**Code — MIT.** All source code and build/configuration files (`slides/components/`, `slides/lib/`,
`slides/setup/`, `slides/scripts/`, `slides/global-top.vue`, `slides/justfile`, `slides/package.json`,
`precompute/*.py`, `precompute/pyproject.toml`, `docs/.vitepress/`, `docs/scripts/`, `docs/figures/src/`,
`docs/package.json`, `.github/`) are licensed under the [MIT License](LICENSE).

**Content — CC BY 4.0.** The slide text, mathematics, diagrams and layout (`slides/slides.md`,
`slides/slides.en.md`, `slides/styles/`, `slides/slides.pdf`, `slides/slides.en.pdf`), the documentation
prose, figures and bibliography (`README.md`, `slides/README.md`, `precompute/README.md`, `docs/*.md`,
`docs/guide/`, `docs/repository/`, `docs/figures/*.svg`, `docs/references.json`), the measurement records
(`precompute/measurements/`, `precompute/*_report.json`) and the toy-model assets produced by this repository's own
scripts (`slides/public/assets/ddpm/`, `slides/public/assets/fm/`, `slides/public/assets/vae/`) are
© 2026 Onur Nesvat and licensed under the
[Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).

You may share and adapt them for any purpose, provided you give appropriate credit, link to the license and
indicate if changes were made. Suggested attribution:

> Onur Nesvat, *Modern Üretici Derin Öğrenme Modelleri* (interactive tutorial slides), 2026.
> https://github.com/onesvat/gen-dl-tutorial — CC BY 4.0

## Third-party material

These files were generated with or derived from third-party models and data. They remain subject to the
licenses of their sources; the CC BY 4.0 grant above does not extend to them.

| Files | Source | License |
|---|---|---|
| `slides/public/assets/sd/` (except `d9/flux_*`) | Images generated with [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | [CreativeML OpenRAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license), the license named on the model card. See the note below. |
| `slides/public/assets/lumina/`, `slides/public/assets/sd/d9/flux_*` | Images generated with [Lumina-Image-2.0](https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0) (Apache-2.0). The pipeline includes the FLUX.1 autoencoder (its weights are released under Apache-2.0, see the [FLUX repository](https://github.com/black-forest-labs/flux#models)) and the [Gemma 2 2B](https://huggingface.co/google/gemma-2-2b) text encoder ([Gemma Terms of Use](https://ai.google.dev/gemma/terms)) | Apache-2.0; Gemma Terms of Use for the text encoder |
| `slides/public/assets/wan/` | Video generated with [Wan 2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) | Apache-2.0 (model) |
| `slides/public/assets/foto.jpg` | Galata Tower photo by Afurkanakin, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Bozdo%C4%9Fan_Kemeri_y%C3%B6n%C3%BCnden_%C3%A7ekilmi%C5%9F_Galata_Kulesi_manzaras%C4%B1.jpg) (cropped) | CC0 1.0 |
| Class labels inside `slides/public/assets/vae/latents.json` | MNIST test set (LeCun, Cortes & Burges) | see the MNIST distribution terms |
| Fonts (installed from npm, not vendored) | Space Grotesk, IBM Plex Sans, JetBrains Mono | SIL Open Font License 1.1 |

**About the model outputs.** Only generated images and video are distributed here, never model weights. The model
licenses above govern the use of the models; CreativeML OpenRAIL-M additionally lists use-based restrictions
(its Attachment A) that apply to the model and its derivatives. If you reuse these outputs, follow those terms;
if you redistribute or fine-tune the models themselves, you must pass the OpenRAIL-M restrictions on.

The DiT scaling numbers shown in the `DitScaling` and `PatchifyDemo` components are quoted from
Peebles & Xie, *Scalable Diffusion Models with Transformers*, ICCV 2023, Table 4.
