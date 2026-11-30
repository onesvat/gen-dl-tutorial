# How generative AI works

This guide is a self-contained textbook accompanying the [interactive tutorial slides](https://onesvat.github.io/gen-dl-tutorial/en/). It follows a single question from elementary probability all the way to current image, video, 3D, audio, and multimodal systems:

> *How do we build a model that turns samples from an easy-to-sample distribution — usually standard Gaussian noise — into realistic images, audio, and video?*

Every chapter follows the same pattern: intuition first, exact definitions, step-by-step derivations without skipping intermediate algebra, worked numerical examples you can check by hand, embedded browser demos from the slide deck, exercises with expandable solutions, and verified citations to primary papers and textbooks [[prince2023]](../references.md#prince2023), [[bishop2024]](../references.md#bishop2024), [[murphy2023]](../references.md#murphy2023).

## Roadmap

### Part I — Foundations (Chapters 1–7)

Readers already comfortable with probability, deep learning, and basic ODEs can skim Part I and start at Chapter 7 or 8. Every later derivation relies directly on the results proved here.

| Ch. | Title | Core idea |
|---|---|---|
| 1 | [Introduction: From Noise to Data](01-introduction.md) | Generative modelling as transporting $\mathcal{N}(0, \mathbf{I})$ to $p_{\text{data}}$ |
| 2 | [Probability and Gaussians](02-probability.md) | The four Gaussian identities behind VAEs, diffusion, and flow matching |
| 3 | [Information and Divergences](03-information.md) | Forward vs. reverse KL, Jensen–Shannon, and Wasserstein distance |
| 4 | [Neural Networks and Optimisation](04-neural-networks.md) | Backpropagation by hand, Adam, EMA, LayerNorm, residual connections |
| 5 | [Architectures: CNN, U-Net, Transformer](05-architectures.md) | Inductive biases, U-Net, attention, and Transformer FLOP accounting |
| 6 | [Differential Equations: ODEs and SDEs](06-ode-sde.md) | Euler/Heun, continuity equation, Brownian motion, probability flow ODE |
| 7 | [Generative Model Families and Evaluation](07-families.md) | Explicit vs. implicit models, FID, precision/recall, the trilemma |

### Part II — Classical Models & Diffusion (Chapters 8–12)

| Ch. | Title | Core idea |
|---|---|---|
| 8 | [Generative Adversarial Networks](08-gan.md) | Minimax game, optimal discriminator, JS divergence, WGAN and mode collapse |
| 9 | [Variational Autoencoders](09-vae.md) | ELBO derivation, reparameterisation trick, posterior collapse and blurriness |
| 10 | [Denoising Diffusion (DDPM)](10-ddpm.md) | Closed-form forward process, exact posterior, noise-prediction objective |
| 11 | [Score Matching, SDEs and Fast Samplers](11-score-sde.md) | Denoising score matching, reverse SDE, probability flow ODE, DDIM and DPM-Solver |
| 12 | [Conditional Generation and Guidance](12-guidance.md) | Classifier guidance, classifier-free guidance (CFG), fidelity–diversity trade-off |

### Part III — Scaling, Flow Matching & Systems (Chapters 13–19)

| Ch. | Title | Core idea |
|---|---|---|
| 13 | [Latent Diffusion Models](13-latent-diffusion.md) | Perceptual compression, 4- vs. 16-channel VAEs, cross-attention |
| 14 | [Diffusion Transformers (DiT)](14-dit.md) | Patchifying latents, adaLN-Zero conditioning, compute–FID scaling |
| 15 | [Flow Matching](15-flow-matching.md) | Conditional flow matching theorem, velocity fields, connection to diffusion |
| 16 | [Straight Paths and Few-Step Generation](16-straight-paths.md) | Crossing pairs, reflow, minibatch OT, consistency models, distillation, MeanFlow |
| 17 | [Modern Image Generation Systems](17-image-systems.md) | Text encoders, MMDiT, SD3 and Lumina-Image-2.0, resolution scaling |
| 18 | [Video Generation Systems](18-video-systems.md) | 3D causal VAEs, spatio-temporal token budgets, Wan 2.1, Diffusion Forcing |
| 19 | [Synthesis: One Question, One Framework](19-synthesis.md) | How every model family answers the same transport question |

### Part IV — Advanced Topics (Chapters 20–26)

Chapters 20–26 extend the core curriculum to active research directions and production capabilities built on top of diffusion, flow matching, and autoregressive visual models.

| Ch. | Title | Core idea |
|---|---|---|
| 20 | [Discrete Visual & Autoregressive Models](20-discrete-visual.md) | VQ-VAE, VQGAN, MaskGIT, D3PM, next-scale visual prediction (VAR) |
| 21 | [Editing, Inversion and Spatial Control](21-editing-control.md) | SDEdit, DDIM & Null-Text inversion, Prompt-to-Prompt, ControlNet, IP-Adapter |
| 22 | [Personalization and Adaptation](22-personalization.md) | Textual Inversion, DreamBooth, LoRA for low-rank fine-tuning |
| 23 | [Preference Alignment & Test-Time Scaling](23-alignment.md) | RL fine-tuning (DDPO), Diffusion-DPO, inference-time search |
| 24 | [3D Generation and World Models](24-3d-world-models.md) | NeRF, Score Distillation Sampling, 3D Gaussian Splatting, interactive world models |
| 25 | [Audio, Multimodal and Unified Models](25-multimodal-audio.md) | AudioLDM, MusicGen, unified autoregressive + diffusion models (Transfusion) |
| 26 | [Memorization, Provenance and Safety](26-safety-provenance.md) | Training-data extraction, Tree-Ring watermarking, concept erasure, style protection |

### Reference

- [Notation](notation.md) — every symbol used across the guide.
- [Glossary](glossary.md) — concise definitions of key terms.
- [References](../references.md) — 110 verified bibliographic entries linked throughout the text.

## Colour convention

Throughout the figures and embedded demos, colour carries fixed meaning: **orange** denotes noise or prior samples, **blue** denotes real data or signal, and **dark ink** denotes a neural network or operator.
