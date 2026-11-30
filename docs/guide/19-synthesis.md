# 19. Synthesis: One Question, One Framework

We opened [Chapter 1](01-introduction.md) by claiming that the entire modern history of deep generative modelling answers a single question: *how do we transport samples from an easy base distribution $\mathcal{N}(0, \mathbf{I})$ to an unknown data distribution $p_{\text{data}}$?* Placing every method we have derived side by side reveals not a scattered catalogue of tricks, but a logical chain where each step solves the exact bottleneck left behind by the previous one [[cao2024tkde]](../references.md#cao2024tkde).

## The progression at a glance

| Method | Transport mechanism | Training signal | Remaining bottleneck | Steps |
|---|---|---|---|---|
| **GAN** ([Ch. 8](08-gan.md)) | Single map $G(z)$ | Adversarial game (JS / $W_1$) | Instability, mode collapse | $1$ |
| **VAE** ([Ch. 9](09-vae.md)) | Decoder $D(z)$ + encoder | ELBO | Blurriness | $1$ |
| **DDPM** ([Ch. 10](10-ddpm.md)) | Reverse Markov chain | Noise MSE | Slow, pixel space | $\sim 1000$ |
| **DDIM / ODE** ([Ch. 11](11-score-sde.md)) | Probability flow ODE | Same network | Still tens of steps | $20\text{--}50$ |
| **Latent Diffusion** ([Ch. 13](13-latent-diffusion.md)) | Same, in VAE latent space | Same | Hand-crafted U-Net scaling | $20\text{--}50$ |
| **DiT** ([Ch. 14](14-dit.md)) | Transformer backbone | Same | Step count, curved paths | $20\text{--}50$ |
| **Flow Matching** ([Ch. 15](15-flow-matching.md)) | Direct velocity field | Velocity MSE | Curved marginal paths | $4\text{--}30$ |
| **Reflow / Distillation** ([Ch. 16](16-straight-paths.md)) | Straightened / distilled map | New coupling or teacher | Extra training stage | $1\text{--}4$ |

Read top-to-bottom, this table is the history of the field; read diagonally from "Remaining bottleneck" to the next row, it is the logical derivation of modern generative AI.

## The unifying recipe

The deepest lesson of Parts II and III is that **diffusion models and flow matching are not competing paradigms** — they are specific design choices inside one four-step recipe [[lipman2024guide]](../references.md#lipman2024guide), [[holderrieth2025]](../references.md#holderrieth2025):

1. **Choose a path and coupling:** pick a Gaussian interpolant $x_t = a_t x_1 + b_t x_0$ (linear or VP trigonometric) and a coupling $\pi(x_0, x_1)$ (independent, mini-batch OT, or reflow).
2. **Choose a prediction target:** noise $\varepsilon$, clean data $x_1$, score $\nabla \log p_t$, or velocity $v$ — all linearly interchangeable via Tweedie's formula.
3. **Regress on the conditional target:** squared error on tractable single-pair targets learns the intractable marginal expectation (Denoising Score Matching and Conditional Flow Matching share the exact same proof).
4. **Choose a solver and conditioning:** stochastic SDE or deterministic ODE, Euler or higher-order solver, shifted time grid, and classifier-free guidance.

Together with the representation (4- vs. 16-channel 2D/3D VAE) and the backbone (U-Net vs. DiT/MMDiT), these choices completely determine sample quality, diversity, and compute cost.

## Open frontiers and Part IV

Even with this unified framework in place, major challenges drive active research — and motivate the seven advanced chapters of **Part IV**:

- **Discrete visual & autoregressive models** ([Chapter 20](20-discrete-visual.md)): can quantised tokens and next-scale prediction rival continuous diffusion?
- **Editing, inversion & spatial control** ([Chapter 21](21-editing-control.md)): turning unconditional/text generators into precise creative tools.
- **Personalisation & adaptation** ([Chapter 22](22-personalization.md)): teaching new subjects and styles from a handful of images via LoRA and DreamBooth.
- **Preference alignment & test-time scaling** ([Chapter 23](23-alignment.md)): aligning generators with human judgement and spending extra inference compute intelligently.
- **3D generation & world models** ([Chapter 24](24-3d-world-models.md)): lifting 2D priors into 3D scenes and interactive simulated environments.
- **Audio, multimodal & unified models** ([Chapter 25](25-multimodal-audio.md)): unifying text, audio, and visual generation inside one architecture.
- **Memorisation, provenance & safety** ([Chapter 26](26-safety-provenance.md)): understanding privacy leakage, watermarking, and responsible deployment.

For readers looking to go even deeper into the mathematical foundations alongside Part IV, Lipman et al.'s *Flow Matching Guide and Code* [[lipman2024guide]](../references.md#lipman2024guide), MIT 6.S184 lecture notes [[holderrieth2025]](../references.md#holderrieth2025), and textbooks by Prince [[prince2023]](../references.md#prince2023) and Bishop [[bishop2024]](../references.md#bishop2024) are ideal companions.
