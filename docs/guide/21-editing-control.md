# 21. Editing, Inversion and Spatial Control

Generating a fresh image from a text prompt is only half of visual creation. Artists and engineers routinely want to **edit an existing photograph**, **preserve exact composition while swapping an object**, or **enforce precise spatial layout** (pose, depth, edges, or a reference subject). This chapter presents the five foundational techniques that turn text-to-image models into controllable editing engines: **SDEdit**, **DDIM & Null-Text inversion**, **Prompt-to-Prompt**, **ControlNet**, and **IP-Adapter**.

## Noise-and-denoise editing: SDEdit

The simplest editing method needs no training and no architectural changes. Given a real image (or rough colour stroke sketch) $x_{\text{init}}$, **SDEdit** [[meng2022sdedit]](../references.md#meng2022sdedit) runs the forward diffusion process to an intermediate strength $t_0 \in (0, T)$,

$$x_{t_0} = \sqrt{\bar{\alpha}_{t_0}}\,x_{\text{init}} + \sqrt{1 - \bar{\alpha}_{t_0}}\,\varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, \mathbf{I}),$$

and then runs the reverse sampler from $t_0$ back to $0$ conditioned on the target prompt $c_{\text{edit}}$.

The choice of $t_0$ directly controls the **faithfulness–realism trade-off**:
- Small $t_0$ (e.g. $0.2 T$): preserves almost all original structure and colour, allowing only local texture/style refinement.
- Large $t_0$ (e.g. $0.7 T$): destroys fine detail so the model can follow a dramatically different prompt, at the cost of drifting away from the original layout.

## Exact inversion: DDIM Inversion and Null-Text Inversion

Because SDEdit adds random noise, it cannot reconstruct an unedited region identically. Deterministic probability flow ODEs ([Chapter 11](11-score-sde.md)) offer a sharper tool: **DDIM inversion** [[song2021ddim]](../references.md#song2021ddim) runs the DDIM ODE *forward* from $t = 0$ to $T$ (assuming $\varepsilon_\theta(x_{t+1}, t+1) \approx \varepsilon_\theta(x_t, t)$ for small steps) to recover a noise latent $z_T^*$ that decodes back to the original image $x_0$.

### Why CFG breaks naive inversion — and Null-Text Inversion

At $w = 1$, DDIM inversion reconstructs $x_0$ accurately. With classifier-free guidance ($w = 7.5$), however, each step amplifies tiny approximation errors by $w$, causing the backward reconstruction to drift visibly away from $x_0$.

**Null-Text Inversion** [[mokady2023nulltext]](../references.md#mokady2023nulltext) fixes this without touching the diffusion weights:

1. Compute the pivot trajectory $\{z_t^*\}_{t=0}^T$ using unguided ($w = 1$) DDIM inversion.
2. Walk backward from $t = T$ to $1$ with full CFG ($w = 7.5$), optimising *only* the per-step unconditional embedding $\varnothing_t$ (a tiny $77 \times 768$ tensor) for a few gradient steps so that the guided step lands back on $z_{t-1}^*$:

$$\min_{\varnothing_t}\; \big\|z_{t-1}^* - \mathrm{DDIM}\big(z_t, \tilde{\varepsilon}(z_t, t, c, \varnothing_t)\big)\big\|^2.$$

Now the exact image $x_0$ is locked in at full $w = 7.5$, ready for prompt editing!

## Attention-based editing: Prompt-to-Prompt

Changing a single word in a prompt ("a **cat** sitting on a bench" $\to$ "a **dog** sitting on a bench") normally regenerates a completely different scene even from identical noise. **Prompt-to-Prompt** [[hertz2023p2p]](../references.md#hertz2023p2p) exploits the cross-attention maps of [Chapter 13](13-latent-diffusion.md): because cross-attention maps $M_t \in \mathbb{R}^{hw \times L}$ govern *where* each word is placed spatially, injecting the source image's attention maps $M_t^{\text{src}}$ during the early denoising steps of the edited run forces the new object ("dog") into the exact pose and layout of the original ("cat").

Three editing operations follow directly from manipulating $M_t$:
- **Word swap:** inject $M_t^{\text{src}}$ for steps $t > \tau$, then release so fine shape adapts to the new word.
- **Adding a phrase:** keep $M_t^{\text{src}}$ for shared words and allow new attention maps for added adjectives ("in watercolour").
- **Re-weighting:** scale a single word's attention column by $c \in [-2, 2]$ to strengthen or weaken that attribute continuously.

## Spatial conditioning: ControlNet

Text prompts cannot specify exact hand poses, architectural floor plans, or Canny edge maps. **ControlNet** [[zhang2023controlnet]](../references.md#zhang2023controlnet) adds arbitrary pixel-aligned spatial conditioning $c_f$ (edges, depth, normals, human pose skeletons, segmentation masks) to a frozen diffusion model $\mathcal{F}(\cdot; \Theta)$:

1. Freeze the original backbone weights $\Theta$.
2. Create a **trainable copy** of the encoder blocks with weights $\Theta_c$.
3. Wrap the trainable copy with **zero-convolutions** $\mathcal{Z}(\cdot; \Theta_z)$ — $1 \times 1$ convolutions whose weights and biases are initialised to **exact zero**:

$$y_c = \mathcal{F}(x; \Theta) + \mathcal{Z}\!\Big(\mathcal{F}\big(x + \mathcal{Z}(c_f; \Theta_{z1});\; \Theta_c\big);\; \Theta_{z2}\Big).$$

At step $0$, $\mathcal{Z} \equiv 0$, so $y_c = \mathcal{F}(x; \Theta)$: the pretrained model's image quality is $100\%$ preserved, yet gradients with respect to $\Theta_{z2}$ are immediately nonzero (the exact same zero-initialised gate principle as adaLN-Zero and LoRA).

## Image prompting: IP-Adapter

What if the conditioning is a *reference image* (for style or subject identity) rather than a spatial map? **IP-Adapter** [[ye2023ipadapter]](../references.md#ye2023ipadapter) encodes the reference image with a frozen CLIP image encoder into image tokens $c_i$ and injects them via **decoupled cross-attention** alongside the existing text cross-attention:

$$Z_{\text{new}} = \mathrm{softmax}\!\left(\frac{Q K_{\text{text}}^\top}{\sqrt{d}}\right) V_{\text{text}} + \lambda\,\mathrm{softmax}\!\left(\frac{Q K_{\text{img}}^\top}{\sqrt{d}}\right) V_{\text{img}},$$

where only the lightweight projection matrices $(W_K^{\text{img}}, W_V^{\text{img}})$ are trained (~22M parameters). Because the text and image branches are additive and decoupled, IP-Adapter composes effortlessly with text prompts, ControlNet, and LoRA.

## Summary

- **SDEdit** edits images training-free by partial noising to $t_0$ and denoising with a new prompt, trading faithfulness against edit freedom.
- **DDIM inversion** and **Null-Text Inversion** recover exact noise trajectories for real images even under strong CFG.
- **Prompt-to-Prompt** preserves layout during text edits by injecting or re-weighting cross-attention maps.
- **ControlNet** injects pixel-aligned spatial signals (edges, pose, depth) via a trainable encoder copy gated by zero-convolutions.
- **IP-Adapter** injects visual reference prompts via lightweight decoupled cross-attention.

## Exercises

**Exercise 21.1.** In SDEdit under a linear schedule ($\bar{\alpha}_{t_0} = 0.25$), what fraction of the variance of $x_{t_0}$ comes from the original image $x_{\text{init}}$ (assuming unit variance) versus added Gaussian noise?

<details>
<summary>Solution</summary>

Since $x_{t_0} = \sqrt{0.25}\,x_{\text{init}} + \sqrt{0.75}\,\varepsilon$, the signal variance is $\bar{\alpha}_{t_0} = 0.25$ ($25\%$) and the noise variance is $1 - \bar{\alpha}_{t_0} = 0.75$ ($75\%$).

</details>

**Exercise 21.2.** Why does Null-Text Inversion optimise the unconditional embedding $\varnothing_t$ rather than the conditional prompt embedding $c$?

<details>
<summary>Solution</summary>

Optimising $\varnothing_t$ leaves the conditional prompt embedding $c$ untouched so that subsequent Prompt-to-Prompt edits can freely swap or modify $c$ while the optimised null-text trajectory still anchors the unedited background and image identity at full CFG scale $w$.

</details>

**Exercise 21.3.** In ControlNet, explain why initialising both $\mathcal{Z}(\cdot; \Theta_{z1})$ and $\mathcal{Z}(\cdot; \Theta_{z2})$ to zero does *not* trap training at a stationary zero-gradient point.

<details>
<summary>Solution</summary>

Even though $\Theta_{z2} = 0$ makes the added residual zero at step $0$, the input to $\mathcal{Z}(\cdot; \Theta_{z2})$ is $\mathcal{F}(x; \Theta_c) \ne 0$ (because $x$ is nonzero). Therefore $\partial y_c / \partial \Theta_{z2} = \mathcal{F}(x; \Theta_c) \ne 0$: $\Theta_{z2}$ becomes nonzero on the very first gradient step, which in turn unlocks nonzero gradients for $\Theta_c$ and $\Theta_{z1}$ on the second step.

</details>
