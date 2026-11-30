# 24. 3D Generation and World Models

Images capture 2D projections and videos capture passive temporal sequences, yet the physical world is three-dimensional and interactive. Extending generative models into 3D faces an acute data bottleneck: curated 3D asset datasets are orders of magnitude smaller than billion-image web corpora. This chapter introduces modern differentiable 3D representations (**NeRF** and **3D Gaussian Splatting**), shows how **Score Distillation Sampling (DreamFusion)** lifts a pretrained 2D diffusion model into 3D generation without 3D training data, and explores **generative interactive world models (Genie)**.

## Differentiable 3D representations

### Neural Radiance Fields (NeRF)

**NeRF** [[mildenhall2020nerf]](../references.md#mildenhall2020nerf) represents a 3D scene as a continuous neural function mapping a 3D spatial point $p = (x, y, z)$ and viewing direction $d = (\theta, \phi)$ to volume density $\sigma \ge 0$ and emitted RGB colour $c$:

$$F_\psi : (p, d) \mapsto (c, \sigma).$$

To render a camera ray $r(s) = o + s d$ from near bound $s_n$ to far bound $s_f$, NeRF evaluates the differentiable **volume rendering integral**:

$$C(r) = \int_{s_n}^{s_f} T(s)\,\sigma(r(s))\,c(r(s), d)\,\mathrm{d}s, \qquad T(s) = \exp\!\left(-\int_{s_n}^s \sigma(r(u))\,\mathrm{d}u\right),$$

where $T(s)$ is the accumulated transmittance (probability that the ray travels from $s_n$ to $s$ without hitting anything). Because the entire rendering integral is differentiable, gradients from any 2D pixel loss flow directly into the 3D scene weights $\psi$.

### 3D Gaussian Splatting (3DGS)

Ray-marching through an MLP for every pixel is slow (seconds per frame). **3D Gaussian Splatting** [[kerbl2023gs]](../references.md#kerbl2023gs) replaces the implicit neural field with an explicit collection of millions of 3D anisotropic Gaussians, each parameterised by position $\mu_i \in \mathbb{R}^3$, 3D covariance $\Sigma_i = R_i S_i S_i^\top R_i^\top$, opacity $\alpha_i$, and view-dependent colour (spherical harmonics).

During rendering, each 3D Gaussian is projected onto the 2D image plane via the camera Jacobian $J$ and viewing matrix $W$,

$$\Sigma'_i = J W \Sigma_i W^\top J^\top,$$

sorted by depth, and alpha-composited across pixels using tile-based GPU rasterisation. 3DGS achieves **real-time rendering (>100 fps at 1080p)** while remaining fully differentiable — making it the dominant representation for fast 3D reconstruction and generation.

## Lifting 2D diffusion to 3D: Score Distillation Sampling

How can we generate a 3D asset from a text prompt $y$ using *only* a frozen 2D text-to-image diffusion model $\varepsilon_\phi$? **DreamFusion** [[poole2023dreamfusion]](../references.md#poole2023dreamfusion) optimises a 3D representation $\psi$ (a NeRF or 3DGS) directly by rendering random camera views $x = g(\psi, \text{cam})$, adding noise $x_t = \sqrt{\bar{\alpha}_t}\,x + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon$, and pushing $x$ toward higher 2D diffusion likelihood via **Score Distillation Sampling (SDS)**:

$$\nabla_\psi \mathcal{L}_{\text{SDS}}(\phi, x = g(\psi)) = \mathbb{E}_{t, \varepsilon}\!\left[w(t)\,\big(\hat{\varepsilon}_\phi(x_t;\, y, t) - \varepsilon\big)\,\frac{\partial x}{\partial \psi}\right].$$

Notice the crucial trick: differentiating the diffusion loss literally would require backpropagating through the U-Net Jacobian $\partial \hat{\varepsilon}_\phi / \partial x_t$ (expensive and poorly conditioned at high noise). Poole et al. proved that **omitting the U-Net Jacobian** yields an effective gradient matching the KL divergence between the rendered distribution and the 2D diffusion prior — intuitively, the 2D denoiser tells every rendered pixel which direction makes the view look more like prompt $y$, and the differentiable renderer propagates those 2D pushes into consistent 3D geometry.

In practice, SDS requires very large CFG scales (e.g. $w = 100$) to avoid blurry mode-averaged geometry, which can introduce oversaturated colours and multi-face ("Janus") artefacts when the 2D model lacks explicit 3D camera awareness. Modern 3D pipelines therefore combine multi-view diffusion models (generating 4–6 consistent views simultaneously) with fast feed-forward 3DGS reconstruction.

## Generative interactive world models: Genie

Video generators ([Chapter 18](18-video-systems.md)) produce passive clips from a single prompt. A **world model** goes one step further: given the current frame(s) and a **user action** $a_t$ (move left, jump, turn camera), it predicts the next state of an interactive environment frame by frame.

**Genie** [[bruce2024genie]](../references.md#bruce2024genie) demonstrated that interactive playable worlds can be learned *unsupervised* from internet gameplay videos without ground-truth action labels. Its architecture has three components:

1. **Spatio-temporal video tokeniser:** compresses video frames into discrete tokens $z_{1:T}$.
2. **Latent action model:** infers a discrete latent action $a_t \in \{1, \dots, A\}$ explaining the transition between $x_t$ and $x_{t+1}$ during training (with $A = 8$ small enough to force the bottleneck to capture player controls).
3. **Dynamics model:** a MaskGIT-style spatio-temporal Transformer predicting $z_{t+1}$ given past tokens $z_{1:t}$ and latent action $a_t$.

At inference, the human player supplies actions $a_t$ directly via keyboard controls, turning any single prompt image into an interactive simulated world.

## Summary

- **NeRF** represents 3D scenes as continuous radiance fields rendered by differentiable volume integration; **3D Gaussian Splatting** uses explicit rasterisable 3D Gaussians for real-time differentiable rendering.
- **Score Distillation Sampling (SDS)** optimises 3D parameters using a frozen 2D diffusion model's noise residual $(\hat{\varepsilon}_\phi - \varepsilon)\frac{\partial x}{\partial \psi}$, bypassing the U-Net Jacobian.
- **World models** such as **Genie** pair video tokenisation with unsupervised latent action discovery and autoregressive dynamics to simulate interactive environments.

## Exercises

**Exercise 24.1.** In discrete NeRF volume rendering over segments of length $\delta_i$ with density $\sigma_i$, each segment has opacity $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ and transmittance $T_i = \prod_{j < i} (1 - \alpha_j)$. For a 2-segment ray with $\alpha_1 = 0.5, c_1 = 1.0$ and $\alpha_2 = 0.8, c_2 = 0.2$, compute the rendered colour $C = \sum_i T_i \alpha_i c_i$.

<details>
<summary>Solution</summary>

- Segment 1: $T_1 = 1$, weight $w_1 = T_1 \alpha_1 = 0.5$.
- Segment 2: $T_2 = 1 - \alpha_1 = 0.5$, weight $w_2 = T_2 \alpha_2 = 0.5 \cdot 0.8 = 0.4$.

Rendered colour: $C = 0.5(1.0) + 0.4(0.2) = 0.58$ (with $1 - 0.5 - 0.4 = 0.1$ remaining transmittance to the background).

</details>

**Exercise 24.2.** Explain why omitting the U-Net Jacobian $\partial \hat{\varepsilon}_\phi / \partial x_t$ in SDS saves both memory and stability during 3D optimisation.

<details>
<summary>Solution</summary>

1. **Memory & speed:** backpropagating through a billion-parameter U-Net/DiT would require storing all intermediate activations of the frozen 2D model at every optimisation step.
2. **Stability:** the U-Net Jacobian is noisy and ill-conditioned at small/large noise levels; omitting it turns the update into a clean score-residual push proportional to $\nabla_x \log p_t(x \mid y) - \nabla_x \log q_t(x)$.

</details>
