# 15. Flow Matching

At the end of [Chapter 11](11-score-sde.md) we asked a natural question: *if sampling a trained diffusion model ultimately integrates a deterministic ODE, why learn the velocity field indirectly through scores along a curved VP noise schedule, instead of learning a velocity field directly along simple straight paths?* **Flow matching** [[lipman2023]](../references.md#lipman2023), [[liu2023rectified]](../references.md#liu2023rectified), [[albergo2023]](../references.md#albergo2023) does exactly that. The result is a one-line simulation-free regression objective that now trains most frontier image and video generators (SD3, FLUX, Lumina, Wan) [[lipman2024guide]](../references.md#lipman2024guide), [[holderrieth2025]](../references.md#holderrieth2025).

**Time convention in this chapter:** **$t = 0$ is noise** ($x_0 \sim \mathcal{N}(0, \mathbf{I})$) and **$t = 1$ is data** ($x_1 \sim p_{\text{data}}$). (Diffusion chapters used the reverse convention $t = 0$ data, $t = T$ noise.)

## Continuous normalising flows and simulation-free training

A velocity field $v : \mathbb{R}^d \times [0, 1] \to \mathbb{R}^d$ defines an ODE $\mathrm{d}x/\mathrm{d}t = v(x, t)$ that transports $p_0 = \mathcal{N}(0, \mathbf{I})$ to a path of densities $p_t$ governed by the continuity equation $\partial_t p_t + \nabla \cdot (p_t v) = 0$ ([Chapter 6](06-ode-sde.md)). A neural velocity field $v_\theta$ trained to reach $p_1 = p_{\text{data}}$ is a **Continuous Normalising Flow (CNF)** [[chen2018node]](../references.md#chen2018node). Training CNFs by maximum likelihood requires simulating the ODE and estimating $\nabla \cdot v_\theta$ at every training step — far too slow at scale. Flow matching eliminates simulation entirely by regressing $v_\theta$ onto a target velocity field $u_t$:

$$\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}[0,1],\; x \sim p_t}\big\|v_\theta(x, t) - u_t(x)\big\|^2.$$

## Conditional paths and marginal velocity

We do not know $p_t$ or $u_t$ analytically, so — just as in denoising score matching — we condition on a single data point $x_1$.

### Straight conditional paths

For a fixed pair $(x_0, x_1)$ with $x_0 \sim \mathcal{N}(0, \mathbf{I})$, the simplest path connecting them is a straight line:

$$x_t = (1 - t)\,x_0 + t\,x_1, \qquad p_t(x \mid x_1) = \mathcal{N}\big(x;\; t x_1,\; (1 - t)^2 \mathbf{I}\big).$$

Its **conditional velocity** is constant along the entire path:

$$\frac{\mathrm{d}x_t}{\mathrm{d}t} = x_1 - x_0 \qquad \Longleftrightarrow \qquad u_t(x \mid x_1) = \frac{x_1 - x}{1 - t}.$$

**Worked example.** Take $x_0 = -1, x_1 = 3$ in 1D. Along the straight path, velocity is constant $v = 4$, so even a **single** Euler step ($-1 + 1 \cdot 4 = 3$) or four steps ($-1 \to 0 \to 1 \to 2 \to 3$) hits $x_1 = 3$ with **zero error**. By contrast, along a diffusion-style circular arc $x_t = \cos(\frac{\pi t}{2})x_0 + \sin(\frac{\pi t}{2})x_1$, the velocity varies ($4.71, 4.96, 4.44, 3.26$ at $t = 0, 0.25, 0.5, 0.75$): 4 Euler steps overshoot to $3.34$ (error $0.34$), and 1 step overshoots to $3.71$.

<Demo name="PairEuler" title="Euler integration on one pair: straight path vs. circular arc" :slide="42">
Compare Euler integration along a straight linear path (exact in 1 step) versus a curved trigonometric diffusion path for a single noise–data pair.
</Demo>

### Marginal path and marginal velocity

Averaging over $x_1 \sim p_{\text{data}}$ defines the marginal path $p_t(x) = \int p_t(x \mid x_1)p_{\text{data}}(x_1)\,\mathrm{d}x_1$ connecting $p_0 = \mathcal{N}(0, \mathbf{I})$ to $p_1 = p_{\text{data}}$. Define the **marginal velocity** as the posterior expectation of conditional velocities:

$$u_t(x) = \int u_t(x \mid x_1)\,\frac{p_t(x \mid x_1)p_{\text{data}}(x_1)}{p_t(x)}\,\mathrm{d}x_1 = \mathbb{E}\big[x_1 - x_0 \mid x_t = x\big].$$

**Proposition.** *The marginal velocity $u_t$ generates the marginal path $p_t$ (i.e. satisfies $\partial_t p_t + \nabla \cdot (p_t u_t) = 0$).*

*Proof.* Each conditional pair satisfies $\partial_t p_t(x \mid x_1) + \nabla \cdot \big(p_t(x \mid x_1)\,u_t(x \mid x_1)\big) = 0$. Multiply by $p_{\text{data}}(x_1)$ and integrate over $x_1$:

$$\partial_t p_t(x) + \nabla \cdot \left(\int p_t(x \mid x_1)\,u_t(x \mid x_1)\,p_{\text{data}}(x_1)\,\mathrm{d}x_1\right) = 0.$$

By definition of $u_t(x)$, the integral in parentheses is $p_t(x)\,u_t(x)$. $\blacksquare$

## The Conditional Flow Matching theorem

Regress $v_\theta$ directly onto the trivial conditional velocity $x_1 - x_0$:

$$\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}[0,1],\; x_0 \sim \mathcal{N}(0,\mathbf{I}),\; x_1 \sim p_{\text{data}}}\Big\|v_\theta\big((1 - t)x_0 + t x_1,\; t\big) - (x_1 - x_0)\Big\|^2.$$

**Theorem (Conditional Flow Matching, Lipman et al. [[lipman2023]](../references.md#lipman2023)).** *$\nabla_\theta \mathcal{L}_{\text{FM}}(\theta) = \nabla_\theta \mathcal{L}_{\text{CFM}}(\theta)$.*

*Proof.* Identical in structure to Denoising Score Matching ([Chapter 11](11-score-sde.md)). Expanding both squares for fixed $t$: the $\|v_\theta\|^2$ expectations agree because the $x$-marginal of $p_{\text{data}}(x_1)p_t(x \mid x_1)$ is $p_t(x)$; the target-norm terms do not depend on $\theta$; and the cross terms match identically:

$$\mathbb{E}_{p_t(x)}\langle v_\theta(x), u_t(x)\rangle = \int v_\theta(x)^\top \left(\int u_t(x \mid x_1)\,\frac{p_t(x \mid x_1)p_{\text{data}}(x_1)}{p_t(x)}\,\mathrm{d}x_1\right) p_t(x)\,\mathrm{d}x = \mathbb{E}_{x_1, x_t}\langle v_\theta(x), u_t(x \mid x_1)\rangle.$$

Thus $\mathcal{L}_{\text{FM}}$ and $\mathcal{L}_{\text{CFM}}$ differ only by a $\theta$-independent constant. $\blacksquare$

### Training and sampling algorithms

- **Training:** sample $x_1 \sim p_{\text{data}}$, $x_0 \sim \mathcal{N}(0, \mathbf{I})$, $t \sim \mathcal{U}[0, 1]$; set $x_t = (1 - t)x_0 + t x_1$; take a gradient step on $\|v_\theta(x_t, t) - (x_1 - x_0)\|^2$.
- **Sampling ($K$ Euler steps):** draw $x \sim \mathcal{N}(0, \mathbf{I})$; for $k = 0, \dots, K - 1$, update $x \leftarrow x + \frac{1}{K}\,v_\theta(x, k/K)$.

No noise schedule, no $\bar{\alpha}_t$, no posterior derivation, no ELBO.

## What the optimal velocity field looks like

At $t = 0$, $x_t = x_0$ is independent of $x_1$, so $u_0(x) = \mathbb{E}[x_1] - x$: every initial point moves straight toward the **dataset mean**. Consequently, a single Euler step ($K = 1$) collapses every sample onto $\mathbb{E}[x_1]$ — the exact analogue of 1-step DDIM shrinkage.

Even though every training pair is a straight line, random pairs cross each other. Because ODE trajectories cannot cross (Picard–Lindelöf, [Chapter 6](06-ode-sde.md)), the marginal velocity averages crossing lines and **curves** the resulting ODE paths (e.g. at $(x = 0, t = 0.5)$ between symmetric modes at $\pm 2$, crossing lines with velocities $+4$ and $-4$ average to $u = 0$).

![1D flow matching: crossing straight conditional training pairs (left) vs smooth non-crossing curved marginal ODE paths (right)](../figures/15-conditional-vs-marginal.svg)

![Learned 2D flow-matching velocity field on two-moons data evolving from t=0 to t=1](../figures/15-fm-velocity-field.svg)

## Diffusion and flow matching are one family

Consider any Gaussian interpolant $x_t = a_t x_1 + b_t x_0$ with $a_0 = 0, b_0 = 1, a_1 = 1, b_1 = 0$:

- **Flow matching (rectified flow):** $a_t = t$, $b_t = 1 - t$.
- **VP diffusion:** $a_t = \sqrt{\bar{\alpha}_{\tau(t)}}$, $b_t = \sqrt{1 - \bar{\alpha}_{\tau(t)}}$ (lying on the unit circle $a_t^2 + b_t^2 = 1$).

By Tweedie's formula, score $s = \nabla \log p_t(x)$, noise $\hat{x}_0 = -b_t s$, clean data $\hat{x}_1 = (x + b_t^2 s)/a_t$, and velocity $v = \dot{a}_t \hat{x}_1 + \dot{b}_t \hat{x}_0$ are exact linear transformations of one another:

$$v = \frac{\dot{a}_t}{a_t}\,x + \left(\frac{\dot{a}_t}{a_t}b_t^2 - \dot{b}_t b_t\right) s.$$

Three deep consequences follow immediately:

1. **CFG applies directly to velocity:** because $v$ is affine in $s$ with an $x$-term independent of $c$, $v_\varnothing + w(v_c - v_\varnothing)$ is algebraically identical to score-space CFG.
2. **Same transport map:** changing variables to $\bar{x} = x_t/b_t$ and $\lambda = a_t/b_t$ ($\sqrt{\mathrm{SNR}}$) yields $\mathrm{d}\bar{x}/\mathrm{d}\lambda = \mathbb{E}[x_1 \mid \lambda x_1 + x_0 = \bar{x}]$, completely independent of $(a_t, b_t)$ [[kingma2021vdm]](../references.md#kingma2021vdm)! Every Gaussian interpolant defines the **exact same noise-to-data map** under an ideal ODE — they differ only in time parameterisation and discretisation error at low step counts.
3. **Architecture-agnostic gain (SiT):** Ma et al. [[ma2024sit]](../references.md#ma2024sit) kept the DiT backbone unchanged and swapped DDPM for linear interpolant velocity prediction, improving FID at identical compute.

![Flow matching (Euler) vs diffusion (DDIM) sample quality from identical noise across step counts on 2D datasets](../figures/15-fm-vs-ddim-steps.svg)

<Demo name="FmCompare" title="DDIM vs. flow matching from the same noise (plus live browser training)" :slide="27">
Compare pretrained 2D DDIM and flow-matching trajectories starting from the exact same noise points, or click "Train v_θ from scratch" to run the 3-line CFM loop live in your browser.
</Demo>

> **Subtlety:** Only *conditional* training paths are straight; marginal ODE paths under independent $(x_0, x_1)$ coupling still curve. Truly straight marginal paths require breaking independent coupling — the subject of [Chapter 16](16-straight-paths.md).

## Summary

- Flow matching learns a velocity field $v_\theta(x, t)$ directly and generates by integrating $\mathrm{d}x/\mathrm{d}t = v_\theta(x, t)$ from $t = 0$ (noise) to $t = 1$ (data).
- Conditional Flow Matching proves that regressing onto straight-line velocities $x_1 - x_0$ has the exact same gradient as regressing onto the intractable marginal velocity $u_t(x) = \mathbb{E}[x_1 - x_0 \mid x_t = x]$.
- Diffusion and flow matching are members of one Gaussian-interpolant family; their ideal probability flow ODEs share the same transport map and differ mainly in time parameterisation and few-step discretisation error.

## Exercises

**Exercise 15.1.** Verify that along $x_t = (1 - t)x_0 + t x_1$, $(x_1 - x_t)/(1 - t) = x_1 - x_0$.

<details>
<summary>Solution</summary>

$x_1 - x_t = x_1 - (1 - t)x_0 - t x_1 = (1 - t)(x_1 - x_0)$. Dividing by $1 - t$ yields $x_1 - x_0$.

</details>

**Exercise 15.2.** Suppose the data distribution is a single point mass $p_{\text{data}} = \delta_m$. Find $p_t$, $u_t(x)$, and the ODE solution. Is a single Euler step exact?

<details>
<summary>Solution</summary>

$p_t = \mathcal{N}(tm, (1 - t)^2\mathbf{I})$ and $u_t(x) = (m - x)/(1 - t)$. The ODE solution is the straight line $x(t) = (1 - t)x_0 + tm$, and a single Euler step from $t = 0$ gives $x_0 + 1 \cdot u_0(x_0) = x_0 + (m - x_0) = m$ — exact!

</details>

**Exercise 15.3.** For 1D Gaussian data $x_1 \sim \mathcal{N}(m, s^2)$ and $x_0 \sim \mathcal{N}(0, 1)$, derive $u_t(x) = \mathbb{E}[x_1 - x_0 \mid x_t = x]$ and evaluate the case $m = 0, s = 1$.

<details>
<summary>Solution</summary>

$x_t$ has mean $tm$ and variance $V(t) = (1 - t)^2 + t^2 s^2$, while $\mathrm{Cov}(x_1 - x_0, x_t) = t s^2 - (1 - t)$ and $\mathbb{E}[x_1 - x_0] = m$. By Gaussian conditioning,

$$u_t(x) = m + \frac{t s^2 - (1 - t)}{(1 - t)^2 + t^2 s^2}\,(x - tm).$$

When $m = 0, s = 1$, $u_t(x) = \frac{2t - 1}{(1 - t)^2 + t^2}\,x$: even though $p_0 = p_1 = \mathcal{N}(0, 1)$, particles first contract inward ($t < \frac{1}{2}$), stop at $t = \frac{1}{2}$, and expand back out ($t > \frac{1}{2}$) — the geometric price of independent coupling.

</details>

**Exercise 15.4.** On the straight path $x_t = (1 - t)x_0 + t x_1$, write the velocity $v$ in terms of $\hat{x}_1$ and in terms of $\hat{x}_0$. At which endpoint is each parameterisation numerically ill-conditioned?

<details>
<summary>Solution</summary>

$v = (\hat{x}_1 - x_t)/(1 - t)$ amplifies $\hat{x}_1$ errors as $1/(1 - t)$ near $t \to 1$; $v = (x_t - \hat{x}_0)/t$ amplifies $\hat{x}_0$ errors as $1/t$ near $t \to 0$. Predicting $v$ directly avoids division near either endpoint.

</details>
