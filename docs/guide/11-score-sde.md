# 11. Score Matching, SDEs and Fast Samplers

In [Chapter 10](10-ddpm.md) we derived diffusion from a discrete variational lower bound. Remarkably, an entirely independent line of research — **score-based generative modelling** [[song2019]](../references.md#song2019) — arrives at the exact same network and loss. This chapter establishes that equivalence via **denoising score matching** and **Tweedie's formula**, lifts diffusion into continuous time via **reverse SDEs** and the **probability flow ODE** [[song2021sde]](../references.md#song2021sde), and derives fast deterministic samplers: **DDIM**, **EDM**, and **DPM-Solver** [[croitoru2023]](../references.md#croitoru2023), [[yang2023csur]](../references.md#yang2023csur).

## The score function and Langevin dynamics

For any differentiable density $p(x)$, its **score function** is the gradient of the log-density with respect to the data:

$$s(x) = \nabla_x \log p(x).$$

The score points uphill toward higher probability density and is independent of the intractable normalising constant $Z$. For a Gaussian $\mathcal{N}(\mu, \sigma^2\mathbf{I})$, $s(x) = -(x - \mu)/\sigma^2$; for a mixture, $s(x) = \sum_k w_k(x) s_k(x)$ weighted by posterior responsibilities $w_k(x)$.

Given $s(x)$, **Langevin dynamics** samples from $p(x)$ via

$$x_{k+1} = x_k + \frac{\eta}{2}\,\nabla_x \log p(x_k) + \sqrt{\eta}\,z_k, \qquad z_k \sim \mathcal{N}(0, \mathbf{I}).$$

This is the Euler–Maruyama discretisation of $\mathrm{d}x = \frac{1}{2}\nabla \log p\,\mathrm{d}t + \mathrm{d}W_t$, whose Fokker–Planck equation vanishes identically when $p_t = p$, making $p$ its stationary distribution.

In practice, naive Langevin at a single noise level fails for two reasons: (1) score estimates are inaccurate in low-density gaps between modes, and (2) chains mix slowly across low-density barriers, distorting relative mode weights. Song and Ermon [[song2019]](../references.md#song2019) solved both by estimating scores across a *ladder of noise levels* and running **annealed Langevin dynamics** from high noise (where modes overlap and mix freely) down to low noise.

![Learned score field at high vs low noise and mode-weight imbalance of single-level Langevin sampling](../figures/11-score-langevin.svg)

## Denoising score matching

How do we train a score network $s_\theta(\tilde{x}) \approx \nabla_{\tilde{x}} \log q_\sigma(\tilde{x})$ when we only have samples $x \sim p_{\text{data}}$?

**Theorem (Denoising score matching, Vincent [[vincent2011]](../references.md#vincent2011)).** *Let $x \sim p_{\text{data}}$, $\tilde{x} \sim q(\tilde{x} \mid x)$, and $q_\sigma(\tilde{x}) = \int q(\tilde{x} \mid x)p_{\text{data}}(x)\,\mathrm{d}x$. Then*

$$\mathbb{E}_{q_\sigma(\tilde{x})}\big\|s_\theta(\tilde{x}) - \nabla_{\tilde{x}}\log q_\sigma(\tilde{x})\big\|^2 = \mathbb{E}_{x,\tilde{x}}\big\|s_\theta(\tilde{x}) - \nabla_{\tilde{x}}\log q(\tilde{x} \mid x)\big\|^2 + C,$$

*where $C$ is independent of $\theta$.*

*Proof.* Expanding both squares gives identical $\|s_\theta\|^2$ terms and $\theta$-independent target norms. For the cross term, using $\nabla q_\sigma(\tilde{x}) = \int \nabla_{\tilde{x}} q(\tilde{x} \mid x)\,p_{\text{data}}(x)\,\mathrm{d}x$ and $\nabla q = q \nabla \log q$:

$$\mathbb{E}_{q_\sigma}\big[s_\theta^\top \nabla \log q_\sigma\big] = \int s_\theta(\tilde{x})^\top \nabla q_\sigma(\tilde{x})\,\mathrm{d}\tilde{x} = \iint s_\theta(\tilde{x})^\top \nabla_{\tilde{x}}\log q(\tilde{x} \mid x)\,q(\tilde{x} \mid x)p_{\text{data}}(x)\,\mathrm{d}x\,\mathrm{d}\tilde{x} = \mathbb{E}_{x,\tilde{x}}\big[s_\theta^\top \nabla_{\tilde{x}}\log q(\tilde{x} \mid x)\big]. \quad \blacksquare$$

For Gaussian corruption $\tilde{x} = x + \sigma\varepsilon$, the conditional score is $-\varepsilon/\sigma$, so the objective becomes $\mathbb{E}\|s_\theta(x + \sigma\varepsilon) + \varepsilon/\sigma\|^2$. Setting $s_\theta = -\varepsilon_\theta/\sigma$ recovers DDPM's noise-prediction MSE! Remember this proof template: *replacing an intractable marginal target with a tractable conditional target without changing the gradient* reappears verbatim in the Conditional Flow Matching theorem ([Chapter 15](15-flow-matching.md)).

## Tweedie's formula: noise, score, and clean data are equivalent

**Proposition (Tweedie's formula).** *If $x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon$ with marginal density $p_t$, then*

$$\mathbb{E}[x_0 \mid x_t] = \frac{x_t + (1 - \bar{\alpha}_t)\,\nabla \log p_t(x_t)}{\sqrt{\bar{\alpha}_t}}, \qquad \mathbb{E}[\varepsilon \mid x_t] = -\sqrt{1 - \bar{\alpha}_t}\,\nabla \log p_t(x_t).$$

*Proof.* Write $a = \sqrt{\bar{\alpha}_t}$, $b^2 = 1 - \bar{\alpha}_t$. Differentiating $p_t(x) = \int \mathcal{N}(x; a x_0, b^2\mathbf{I})\,p_{\text{data}}(x_0)\,\mathrm{d}x_0$ gives

$$\nabla p_t(x) = \int -\frac{x - a x_0}{b^2}\,\mathcal{N}(x; a x_0, b^2\mathbf{I})\,p_{\text{data}}(x_0)\,\mathrm{d}x_0 = p_t(x)\,\mathbb{E}\!\left[-\frac{x - a x_0}{b^2} \,\middle|\, x_t = x\right],$$

so $\nabla \log p_t(x) = -(x - a\,\mathbb{E}[x_0 \mid x])/b^2$, yielding both identities. $\blacksquare$

Consequently, every trained DDPM network $\varepsilon_\theta$ simultaneously gives the score and the MMSE denoiser:

$$s_\theta(x_t, t) = -\frac{\varepsilon_\theta(x_t, t)}{\sqrt{1 - \bar{\alpha}_t}}, \qquad \hat{x}_0 = \frac{x_t - \sqrt{1 - \bar{\alpha}_t}\,\varepsilon_\theta(x_t, t)}{\sqrt{\bar{\alpha}_t}}.$$

## Continuous-time SDEs and the probability flow ODE

Song et al. [[song2021sde]](../references.md#song2021sde) showed that DDPM is the discretisation of the **variance-preserving SDE (VP-SDE)**:

$$\mathrm{d}x = -\frac{1}{2}\beta(t)\,x\,\mathrm{d}t + \sqrt{\beta(t)}\,\mathrm{d}W_t.$$

By Anderson's theorem [[anderson1982]](../references.md#anderson1982), any forward SDE $\mathrm{d}x = f(x, t)\,\mathrm{d}t + g(t)\,\mathrm{d}W_t$ has an exact **reverse-time SDE** ($t : T \to 0$):

$$\mathrm{d}x = \big[f(x, t) - g(t)^2 \nabla_x \log p_t(x)\big]\mathrm{d}t + g(t)\,\mathrm{d}\bar{W}_t,$$

and by [Chapter 6](06-ode-sde.md), it also shares its exact marginal densities $p_t$ with the deterministic **probability flow ODE**:

$$\frac{\mathrm{d}x}{\mathrm{d}t} = f(x, t) - \frac{g(t)^2}{2}\nabla_x \log p_t(x).$$

Notice the relationship between the two: the reverse SDE is simply *the probability flow ODE plus a score-preserving Langevin noise term* ($\frac{g^2}{2}\nabla \log p_t$ drift plus $g\,\mathrm{d}\bar{W}_t$ noise), which explains why stochastic samplers can partially self-correct accumulated discretisation errors.

## DDIM: deterministic sampling in discrete time

Song, Meng, and Ermon [[song2021ddim]](../references.md#song2021ddim) observed that $\mathcal{L}_{\text{simple}}$ depends *only* on the marginals $q(x_t \mid x_0)$, not on whether the forward process is Markovian. Any reverse transition of the form

$$x_{t-1} = \sqrt{\bar{\alpha}_{t-1}}\,\hat{x}_0 + \sqrt{1 - \bar{\alpha}_{t-1} - \sigma_t^2}\,\varepsilon_\theta(x_t, t) + \sigma_t z$$

preserves the exact same marginals! Setting $\sigma_t^2 = \tilde{\beta}_t$ recovers stochastic DDPM; setting $\sigma_t = 0$ yields **DDIM (Denoising Diffusion Implicit Models)** — completely deterministic: *take the clean prediction $\hat{x}_0$ and re-noise it to level $t - 1$ along the predicted noise direction $\varepsilon_\theta$.*

### DDIM is Euler's method on the probability flow ODE

Defining scaled variables $\bar{x} = x / \sqrt{\bar{\alpha}}$ and $\sigma = \sqrt{(1 - \bar{\alpha})/\bar{\alpha}}$ turns the DDIM update ($\sigma_t = 0$) into

$$\bar{x}_{t-1} = \bar{x}_t + (\sigma_{t-1} - \sigma_t)\,\varepsilon_\theta(x_t, t),$$

which is literally one **Euler step** of $\mathrm{d}\bar{x}/\mathrm{d}\sigma = \varepsilon_\theta$!

**Worked example (few-step shrinkage).** Suppose $x_0 \sim \mathcal{N}(0, 1)$, where the exact score gives $\hat{x}_0 = \sqrt{\bar{\alpha}_t}x_t$ and $\hat{\varepsilon} = \sqrt{1 - \bar{\alpha}_t}x_t$. Writing $\bar{\alpha}_t = \cos^2\theta_t$, one DDIM step from $\theta_t$ to $\theta_s$ multiplies $x_t$ by $\cos(\theta_t - \theta_s)$. Stepping uniformly from $\pi/2$ to $0$ in $K$ steps shrinks the standard deviation to $\cos^K(\pi/(2K))$:

| Steps $K$ | $1$ | $2$ | $5$ | $10$ | $100$ |
|---|---|---|---|---|---|
| Output std | $0$ | $0.50$ | $0.78$ | $0.88$ | $0.99$ |

In one step, every sample collapses to the mean ($0$); as $K$ increases, the first-order Euler error vanishes linearly.

### Benefits of determinism

1. **Consistency & interpolation:** fixed $x_T$ maps deterministically to a unique image; interpolating in noise space smoothly interpolates images.
2. **Inversion:** integrating the ODE forward ($x_0 \to x_T$) encodes a real image back into noise for editing ([Chapter 21](21-editing-control.md)).
3. **Fewer steps:** on high-dimensional image models, DDIM reaches strong quality in 20–50 steps instead of 1000.

![100-step DDPM (jagged stochastic) vs DDIM (smooth non-crossing deterministic) trajectories from identical noise on two-moons](../figures/11-ddpm-vs-ddim-trajectories.svg)

## EDM and higher-order solvers (DPM-Solver)

### EDM preconditioning and Heun sampling

Karras et al. [[karras2022edm]](../references.md#karras2022edm) (**EDM**) decoupled the noise schedule, network preconditioning, and ODE solver:

- **$\sigma$-parameterisation:** $x = y + \sigma n$ directly in noise scale $\sigma \in [\sigma_{\min}, \sigma_{\max}]$, with probability flow ODE $\mathrm{d}x/\mathrm{d}\sigma = (x - D(x; \sigma))/\sigma$.
- **Preconditioning:** $D(x; \sigma) = c_{\text{skip}}(\sigma)\,x + c_{\text{out}}(\sigma)\,F_\theta(c_{\text{in}}(\sigma)\,x;\, c_{\text{noise}}(\sigma))$, smoothly blending $\varepsilon$-prediction at low noise ($c_{\text{skip}} \approx 1$) with $x_0$-prediction at high noise ($c_{\text{skip}} \approx 0$) so network inputs and targets always have unit variance.
- **Heun's second-order solver** on a $\rho = 7$ power-spaced $\sigma$ grid concentrated near low noise (default $N = 18$, i.e. 35 NFEs).

### DPM-Solver

**DPM-Solver** [[lu2022dpm]](../references.md#lu2022dpm) exploits the **semi-linear** structure of the probability flow ODE: integrating the linear drift analytically in log-SNR coordinates and applying second- or third-order Taylor approximations only to the nonlinear network term (**exponential integrators**). In 10–20 NFEs, DPM-Solver++ matches 50–100-step DDIM.

## Bridge to flow matching

The probability flow ODE turns every trained diffusion model into a continuous normalising flow whose velocity field is obtained indirectly through the score. This begs a simple question: *if sampling ultimately integrates an ODE, why not learn the velocity field directly along straighter paths?* That is **flow matching** ([Chapter 15](15-flow-matching.md)).

## Summary

- Score matching eliminates the normalising constant; denoising score matching proves that regressing onto conditional Gaussian scores learns the true noisy marginal score.
- Tweedie's formula unifies $\varepsilon_\theta$, score $s_\theta = -\varepsilon_\theta/\sqrt{1-\bar{\alpha}_t}$, and clean prediction $\hat{x}_0$.
- Continuous-time DDPM is the VP-SDE; its reverse SDE equals the probability flow ODE plus a stationary Langevin correction.
- DDIM is Euler's method on the probability flow ODE; EDM (preconditioning + Heun) and DPM-Solver (exponential integrators) reduce sampling to 10–35 NFEs.

## Exercises

**Exercise 11.1.** Compute the score $s(x)$ of the 1D mixture $p(x) = \frac{1}{2}\mathcal{N}(-2, 1) + \frac{1}{2}\mathcal{N}(2, 1)$ and evaluate it at $x = 0$, $x = 2$, and $x = 5$.

<details>
<summary>Solution</summary>

$s(x) = w_-(x)(-(x+2)) + w_+(x)(-(x-2))$ where $w_\pm(x) \propto e^{-(x \mp 2)^2/2}$.
- $x = 0$: by symmetry $w_\pm = \frac{1}{2}$, so $s(0) = \frac{1}{2}(-2) + \frac{1}{2}(2) = 0$.
- $x = 2$: $w_-/w_+ = e^{-8} \approx 3.35 \times 10^{-4}$, so $s(2) \approx w_-(-4) \approx -0.0013$.
- $x = 5$: $w_-$ is negligible, so $s(5) \approx -(5 - 2) = -3$.

</details>

**Exercise 11.2.** Show that setting $\sigma_t^2 = \tilde{\beta}_t$ in the DDIM update recovers the exact DDPM posterior mean from [Chapter 10](10-ddpm.md).

<details>
<summary>Solution</summary>

Using $1 - \bar{\alpha}_t - \beta_t = \alpha_t(1 - \bar{\alpha}_{t-1})$, we have $1 - \bar{\alpha}_{t-1} - \tilde{\beta}_t = (1 - \bar{\alpha}_{t-1})\frac{\alpha_t(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t}$, whose square root is $\frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{\sqrt{1 - \bar{\alpha}_t}}$. Substituting $\varepsilon = (x_t - \sqrt{\bar{\alpha}_t}x_0)/\sqrt{1 - \bar{\alpha}_t}$ yields the $x_t$ coefficient $\frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t}$ and the $x_0$ coefficient $\sqrt{\bar{\alpha}_{t-1}}\big(1 - \frac{\alpha_t(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t}\big) = \frac{\sqrt{\bar{\alpha}_{t-1}}\beta_t}{1 - \bar{\alpha}_t}$, matching $\tilde{\mu}_t$ identically.

</details>

**Exercise 11.3.** For $x_0 \sim \mathcal{N}(0, 1)$ under the VP-SDE, verify that the probability flow ODE velocity is identically $0$. Why does a finite-step DDIM update still shrink points toward $0$?

<details>
<summary>Solution</summary>

With $f = -\frac{1}{2}\beta x$, $g^2 = \beta$, and $\nabla\log p_t(x) = -x$, the probability flow velocity is $-\frac{1}{2}\beta x - \frac{1}{2}\beta(-x) = 0$. DDIM, however, takes finite Euler steps in the scaled coordinate $\bar{x} = x/\sqrt{\bar{\alpha}}$ where $\mathrm{d}\bar{x}/\mathrm{d}\sigma = \hat{\varepsilon}$ is nonzero and curved; freezing $\hat{\varepsilon}$ over a finite step $\Delta\theta$ introduces the truncation factor $\cos\Delta\theta < 1$, which vanishes only as $\Delta\theta \to 0$.

</details>

**Exercise 11.4.** For $x_0 \sim \mathcal{N}(0, s^2)$ with $x_t = a x_0 + b\varepsilon$ ($a = \sqrt{\bar{\alpha}}, b = \sqrt{1-\bar{\alpha}}$), compute $\mathbb{E}[x_0 \mid x_t]$ both by Gaussian conditioning ([Chapter 2](02-probability.md)) and by Tweedie's formula, verifying they match.

<details>
<summary>Solution</summary>

$\mathrm{Var}[x_t] = a^2 s^2 + b^2$ and $\mathrm{Cov}[x_0, x_t] = a s^2$, so Gaussian conditioning gives $\mathbb{E}[x_0 \mid x_t] = \frac{a s^2}{a^2 s^2 + b^2} x_t$. By Tweedie's formula, $\nabla \log p_t(x_t) = -x_t/(a^2 s^2 + b^2)$, so

$$\frac{1}{a}\left(x_t - \frac{b^2 x_t}{a^2 s^2 + b^2}\right) = \frac{1}{a}\cdot\frac{a^2 s^2 x_t}{a^2 s^2 + b^2} = \frac{a s^2}{a^2 s^2 + b^2} x_t.$$

</details>
