# 23. Preference Alignment & Test-Time Scaling

Pretraining on web-scale image–caption pairs teaches a diffusion or flow model what *plausible* images look like, not necessarily what *humans prefer* (clean anatomy, crisp typography, aesthetic composition, exact counting). Just as large language models undergo post-training alignment (RLHF, DPO) and inference-time search, modern visual generators now rely on **reinforcement learning fine-tuning (DDPO)**, **direct preference optimisation (Diffusion-DPO)**, and **inference-time scaling**.

## Reinforcement learning for diffusion: DDPO

**DDPO (Denoising Diffusion Policy Optimisation)** [[black2024ddpo]](../references.md#black2024ddpo) formulates the entire $T$-step reverse diffusion chain as a finite-horizon **Markov Decision Process (MDP)**:

- **State:** $s_t = (c, t, x_t)$.
- **Action:** the next denoised sample $a_t = x_{t-1}$, drawn from the stochastic Gaussian policy $\pi_\theta(x_{t-1} \mid x_t, c) = p_\theta(x_{t-1} \mid x_t, c)$.
- **Reward:** $0$ at all intermediate steps, and $R(x_0, c)$ at $t = 0$ (e.g., an aesthetic scorer, VLM prompt-alignment reward, or JPEG compressibility).

Because each reverse transition $p_\theta(x_{t-1} \mid x_t, c)$ is a tractable Gaussian, its exact log-probability $\log p_\theta(x_{t-1} \mid x_t, c)$ is known in closed form! DDPO therefore applies clipped Proximal Policy Optimisation (PPO) directly across denoising steps:

$$\mathcal{J}_{\text{DDPO}}(\theta) = \mathbb{E}\!\left[\sum_{t=1}^T \min\!\Big(r_t(\theta)\,\hat{A},\; \mathrm{clip}\big(r_t(\theta), 1 - \epsilon, 1 + \epsilon\big)\,\hat{A}\Big)\right], \qquad r_t(\theta) = \frac{p_\theta(x_{t-1} \mid x_t, c)}{p_{\theta_{\text{old}}}(x_{t-1} \mid x_t, c)},$$

where $\hat{A}$ is the per-prompt normalised reward advantage. DDPO can optimise arbitrary non-differentiable rewards, though like all RL it requires careful KL regularisation to avoid **reward hacking** (exploiting quirks of the reward model while degrading realism).

## Direct Preference Optimisation: Diffusion-DPO

Training a separate reward model and running on-policy RL is complex. **Diffusion-DPO** [[wallace2024dpo]](../references.md#wallace2024dpo) adapts DPO directly to offline human preference datasets $\{(c, x_0^w, x_0^l)\}$, where $x_0^w$ is the preferred ("winner") image and $x_0^l$ is the dispreferred ("loser") image for prompt $c$.

The ideal DPO objective maximises the log-likelihood margin between $x_0^w$ and $x_0^l$ relative to a frozen reference model $p_{\text{ref}}$:

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}\!\left[\log \sigma\!\left(\beta \log\frac{p_\theta(x_0^w \mid c)}{p_{\text{ref}}(x_0^w \mid c)} - \beta \log\frac{p_\theta(x_0^l \mid c)}{p_{\text{ref}}(x_0^l \mid c)}\right)\right].$$

Because exact $\log p_\theta(x_0)$ is intractable for diffusion, Wallace et al. substitute the diffusion ELBO and apply Jensen's inequality, yielding a remarkably clean denoising-loss margin:

$$\mathcal{L}_{\text{Diff-DPO}}(\theta) = -\mathbb{E}_{(x_0^w, x_0^l, c),\, t,\, \varepsilon^w,\, \varepsilon^l}\!\left[\log \sigma\!\left(-\beta T \omega(\lambda_t)\Big[\big(\|\varepsilon^w - \varepsilon_\theta(x_t^w)\|^2 - \|\varepsilon^w - \varepsilon_{\text{ref}}(x_t^w)\|^2\big) - \big(\|\varepsilon^l - \varepsilon_\theta(x_t^l)\|^2 - \|\varepsilon^l - \varepsilon_{\text{ref}}(x_t^l)\|^2\big)\Big]\right)\right].$$

Intuitively: *reduce denoising error on the preferred image more than the reference model does, while allowing denoising error on the dispreferred image to increase relative to the reference.* Diffusion-DPO requires no reward model and no sampling during training, making it standard in post-training pipelines for SDXL, SD3, and FLUX.

**Worked example.** Suppose $\beta T \omega = 2.0$, and the model improves squared denoising error over the reference by $-0.15$ on the winner ($x^w$) while worsening by $+0.10$ on the loser ($x^l$). The bracketed difference is $(-0.15) - (+0.10) = -0.25$, so the sigmoid argument is $-2.0 \cdot (-0.25) = +0.50$, giving $\sigma(0.50) \approx 0.622$ and loss $-\ln(0.622) \approx 0.474$ (versus $\ln 2 \approx 0.693$ at initialisation when $\theta = \theta_{\text{ref}}$).

## Inference-time scaling for diffusion

Increasing the number of ODE/SDE denoising steps saturates quickly (beyond ~30–50 steps, image quality barely improves). Ma et al. [[ma2025scaling]](../references.md#ma2025scaling) asked whether spending **extra compute at inference time** in a *different* way — searching over the initial noise $x_T$ and intermediate trajectories guided by a **verifier** $V(x_0, c)$ — unlocks continued scaling:

- **Best-of-$N$ (random noise search):** draw $N$ independent seeds $x_T^{(1)}, \dots, x_T^{(N)}$, generate $N$ images, and pick $\arg\max_i V(x_0^{(i)}, c)$.
- **Zero-order / local noise search:** start from the best candidate seeds and perturb them slightly in noise space (exploiting the smooth latent geometry of deterministic ODEs) to find higher-reward neighbours.
- **Search over paths:** branch intermediate noisy latents $x_t$ into multiple stochastic continuations and prune low-scoring branches using $\hat{x}_0$ previews.

Remarkably, inference-time search allows a smaller generator (e.g. a 2B model with $N = 8$ candidates and a VLM verifier) to match or surpass a much larger single-pass model on compositional prompts — mirroring test-time compute scaling in reasoning LLMs.

## Summary

- **DDPO** treats reverse diffusion as an MDP and applies PPO to optimise arbitrary black-box rewards via closed-form Gaussian transition log-probabilities.
- **Diffusion-DPO** aligns generators offline from preference pairs by widening the denoising-error margin between preferred and dispreferred images relative to a frozen reference model.
- **Inference-time scaling** moves beyond adding denoising steps, using verifiers to search over initial noise seeds and branching trajectories for sustained quality gains.

## Exercises

**Exercise 23.1.** Verify that at initialisation ($\theta = \theta_{\text{ref}}$), the Diffusion-DPO loss equals $\ln 2 \approx 0.693$ regardless of $\beta$.

<details>
<summary>Solution</summary>

When $\theta = \theta_{\text{ref}}$, both differences $\|\varepsilon^w - \varepsilon_\theta\|^2 - \|\varepsilon^w - \varepsilon_{\text{ref}}\|^2$ and $\|\varepsilon^l - \varepsilon_\theta\|^2 - \|\varepsilon^l - \varepsilon_{\text{ref}}\|^2$ are identically $0$. Thus the argument of $\sigma$ is $0$, $\sigma(0) = \frac{1}{2}$, and $-\log \frac{1}{2} = \ln 2 \approx 0.693$.

</details>

**Exercise 23.2.** Why can DDPO only be applied to a *stochastic* sampler (nonzero $\sigma_t > 0$) rather than a purely deterministic DDIM ODE ($\sigma_t = 0$)?

<details>
<summary>Solution</summary>

Policy gradients require a finite, differentiable log-probability $\log p_\theta(x_{t-1} \mid x_t, c)$ over actions. When $\sigma_t = 0$, the transition collapses to a Dirac delta whose log-density is undefined (infinite), making likelihood ratios $r_t(\theta)$ ill-defined.

</details>

**Exercise 23.3.** Under Best-of-$N$ inference-time scaling, if a single sample satisfies a complex compositional prompt with probability $p = 0.25$ and an ideal verifier identifies valid samples perfectly, how many candidates $N$ are needed to achieve at least a $90\%$ success rate?

<details>
<summary>Solution</summary>

The probability that *all* $N$ independent samples fail is $(1 - 0.25)^N = 0.75^N$. Requiring $1 - 0.75^N \ge 0.90 \iff 0.75^N \le 0.10 \iff N \ge \frac{\ln 0.10}{\ln 0.75} \approx \frac{-2.303}{-0.2877} \approx 8.004$, so **$N = 9$** candidates suffice.

</details>
