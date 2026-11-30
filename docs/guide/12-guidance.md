# 12. Conditional Generation and Guidance

Unconditional diffusion generates "some" sample from $p_{\text{data}}$. In practice we want control — generating an image matching a class label or a text **prompt** $c$. This chapter explains how conditioning enters a diffusion network and derives **classifier-free guidance (CFG)** [[ho2022cfg]](../references.md#ho2022cfg), the workhorse mechanism that makes modern text-to-image models follow prompts faithfully. We also prove why its popular Bayesian interpretation is only approximate, measure its exact overshoot on an analytic example, and review modern practical fixes.

## Conditional diffusion

To model $p(x \mid c)$, we simply feed the condition $c$ into the denoising network alongside $(x_t, t)$:

$$\mathcal{L}(\theta) = \mathbb{E}_{(x_0, c) \sim p_{\text{data}},\; t,\; \varepsilon}\big\|\varepsilon - \varepsilon_\theta(x_t, t, c)\big\|^2.$$

Class labels are embedded and added to the timestep embedding (or injected via adaLN in [Chapter 14](14-dit.md)); text prompts are encoded into token sequences and injected via cross-attention ([Chapter 13](13-latent-diffusion.md)). Everything from [Chapter 11](11-score-sde.md) carries over unchanged: $\varepsilon_\theta(x_t, t, c)$ learns the conditional score $-\sqrt{1 - \bar{\alpha}_t}\,\nabla_x \log p_t(x_t \mid c)$.

Yet pure conditional sampling ($p(x \mid c)$) often produces weak prompt adherence: the tails of $p(x \mid c)$ contain ambiguous or poorly aligned images that still get sampled frequently. We want to steer sampling toward the high-confidence core of $c$, trading some diversity for sharper fidelity.

## Classifier guidance

Applying Bayes' rule $p_t(x \mid c) = p_t(c \mid x)p_t(x)/p(c)$ and differentiating $\log p_t(x \mid c)$ with respect to $x$ gives

$$\nabla_x \log p_t(x \mid c) = \nabla_x \log p_t(x) + \nabla_x \log p_t(c \mid x).$$

Dhariwal and Nichol [[dhariwal2021]](../references.md#dhariwal2021) proposed amplifying the classifier gradient by a **guidance scale** $w > 1$:

$$\tilde{s}(x_t, c) = \nabla_x \log p_t(x_t) + w\,\nabla_x \log p_t(c \mid x_t).$$

Although effective, classifier guidance requires training a separate noise-aware classifier $p_\phi(c \mid x_t, t)$ and is vulnerable to adversarial-like classifier gradients.

## Classifier-free guidance (CFG)

Ho and Salimans [[ho2022cfg]](../references.md#ho2022cfg) eliminated the external classifier completely. Rearranging Bayes' rule expresses the implicit classifier gradient as the difference of two scores:

$$\nabla_x \log p_t(c \mid x) = \nabla_x \log p_t(x \mid c) - \nabla_x \log p_t(x).$$

A single network can learn *both* scores simply by randomly dropping the condition $c$ (replacing it with a null token $\varnothing$ with probability $10\text{--}20\%$ during training). At sampling time, we linearly extrapolate from the unconditional prediction toward the conditional one:

$$\tilde{\varepsilon} = \varepsilon_\theta(x_t, t, \varnothing) + w\,\big(\varepsilon_\theta(x_t, t, c) - \varepsilon_\theta(x_t, t, \varnothing)\big).$$

- $w = 0$: unconditional generation.
- $w = 1$: standard conditional generation.
- $w > 1$: exaggerates the direction specific to $c$ (e.g., Stable Diffusion 1.5 defaults to $w = 7.5$).

**Worked example.** For a single coordinate with $\varepsilon_\varnothing = 0.20$, $\varepsilon_c = 0.50$, and $w = 7.5$: $\tilde{\varepsilon} = 0.20 + 7.5(0.50 - 0.20) = 2.45$. Extrapolation pushes far outside the interval $[0.20, 0.50]$, which is both the source of CFG's crispness and its artefacts at very large $w$.

Replacing $\varnothing$ with an unwanted text description $c_{\text{neg}}$ yields **negative prompting**: $\tilde{\varepsilon} = \varepsilon_{\text{neg}} + w(\varepsilon_c - \varepsilon_{\text{neg}})$, steering toward $c$ and away from $c_{\text{neg}}$. The computational cost of CFG is two forward passes per step (batched together in practice).

## Bayesian interpretation and its limits

In the clean limit $t \to 0$, $\tilde{s}$ is the exact score of the sharpened distribution

$$\tilde{p}_w(x \mid c) \propto p(x)\,p(c \mid x)^w.$$

Raising $p(c \mid x)$ to the power $w > 1$ concentrates probability mass where the implicit classifier is most confident — increasing fidelity at the cost of diversity.

> **Important caveat:** At intermediate noise levels $t > 0$, $p_t(x)\,p_t(c \mid x)^w$ is **not** the noisy marginal of $p(x_0)\,p(c \mid x_0)^w$, because exponentiation does not commute with Gaussian convolution:
> $$p_t(x)\,p_t(c \mid x)^w \not\propto \int \mathcal{N}\big(x; \sqrt{\bar{\alpha}_t}x_0, (1 - \bar{\alpha}_t)\mathbf{I}\big)\,p(x_0)\,p(c \mid x_0)^w\,\mathrm{d}x_0.$$
> CFG is therefore a heuristic sampler rather than an exact sampler of $\tilde{p}_w$.

### Analytic overshoot check

On a 1D two-class Gaussian mixture $p(x \mid c = \pm 1) = \mathcal{N}(\pm 1, 0.6^2)$ with exact closed-form conditional and unconditional flow velocities (zero network error, 2000 Euler steps, $200{,}000$ samples):

| Scale | Target $\tilde{p}_w$ mean | Target std | CFG sample mean | CFG sample std |
|---|---|---|---|---|
| $w = 1$ | $1.000$ | $0.600$ | $1.000$ | $0.600$ |
| $w = 3$ | $1.111$ | $0.522$ | $1.630$ | $0.379$ |
| $w = 7$ | $1.176$ | $0.488$ | $2.243$ | $0.308$ |

At $w = 1$, CFG matches the exact conditional distribution. At $w = 7$, CFG overshoots the target mean by more than a full unit ($2.243$ vs. $1.176$) and shrinks spread to two-thirds of the target.

![1D analytic CFG comparison: exact target p(x)p(c|x)^w (blue) vs CFG samples (orange) at w=1, 3, 7](../figures/12-cfg-analytic.svg)

## Fidelity vs. diversity in 2D and real images

On a 2D three-class Gaussian benchmark ($\sigma = 0.65$, centres at radius $1.3$):

| Metric | $w = 0$ | $w = 1$ | $w = 3$ | $w = 7.5$ |
|---|---|---|---|---|
| Fidelity: mean $p(c=0 \mid x)$ | $0.34$ | $0.90$ | $1.00$ | $1.00$ |
| Spread $\hat{\sigma}/\sigma$ | $1.68$ | $0.96$ | $0.69$ | $0.48$ |
| Mean $y$ (true centre: $1.3$) | $0.01$ | $1.30$ | $2.16$ | $3.15$ |

At $w = 7.5$, samples are pushed $1.85$ units *past* the true class centre — away from the competing classes, into empty regions never seen during training. In image models, this overshoot shows up as oversaturated colours, harsh contrast, and near-duplicate compositions.

![2D three-class CFG sweep showing samples pushed away from competing classes as w increases](../figures/12-cfg-toy.svg)

<Demo name="CfgDemo" title="2D classifier-free guidance: fidelity vs. diversity" :slide="38">
Sweep the guidance scale $w$ on the 3-class 2D model and hover to inspect the unconditional, conditional, and guided score vectors $-\varepsilon_\varnothing$, $-\varepsilon_c$, and $-\tilde{\varepsilon}$.
</Demo>

<Demo name="CfgGrid" title="Real Stable Diffusion CFG scale sweep from the same noise" :slide="18">
Compare real Stable Diffusion outputs from identical initial noise across $w = 0, 1, 3, 7.5, 15$: prompt adherence sharpens first, then colours oversaturate at high $w$.
</Demo>

## Practical refinements to CFG

- **Guidance interval** [[kynkaanniemi2024]](../references.md#kynkaanniemi2024): applying CFG only across intermediate noise levels preserves compositional diversity at high noise while sharpening details in the middle regime, improving both FID and visual quality.
- **Dynamic thresholding** (Imagen [[saharia2022imagen]](../references.md#saharia2022imagen)): clipping $\hat{x}_0$ to a high percentile (e.g. $99.5\%$) and rescaling prevents extreme pixel values at high $w$ (importantly, $\tilde{\varepsilon}$ must be recomputed from the clipped $\hat{x}_0$ to remain consistent).
- **CFG-rescale** [[lin2024]](../references.md#lin2024): rescaling the guided prediction's standard deviation back toward the conditional prediction's standard deviation and blending ($\phi \approx 0.7$) curbs oversaturation.
- **Guidance distillation** [[meng2023distill]](../references.md#meng2023distill): training a student network that takes $w$ as an explicit input to mimic $\varepsilon_\varnothing + w(\varepsilon_c - \varepsilon_\varnothing)$ in a **single** forward pass, halving sampling cost (used in models such as FLUX.1-dev).

## Summary

- Conditional diffusion feeds $c$ into $\varepsilon_\theta(x_t, t, c)$ with the same MSE loss.
- Classifier-free guidance drops $c$ randomly during training and extrapolates $\tilde{\varepsilon} = \varepsilon_\varnothing + w(\varepsilon_c - \varepsilon_\varnothing)$ at inference.
- CFG trades diversity for prompt fidelity; because it does not track the exact noisy marginals of $p(x)p(c \mid x)^w$, large $w$ overshoots the data manifold.
- Guidance intervals, dynamic thresholding, CFG-rescale, and guidance distillation mitigate artefacts and double-pass overhead.

## Exercises

**Exercise 12.1.** Rewrite $\tilde{\varepsilon} = \varepsilon_\varnothing + w(\varepsilon_c - \varepsilon_\varnothing)$ in terms of scores and verify it equals $(1 - w)\nabla \log p_t(x) + w\nabla \log p_t(x \mid c)$.

<details>
<summary>Solution</summary>

Dividing both sides by $-\sqrt{1 - \bar{\alpha}_t}$ (using $s = -\varepsilon/\sqrt{1 - \bar{\alpha}_t}$) gives

$$\tilde{s} = s_\varnothing + w(s_c - s_\varnothing) = (1 - w)\nabla \log p_t(x) + w\nabla \log p_t(x \mid c).$$

</details>

**Exercise 12.2.** In 1D with two equal-prior classes $p(x \mid c = 0) = \mathcal{N}(-1, 1)$ and $p(x \mid c = 1) = \mathcal{N}(1, 1)$, derive $p(c = 1 \mid x)$ and analyse where the mass of $\tilde{p}_w(x \mid c = 1) \propto p(x)p(c = 1 \mid x)^w$ shifts as $w \to \infty$.

<details>
<summary>Solution</summary>

The log-likelihood ratio is $\ln \frac{\mathcal{N}(x; 1, 1)}{\mathcal{N}(x; -1, 1)} = 2x$, so $p(c = 1 \mid x) = \sigma(2x)$. At $w = 1$, $p(x)\sigma(2x) = \frac{1}{2}\mathcal{N}(x; 1, 1)$ recovers the exact conditional. For large $w$ and $x > 0$, $\sigma(2x)^w \approx \exp(-w e^{-2x})$, which suppresses $x \lesssim \frac{1}{2}\ln w$: mass shifts slowly (logarithmically) rightward past the true centre $x = 1$, away from class $0$.

</details>

**Exercise 12.3.** Suppose $p_t(x) = \mathcal{N}(0, 1)$ and $p_t(x \mid c) = \mathcal{N}(m, s^2)$ with $s < 1$. Show that the CFG score is the score of another Gaussian, and find its mean and variance as functions of $w$.

<details>
<summary>Solution</summary>

$$\tilde{s}(x) = (1 - w)(-x) + w\left(-\frac{x - m}{s^2}\right) = -\lambda x + \frac{wm}{s^2}, \qquad \lambda = (1 - w) + \frac{w}{s^2} = 1 + w\left(\frac{1}{s^2} - 1\right).$$

Since $s < 1$, $\lambda > 1$ grows with $w$. This is the score of a Gaussian with variance $1/\lambda \approx \frac{s^2}{w(1 - s^2)} \to 0$ and mean $\frac{wm/s^2}{\lambda} \to \frac{m}{1 - s^2} > m$: variance collapses while the mean overshoots past $m$.

</details>
