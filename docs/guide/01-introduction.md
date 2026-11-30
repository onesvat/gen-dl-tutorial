# 1. Introduction: From Noise to Data

This guide revolves around a single question: *how can a computer generate an image, an audio clip, or a video that it has never seen before, yet that looks indistinguishable from real data?* Over the past decade the dominant answer has shifted several times — first GANs and VAEs, then diffusion models, then latent diffusion with Transformer backbones, and most recently flow matching. In this chapter we formulate the common mathematical problem they all solve. Every remaining chapter is a different solution to this one problem.

## Discriminative vs. generative models

The most familiar task in machine learning is **classification**: given an image $x$, predict its label $y$ (such as "cat" or "dog"). In probabilistic terms, a **discriminative model** learns the conditional distribution $p(y \mid x)$. It learns the boundary separating classes, without needing to know how an image is formed.

A **generative model** instead attempts to learn the distribution of the data itself, $p(x)$ — or its conditional counterpart $p(x \mid c)$, where $c$ is a class label or text prompt [[prince2023]](../references.md#prince2023), [[bishop2024]](../references.md#bishop2024). A generative model of cat photographs could ideally perform two operations:

1. **Sampling**: draw a fresh $x \sim p(x)$ — synthesize a new cat image.
2. **Density evaluation**: given an $x$, compute $p(x)$ (or $\log p(x)$) — ask how likely this image is under the model.

These two abilities are independent, and surprisingly most modern high-resolution generators excel only at the first. GANs can sample rapidly but cannot evaluate densities; diffusion and flow models can evaluate densities only indirectly and at high computational cost. For image and video synthesis, sampling quality is what matters most.

## What we have and what we do not

Let $p_{\text{data}}$ denote the true data distribution. We do **not** know a formula for $p_{\text{data}}$; nobody can write down an analytical density for natural photographs. All we are given is a finite dataset of samples drawn from it:

$$\{x^{(1)}, x^{(2)}, \dots, x^{(n)}\} \sim p_{\text{data}}.$$

Our task is to fit a parametric model $p_\theta$ — where $\theta$ collects the weights of a neural network — so that $p_\theta$ approximates $p_{\text{data}}$.

### Dimensionality and the manifold hypothesis

To a computer, a $512 \times 512$ colour image is an array of $512 \times 512 \times 3 = 786{,}432$ numbers: a single point in $\mathbb{R}^{786{,}432}$. A uniformly random point in that space looks like television static, never like a coherent scene. Natural images occupy an extraordinarily thin, highly structured region embedded inside this vast ambient space. This observation is the **manifold hypothesis**: real data lives on or near a low-dimensional manifold within $\mathbb{R}^d$ [[goodfellow2016]](../references.md#goodfellow2016).

Learning $p(x)$ therefore means locating that thin subset of $\mathbb{R}^{786{,}432}$ where almost all probability mass resides, and distributing mass in the right proportions along it. Classical nonparametric density estimators fail completely in this regime: even a coarse histogram with 10 bins per coordinate requires $10^d$ bins.

## The central idea: transporting a simple distribution to data

Every modern deep generative model shares one core strategy: start from an **easy-to-sample** base distribution and learn a transformation that **transports** it to the data distribution.

The base distribution is almost always the standard multivariate Gaussian, $z \sim \mathcal{N}(0, \mathbf{I})$. A computer samples from it trivially because every coordinate is an independent standard normal scalar. If we learn a map $G_\theta$ such that

$$z \sim \mathcal{N}(0, \mathbf{I}) \quad \Longrightarrow \quad x = G_\theta(z) \text{ is distributed approximately as } p_{\text{data}},$$

then sampling is solved: draw a fresh $z$ and evaluate $G_\theta(z)$. The distribution of $G_\theta(z)$ when $z \sim \mathcal{N}(0, \mathbf{I})$ is called the **push-forward measure** of $\mathcal{N}(0, \mathbf{I})$ under $G_\theta$, written $G_{\theta\#}\mathcal{N}(0, \mathbf{I})$.

![Transporting a simple Gaussian distribution into a 2D two-moons data distribution](../figures/01-transport.svg)

<Demo name="DistributionMorph" title="Common framework: transporting Gaussian noise into 2D data" :slide="5">
Toggle the pairing lines to see straight interpolation paths between noise samples and data samples — the exact training paths used later by flow matching in Chapter 15.
</Demo>

### In one dimension this is always possible

Why should such a transport map even exist? In one dimension we can construct it explicitly. Let $X$ be a continuous random variable with strictly increasing cumulative distribution function (CDF) $F(x) = P(X \le x)$.

**Proposition (Inverse CDF transform).** *If $U \sim \mathcal{U}(0, 1)$, then $F^{-1}(U)$ has the same distribution as $X$.*

*Proof.* Because $F$ is strictly increasing, $F^{-1}(U) \le x \iff U \le F(x)$. Therefore

$$P\big(F^{-1}(U) \le x\big) = P\big(U \le F(x)\big) = F(x),$$

since $P(U \le a) = a$ for $U \sim \mathcal{U}(0, 1)$. $\blacksquare$

**Worked example.** The exponential distribution with rate $\lambda = 1$ has CDF $F(x) = 1 - e^{-x}$ for $x \ge 0$, so $F^{-1}(u) = -\ln(1 - u)$. If a random number generator returns $u = 0.7$, the transported sample is $x = -\ln(0.3) \approx 1.204$. Repeating this a million times yields a histogram matching $e^{-x}$.

Starting from a Gaussian works identically: if $z \sim \mathcal{N}(0, 1)$ and $\Phi$ is the standard normal CDF, then $\Phi(z) \sim \mathcal{U}(0, 1)$, so $x = F^{-1}(\Phi(z))$ has distribution $F$. In one dimension, *every continuous distribution is a monotone transformation of a Gaussian*.

![Inverse CDF transform mapping uniform samples to a target density](../figures/01-inverse-cdf.svg)

In high dimensions there is no closed-form $F^{-1}$, yet transport maps still exist under mild conditions — for instance, Brenier's theorem in optimal transport guarantees a unique map minimizing expected squared distance [[brenier1991]](../references.md#brenier1991). The hard problem is not *existence*, it is *learning* the map from finite samples alone. Neural networks provide flexible parametric families for doing so, and the methods in this guide differ in how they parameterise $G_\theta$ and what training objective they optimise.

## Two strategies: one big step or many small steps

### Single-step transport

The most direct design makes $G_\theta$ a single neural network: $x = G_\theta(z)$. The obstacle is training: we are not given matched pairs $(z, x)$, so nothing tells the network which noise vector $z$ should map to which image $x$. Two classical answers emerged:

- **GANs** ([Chapter 8](08-gan.md)) introduce a second network, a *discriminator*, trained to distinguish real samples from generated ones while $G_\theta$ tries to fool it.
- **VAEs** ([Chapter 9](09-vae.md)) learn a reverse *encoder* network that maps each real $x$ to a distribution over compatible $z$ values, constructing $(z, x)$ pairs automatically.

Both generate in a single network pass, making sampling fast — at the cost of unstable training and mode collapse (GANs) or blurry reconstructions (VAEs).

### Multi-step transport

The second strategy decomposes one hard nonlinear transport into many small, easy steps:

- **Diffusion models** ([Chapter 10](10-ddpm.md)) gradually corrupt data with Gaussian noise and learn to reverse each tiny step. At every step the network simply predicts the added noise — a straightforward regression problem.
- **Flow matching** ([Chapter 15](15-flow-matching.md)) learns a continuous velocity field carrying noise to data; sampling integrates an ordinary differential equation along that field.

Multi-step generation trades speed for stability and sample quality: producing one image requires running the network tens or hundreds of times. Much of the second half of this guide tells the story of driving that cost down — moving computation into a compressed latent space (latent diffusion), adopting scalable Transformer backbones (DiT), and straightening trajectories so a handful of steps (or even one) suffice (flow matching, reflow, and distillation).

## Overview of model families

| Method | What it learns | Training loss | Sampling steps |
|---|---|---|---|
| GAN | Generator $x = G_\theta(z)$ | Adversarial game | 1 |
| VAE | Encoder $q_\phi(z \mid x)$ + decoder $p_\theta(x \mid z)$ | ELBO | 1 |
| DDPM | Added noise $\varepsilon_\theta(x_t, t)$ | MSE | ~1000 |
| DDIM / ODE | Same network, deterministic solver | MSE | 20–50 |
| Latent diffusion | Same, inside a compressed VAE latent space | MSE | 20–50 |
| DiT | Same, with a Transformer backbone | MSE | 20–50 |
| Flow matching | Velocity field $v_\theta(x_t, t)$ | MSE | 4–30 (1–2 with reflow / distillation) |

## Summary

- A generative model learns the data distribution $p(x)$; in visual synthesis, high-quality sampling is usually the primary goal.
- Real data occupies a thin, low-dimensional manifold inside a high-dimensional ambient space, making classical density estimation intractable.
- Every major generative model learns to transport a simple base distribution $\mathcal{N}(0, \mathbf{I})$ to $p_{\text{data}}$; in 1D this is simply the inverse CDF transform.
- Methods split into single-step generators (GAN, VAE) and multi-step iterative transport (diffusion, flow matching).

## Exercises

**Exercise 1.1.** Let $U \sim \mathcal{U}(0, 1)$. What is the distribution of $X = \mu + \sigma\,\Phi^{-1}(U)$? Compute the generated sample for $\mu = 2$, $\sigma = 0.5$, and $u = 0.975$ (using $\Phi^{-1}(0.975) \approx 1.96$).

<details>
<summary>Solution</summary>

By the inverse CDF proposition applied to the standard normal, $\Phi^{-1}(U) \sim \mathcal{N}(0, 1)$. Scaling by $\sigma$ and shifting by $\mu$ gives $X \sim \mathcal{N}(\mu, \sigma^2)$. For $u = 0.975$,

$$x = 2 + 0.5 \times 1.96 = 2.98.$$

</details>

**Exercise 1.2.** Use the inverse CDF method to sample from the density $p(x) = 2x$ on $0 \le x \le 1$. Derive $F^{-1}(u)$ and compute the sample for $u = 0.25$.

<details>
<summary>Solution</summary>

The CDF is $F(x) = \int_0^x 2s\,\mathrm{d}s = x^2$ on $[0, 1]$, so $F^{-1}(u) = \sqrt{u}$. At $u = 0.25$ we get $x = \sqrt{0.25} = 0.5$. Check: $P(X \le 0.5) = 0.5^2 = 0.25$.

</details>

**Exercise 1.3.** How many distinct $28 \times 28$ grayscale images exist when each pixel takes an integer value in $\{0, \dots, 255\}$? What fraction of this space do the $70{,}000$ images in MNIST occupy, and how does this connect to the manifold hypothesis?

<details>
<summary>Solution</summary>

There are $28 \times 28 = 784$ pixels and $256 = 2^8$ values per pixel, giving

$$256^{784} = 2^{6272} \approx 10^{1888}$$

possible images. Since $70{,}000 \approx 10^{4.85}$, MNIST accounts for roughly $10^{-1883}$ of the ambient space. A uniformly sampled pixel grid will virtually never resemble a handwritten digit; valid digits concentrate on a tiny, highly structured subset of the space — precisely the manifold hypothesis.

</details>

**Exercise 1.4.** When sampling an exponential variable from $z \sim \mathcal{N}(0, 1)$ via $x = -\ln(1 - \Phi(z))$, why is it numerically safer in floating-point arithmetic to write $x = -\ln \Phi(-z)$ instead?

<details>
<summary>Solution</summary>

For large positive $z$, $\Phi(z)$ is very close to $1$. Computing $1 - \Phi(z)$ suffers from **catastrophic cancellation**: for example, at $z = 9$, the true tail probability is $1 - \Phi(9) \approx 1.13 \times 10^{-19}$, but in IEEE 754 float64 $\Phi(9)$ rounds to exactly `1.0`, giving `1 - 1.0 = 0.0` and $-\ln(0) = \infty$. By symmetry of the standard normal, $1 - \Phi(z) = \Phi(-z)$, which evaluates directly as a small positive number without cancellation (e.g., `scipy.stats.norm.sf(z)` or `norm.cdf(-z)`).

</details>
