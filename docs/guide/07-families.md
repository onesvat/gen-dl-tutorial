# 7. Generative Model Families and Evaluation

Before diving into GANs, VAEs, diffusion, and flow matching, we step back to map the full landscape of generative models and answer two foundational questions. First, how are generative model families organised, and where do families outside our main path (autoregressive models, normalising flows, energy-based models) fit in? Second, how do we measure whether a generative model is *good* — what do metrics like **FID**, **precision/recall**, and **CLIP score** actually capture, and what do they miss?

## Explicit vs. implicit density models

Generative models divide cleanly according to how they represent $p_\theta(x)$:

- **Explicit-density models** specify a mathematical formula for $p_\theta(x)$. In some families (autoregressive models, normalising flows) $\log p_\theta(x)$ is **tractable** and exact; in others (VAEs, diffusion) we optimise a tractable **variational lower bound** (ELBO) or score-matching surrogate.
- **Implicit-density models** define no density formula at all — only a sampling procedure $x = G_\theta(z)$. GANs are the canonical example.

Explicit models can be trained by maximum likelihood ([Chapter 3](03-information.md)); implicit models require an alternative training signal comparing generated and real samples, such as a learned discriminator.

## Autoregressive models

By the chain rule of probability, any joint distribution factors into a product of one-dimensional conditionals:

$$p_\theta(x) = \prod_{i=1}^d p_\theta(x_i \mid x_1, \dots, x_{i-1}).$$

A neural network predicts the distribution of coordinate $i$ given all preceding coordinates — pixels in raster order (PixelCNN) or tokens in text (GPT-style language models). Likelihood evaluation is exact and training reduces to standard cross-entropy classification. The bottleneck for high-resolution images is **sequential sampling**: generating a $512 \times 512 \times 3$ image pixel-by-pixel requires $786{,}432$ sequential forward passes. Autoregressive image generation becomes practical only after compressing images into compact discrete tokens via **VQ-VAE** [[vandenoord2017]](../references.md#vandenoord2017) or **VQGAN** [[esser2021vqgan]](../references.md#esser2021vqgan), which we revisit in [Chapter 20](20-discrete-visual.md).

## Normalising flows

The change-of-variables formula ([Chapter 2](02-probability.md)) directly defines a generative model. If $x = g_\theta(z)$ is an invertible map applied to $z \sim \mathcal{N}(0, \mathbf{I})$, then

$$\log p_\theta(x) = \log \mathcal{N}\big(g_\theta^{-1}(x); 0, \mathbf{I}\big) + \log \left|\det \frac{\partial g_\theta^{-1}(x)}{\partial x}\right|.$$

Both single-pass sampling and exact log-likelihood are available. The cost is architectural: $g_\theta$ must be bijective and its $d \times d$ Jacobian determinant must be cheap to compute (whereas a general determinant costs $O(d^3)$).

### Affine coupling layers (RealNVP)

RealNVP [[dinh2017]](../references.md#dinh2017) achieves $O(d)$ invertibility and determinant computation by splitting $z = (z_a, z_b)$ and transforming only the second half conditioned on the first:

$$x_a = z_a, \qquad x_b = z_b \odot \exp\big(s(z_a)\big) + t(z_a),$$

where $s$ and $t$ are arbitrary neural networks. Inversion is immediate: $z_b = (x_b - t(x_a)) \odot \exp(-s(x_a))$. Because $x_a$ does not depend on $z_b$, the Jacobian is lower-triangular:

$$\frac{\partial x}{\partial z} = \begin{pmatrix} \mathbf{I} & 0 \\ \ast & \mathrm{diag}\big(e^{s(z_a)}\big) \end{pmatrix} \quad \Longrightarrow \quad \log\left|\det \frac{\partial x}{\partial z}\right| = \sum_j s_j(z_a).$$

Stacking many coupling layers while alternating which coordinates are held fixed builds an expressive bijection. Replacing discrete layers with a continuous-time ODE gives a **continuous normalising flow** [[chen2018node]](../references.md#chen2018node), where the Jacobian determinant becomes the continuity equation; **flow matching** ([Chapter 15](15-flow-matching.md)) trains such continuous flows cleanly without ever computing likelihoods or simulating the ODE during training.

## Energy-based models and the score function

An **energy-based model (EBM)** defines an unnormalised density via an arbitrary scalar network $E_\theta(x)$:

$$p_\theta(x) = \frac{e^{-E_\theta(x)}}{Z_\theta}, \qquad Z_\theta = \int e^{-E_\theta(x)}\,\mathrm{d}x.$$

Low energy means high probability, but the normalising constant $Z_\theta$ is intractable in high dimensions. Taking the gradient of $\log p_\theta(x)$ with respect to $x$ eliminates $Z_\theta$ completely:

$$\nabla_x \log p_\theta(x) = -\nabla_x E_\theta(x) - \underbrace{\nabla_x \log Z_\theta}_{=0}.$$

This gradient $\nabla_x \log p_\theta(x)$ is the **score function**. Modelling the score directly sidesteps the normalising constant and is the foundation of score-based diffusion models ([Chapter 11](11-score-sde.md)).

## Evaluating generative models

A strong generative model must satisfy two distinct criteria: every generated sample should look realistic (**fidelity** / **quality**), and the generator should cover the full variety of real data (**diversity** / **coverage**). As we saw with forward vs. reverse KL ([Chapter 3](03-information.md)), these two criteria often pull in opposite directions, and no single scalar captures both completely.

### Log-likelihood (bits per dimension)

Explicit-density models are often evaluated by test negative log-likelihood in **bits per dimension**:

$$\mathrm{bpd} = \frac{-\log p_\theta(x)}{d \ln 2}.$$

Lower bpd corresponds to better lossless compression, yet high likelihood correlates weakly with visual realism: a model can spend most of its capacity modelling imperceptible high-frequency pixel noise while producing poor samples. Moreover, implicit models like GANs have no tractable likelihood.

### Fréchet Inception Distance (FID)

The standard image-generation metric is **Fréchet Inception Distance (FID)** [[heusel2017]](../references.md#heusel2017):

1. Pass real and generated image sets (typically $50{,}000$ each) through an ImageNet-pretrained Inception-v3 network and extract the $2048$-dimensional final pooling features.
2. Fit a multivariate Gaussian to each feature set: $(\mu_r, \Sigma_r)$ and $(\mu_g, \Sigma_g)$.
3. Compute the Fréchet (Wasserstein-2) distance between the two Gaussians:

$$\mathrm{FID} = \|\mu_r - \mu_g\|^2 + \mathrm{Tr}\!\left(\Sigma_r + \Sigma_g - 2\big(\Sigma_r \Sigma_g\big)^{1/2}\right).$$

Lower FID is better. FID responds to both poor fidelity (shifted mean) and reduced diversity (shrunk covariance), yet it has two well-known caveats:

- **Gaussian assumption:** FID inspects only the first two moments of the feature distribution; two distributions with identical mean and covariance but different shapes have FID $0$.
- **Sample-size bias:** FID is biased upward for small sample counts, so scores are comparable only under identical protocols (same sample count and feature extractor).

For perceptual similarity between individual image pairs (such as autoencoder reconstructions), **LPIPS** [[zhang2018lpips]](../references.md#zhang2018lpips) compares deep CNN feature activations rather than raw pixel MSE.

### Precision and recall

To decouple fidelity from diversity, Kynkäänniemi et al. [[kynkaanniemi2019]](../references.md#kynkaanniemi2019) approximate each distribution's support manifold using $k$-nearest-neighbour balls around its samples:

- **Precision:** the fraction of generated samples falling inside the real data manifold (fidelity).
- **Recall:** the fraction of real data samples falling inside the generated manifold (coverage).

![Precision, recall, and 2D Frechet distance on an 8-Gaussian mixture for mode-collapsed, blurry, and well-matched models](../figures/07-precision-recall.svg)

As the figure illustrates on an 8-Gaussian mixture: a mode-collapsed model producing only 2 of the 8 modes achieves high precision ($0.92$) but poor recall ($0.22$); a wide blurry Gaussian achieves low precision ($0.23$) but high recall ($0.92$); only a good model scores high on both ($\approx 0.93$). Strikingly, the raw 2D Fréchet distance scores the blurry model as nearly perfect ($0.04$) because its mean and covariance match the mixture — a vivid demonstration of why two-moment metrics must be interpreted carefully.

### Prompt alignment and human preference

Text-to-image systems are additionally evaluated for semantic alignment with the prompt — commonly via **CLIP score**, the cosine similarity between CLIP image and text embeddings [[radford2021clip]](../references.md#radford2021clip) — and ultimately through blind human preference studies (side-by-side comparisons).

## The generative learning trilemma

Generative modelling pursues three goals simultaneously: **high sample quality**, **mode coverage (diversity)**, and **fast sampling**. Xiao et al. [[xiao2022]](../references.md#xiao2022) call this the **generative learning trilemma** because classical families achieve at most two of the three:

| Family | Sample quality | Diversity / coverage | Sampling speed |
|---|---|---|---|
| GAN | High | Low (mode collapse) | Fast (1 step) |
| VAE / Normalising flow | Low–medium (blurry / constrained) | High | Fast (1 step) |
| Diffusion (DDPM) | High | High | Slow (many steps) |

The entire second half of this guide traces how modern generative AI breaks out of this trilemma — retaining diffusion's quality and coverage while collapsing sampling cost via latent compression ([Chapter 13](13-latent-diffusion.md)), deterministic ODE solvers ([Chapter 11](11-score-sde.md)), straight flow-matching paths ([Chapter 15](15-flow-matching.md)), and reflow/distillation ([Chapter 16](16-straight-paths.md)).

## Summary

- Explicit-density models (autoregressive, normalising flows, VAEs, diffusion) train via likelihood or score surrogates; implicit models (GANs) train via adversarial comparison.
- Autoregressive models give exact likelihoods but sample sequentially; normalising flows require invertible layers with cheap Jacobian determinants; energy-based models avoid the normalising constant by modelling the score $\nabla_x \log p(x)$.
- FID combines quality and diversity into a single two-moment feature distance, whereas precision and recall separate fidelity from coverage.
- Classical families face the generative learning trilemma among quality, diversity, and sampling speed.

## Exercises

**Exercise 7.1.** Consider a 2D affine coupling layer $x_1 = z_1$, $x_2 = z_2 e^{s(z_1)} + t(z_1)$ with $s(z_1) = 0.5 z_1$ and $t(z_1) = z_1^2$. For $z = (1, 0.5)$, compute $x$, $\log|\det(\partial x / \partial z)|$, and verify the inverse map.

<details>
<summary>Solution</summary>

At $z_1 = 1$, $s(1) = 0.5$ and $t(1) = 1$, so $x_1 = 1$ and $x_2 = 0.5\,e^{0.5} + 1 \approx 0.5 \cdot 1.6487 + 1 = 1.8244$. The log-determinant is $\log|\det(\partial x/\partial z)| = s(z_1) = 0.5$. Inverting gives $z_1 = x_1 = 1$ and $z_2 = (1.8244 - 1)\,e^{-0.5} \approx 0.8244 \cdot 0.6065 = 0.500$.

</details>

**Exercise 7.2.** A density model achieves an average test negative log-likelihood of $6{,}400\text{ nats}$ on $32 \times 32 \times 3$ images. Compute its bits per dimension (bpd).

<details>
<summary>Solution</summary>

With $d = 32 \cdot 32 \cdot 3 = 3{,}072$,

$$\mathrm{bpd} = \frac{6{,}400}{3{,}072 \ln 2} \approx \frac{6{,}400}{2{,}129.3} \approx 3.01\text{ bits/dim}.$$

</details>

**Exercise 7.3.** Show that in 1D, the FID formula reduces to $(\mu_r - \mu_g)^2 + (\sigma_r - \sigma_g)^2$. What is the Fréchet distance between a bimodal distribution and a unimodal distribution with the same mean and variance?

<details>
<summary>Solution</summary>

In 1D, $\Sigma_r = \sigma_r^2$ and $\Sigma_g = \sigma_g^2$, so

$$\mathrm{Tr}\!\left(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}\right) = \sigma_r^2 + \sigma_g^2 - 2\sigma_r \sigma_g = (\sigma_r - \sigma_g)^2.$$

If two distributions share the same mean and variance, their Fréchet distance is $0$ regardless of how different their shapes are.

</details>

**Exercise 7.4.** How many sequential forward passes does a pixel-level autoregressive model require to generate a $256 \times 256 \times 3$ image? At $1\text{ ms}$ per pass, how long does one image take?

<details>
<summary>Solution</summary>

$256 \cdot 256 \cdot 3 = 196{,}608$ sequential passes. At $1\text{ ms}$ each, that is $\approx 196.6\text{ s}$ (over 3 minutes) per image — compared with 50 parallel GPU evaluations for a 50-step diffusion sampler.

</details>
