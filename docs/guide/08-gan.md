# 8. Generative Adversarial Networks

In [Chapter 1](01-introduction.md) we identified the core difficulty of single-step generators $x = G_\theta(z)$: because we have no paired $(z, x)$ examples, we cannot train $G_\theta$ by ordinary regression. Goodfellow et al. [[goodfellow2014]](../references.md#goodfellow2014) proposed a radical alternative: train a *second* network — a **discriminator** — to distinguish real data from generated samples, and train the **generator** to fool it. This chapter proves that under an ideal discriminator the game minimises Jensen–Shannon divergence, then explains why adversarial training is notoriously fragile in practice (saturation, non-converging oscillations, and mode collapse) and how Wasserstein GAN and modern regularisers address these issues [[goodfellow2020cacm]](../references.md#goodfellow2020cacm).

## The adversarial game

A **Generative Adversarial Network (GAN)** pits two neural networks against each other:

- **Generator** $G : \mathbb{R}^k \to \mathbb{R}^d$, mapping latent noise $z \sim p_z = \mathcal{N}(0, \mathbf{I})$ to samples $x = G(z)$ with induced distribution $p_G$.
- **Discriminator** $D : \mathbb{R}^d \to (0, 1)$, estimating the probability that an input $x$ came from real data rather than $G$.

$D$ is trained by binary cross-entropy to output $1$ on real data and $0$ on generated samples, while $G$ tries to drive $D(G(z))$ toward $1$. Both objectives combine into a single **minimax value function**:

$$\min_G \max_D \; V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p_z}\big[\log\big(1 - D(G(z))\big)\big].$$

**Worked example.** Suppose on a real–fake pair $D(x) = 0.9$ and $D(G(z)) = 0.2$. The value contribution is $\log 0.9 + \log(1 - 0.2) = -0.105 - 0.223 = -0.328$. $D$ tries to push this toward $0$ (perfect discrimination), whereas $G$ tries to push $D(G(z)) \to 1$, driving the second term toward $-\infty$.

## Optimal discriminator and Jensen–Shannon divergence

**Proposition (Optimal discriminator).** *For a fixed generator $G$, the discriminator maximising $V(D, G)$ is*

$$D_G^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_G(x)}.$$

*Proof.* Changing variables to $x = G(z)$ in the second expectation gives

$$V(D, G) = \int \big[p_{\text{data}}(x)\log D(x) + p_G(x)\log(1 - D(x))\big]\,\mathrm{d}x.$$

Maximising the integrand pointwise: for $a, b > 0$, the function $y \mapsto a\log y + b\log(1 - y)$ has derivative $a/y - b/(1 - y) = 0$ at $y = a/(a + b)$, and negative second derivative $-a/y^2 - b/(1 - y)^2 < 0$, confirming a unique global maximum. $\blacksquare$

Where real and generated densities match, $D_G^*(x) = \frac{1}{2}$; where only real data exists, $D_G^*(x) = 1$.

**Theorem (Goodfellow et al. [[goodfellow2014]](../references.md#goodfellow2014)).** *Under the optimal discriminator $D_G^*$, the generator's objective becomes*

$$V(D_G^*, G) = -\log 4 + 2\,\mathrm{JS}(p_{\text{data}}, p_G).$$

*Its global minimum is $-\log 4$, attained if and only if $p_G = p_{\text{data}}$, where $D_G^* \equiv \frac{1}{2}$.*

*Proof.* Let $m = \frac{1}{2}(p_{\text{data}} + p_G)$. Then $D_G^* = p_{\text{data}}/(2m)$ and $1 - D_G^* = p_G/(2m)$, so

$$V(D_G^*, G) = \mathbb{E}_{p_{\text{data}}}\!\left[\log\frac{p_{\text{data}}}{2m}\right] + \mathbb{E}_{p_G}\!\left[\log\frac{p_G}{2m}\right] = D_{\mathrm{KL}}(p_{\text{data}} \,\|\, m) + D_{\mathrm{KL}}(p_G \,\|\, m) - 2\log 2 = 2\,\mathrm{JS}(p_{\text{data}}, p_G) - \log 4.$$

Since $\mathrm{JS} \ge 0$ with equality iff $p_G = p_{\text{data}}$, the claim follows. $\blacksquare$

![Optimal discriminator on 1D densities (left) and saturating vs non-saturating generator loss (right)](../figures/08-optimal-d-losses.svg)

## Practical training and the saturation problem

In practice $D$ and $G$ are parametric networks updated alternately on mini-batches. However, minimising $\log(1 - D(G(z)))$ fails right at the start of training: when $G$ is poor, $D$ easily rejects its samples ($D(G(z)) \approx 0$). Writing $D = \sigma(a)$ in terms of its logit $a$,

$$\frac{\partial}{\partial a}\log\big(1 - \sigma(a)\big) = -\sigma(a) \approx 0 \qquad (D \approx 0).$$

The generator receives vanishing gradients precisely when it needs them most. The standard fix is the **non-saturating loss**, minimising $-\log D(G(z))$ instead:

$$\frac{\partial}{\partial a}\big(-\log \sigma(a)\big) = -(1 - \sigma(a)) \approx -1 \qquad (D \approx 0).$$

Both losses share the same equilibrium ($p_G = p_{\text{data}}, D \equiv \frac{1}{2}$), but at $D(G(z)) = 0.01$ ($a \approx -4.6$) the non-saturating gradient is $99\times$ stronger ($0.99$ vs. $0.01$).

## Non-converging minimax dynamics

Gradient descent minimises a single objective, but minimax games have rotational dynamics that need not converge. Consider the simplest bilinear game $\min_x \max_y \, xy$, whose unique Nash equilibrium is $(0, 0)$. Simultaneous gradient updates

$$x \leftarrow x - \eta y, \qquad y \leftarrow y + \eta x$$

multiply $(x, y)^\top$ by $\begin{pmatrix} 1 & -\eta \\ \eta & 1 \end{pmatrix}$, whose eigenvalues $1 \pm i\eta$ have modulus $\sqrt{1 + \eta^2} > 1$: the iterate spirals *outward* away from equilibrium (after 60 steps at $\eta = 0.1$, radius grows from $1$ to $1.01^{30} \approx 1.35$). Alternating updates keep $|\lambda| = 1$ — stopping the divergence, yet orbiting forever without ever reaching $(0, 0)$.

![Simultaneous (spiraling outward) vs alternating (orbiting) gradient dynamics for min_x max_y xy](../figures/08-minimax-spirals.svg)

In GANs, this manifests as $G$ and $D$ endlessly chasing each other across the data space.

## Mode collapse

The signature failure of GANs is **mode collapse**: instead of covering the entire data distribution, $G$ collapses onto a few modes that temporarily fool $D$. Arjovsky and Bottou [[arjovsky2017principled]](../references.md#arjovsky2017principled) proved that under an optimal discriminator $D^*$, the non-saturating loss gradient satisfies

$$\mathbb{E}_z\big[-\nabla_\theta \log D^*(G_\theta(z))\big] = \nabla_\theta\Big[D_{\mathrm{KL}}(p_G \,\|\, p_{\text{data}}) - 2\,\mathrm{JS}(p_{\text{data}}, p_G)\Big].$$

The first term is **reverse KL** ([Chapter 3](03-information.md)), which strongly penalises placing samples off the data manifold but barely penalises dropping entire modes; the negative JS term actively pushes distributions apart. Thus fixing saturation inadvertently biases $G$ toward mode collapse.

![2D GAN on 8 Gaussians: stable configuration covering all 8 modes vs fragile configuration collapsing to 5 modes](../figures/08-gan-mode-collapse.svg)

<Demo name="GanDemo" title="Live 2D GAN training: stable vs. mode collapse" :slide="7">
Train a 2D GAN directly in the browser. Compare the stable preset with the mode-collapse preset, and toggle between saturating and non-saturating generator losses.
</Demo>

## Stabilising GANs

### Wasserstein GAN

Because $\mathrm{JS}(p_{\text{data}}, p_G) = \ln 2$ with zero gradient whenever supports are disjoint ([Chapter 3](03-information.md)), Arjovsky et al. [[arjovsky2017wgan]](../references.md#arjovsky2017wgan) replaced JS with the **Wasserstein-1 distance** via Kantorovich–Rubinstein duality:

$$W_1(p_{\text{data}}, p_G) = \sup_{\|f\|_L \le 1}\; \mathbb{E}_{p_{\text{data}}}[f(x)] - \mathbb{E}_{p_G}[f(x)],$$

where $f$ is an unconstrained real-valued **critic** constrained to be $1$-Lipschitz. Enforcing the Lipschitz constraint evolved through three techniques: weight clipping [[arjovsky2017wgan]](../references.md#arjovsky2017wgan), **gradient penalty** $\lambda\,\mathbb{E}[(\|\nabla_{\hat{x}} f(\hat{x})\| - 1)^2]$ (**WGAN-GP** [[gulrajani2017]](../references.md#gulrajani2017)), and **spectral normalisation** dividing each layer's weight matrix by its largest singular value [[miyato2018]](../references.md#miyato2018).

### Architecture guidelines

**DCGAN** [[radford2016]](../references.md#radford2016) established durable convolutional practices (strided convolutions instead of pooling, BatchNorm, ReLU in $G$, LeakyReLU in $D$, Adam with $\beta_1 = 0.5$). **StyleGAN** [[karras2019stylegan]](../references.md#karras2019stylegan) pushed this lineage to photorealistic portrait synthesis via a style-modulated synthesis network.

## Where GANs live today

Diffusion and flow models surpassed pure GANs for broad text-to-image synthesis, yet adversarial losses remain indispensable in two places:

- **Latent diffusion autoencoders** ([Chapter 13](13-latent-diffusion.md)) combine pixel/perceptual reconstruction with a **patch discriminator** to sharpen fine textures that MSE blurs.
- **Few-step diffusion distillation** ([Chapter 16](16-straight-paths.md)), such as **Adversarial Diffusion Distillation (ADD)** [[sauer2024add]](../references.md#sauer2024add), uses an adversarial loss to compress 50-step diffusion models into 1–4 sharp steps.

## Summary

- A GAN solves a minimax game between generator $G$ and discriminator $D$; under the optimal $D^* = p_{\text{data}}/(p_{\text{data}} + p_G)$, $G$ minimises $2\,\mathrm{JS}(p_{\text{data}}, p_G) - \log 4$.
- The original $\log(1 - D)$ loss saturates when $D \approx 0$; practice uses $-\log D(G(z))$, which provides strong gradients early on but introduces reverse-KL mode-seeking bias.
- Minimax gradient descent can spiral outward or orbit indefinitely rather than converging.
- WGAN replaces JS with Wasserstein-1 distance using a $1$-Lipschitz critic (enforced via gradient penalty or spectral normalisation).
- Adversarial losses remain vital inside modern VAE decoders and few-step diffusion distillation.

## Exercises

**Exercise 8.1.** For $p_{\text{data}} = \mathcal{N}(2, 0.25)$ and $p_G = \mathcal{N}(0, 1)$, find the points $x$ where $D^*(x) = \frac{1}{2}$.

<details>
<summary>Solution</summary>

$D^*(x) = \frac{1}{2} \iff p_{\text{data}}(x) = p_G(x)$. Taking logarithms (noting $\sigma_{\text{data}} = 0.5$, so the normalising-constant ratio is $2$):

$$\ln 2 - 2(x - 2)^2 = -\frac{x^2}{2} \implies 1.5x^2 - 8x + (8 - \ln 2) = 0.$$

With $8 - \ln 2 \approx 7.307$, the quadratic formula gives $x = (8 \pm \sqrt{64 - 43.84})/3 = (8 \pm 4.490)/3$, so $x \approx 1.170$ and $x \approx 4.163$. Between these two points, $D^*(x) > \frac{1}{2}$.

</details>

**Exercise 8.2.** Write out the exact algebra deriving $D_{\mathrm{KL}}(p_{\text{data}} \| m) + D_{\mathrm{KL}}(p_G \| m) - 2\log 2$ in the proof of the GAN optimality theorem.

<details>
<summary>Solution</summary>

Since $m = \frac{1}{2}(p_{\text{data}} + p_G)$, we have $D^* = p_{\text{data}}/(2m)$ and $1 - D^* = p_G/(2m)$. Therefore

$$\mathbb{E}_{p_{\text{data}}}[\log D^*] = \mathbb{E}_{p_{\text{data}}}\!\left[\log\frac{p_{\text{data}}}{m}\right] - \log 2 = D_{\mathrm{KL}}(p_{\text{data}} \,\|\, m) - \log 2,$$

and similarly $\mathbb{E}_{p_G}[\log(1 - D^*)] = D_{\mathrm{KL}}(p_G \,\|\, m) - \log 2$. Summing gives $D_{\mathrm{KL}}(p_{\text{data}} \| m) + D_{\mathrm{KL}}(p_G \| m) - 2\log 2 = 2\,\mathrm{JS}(p_{\text{data}}, p_G) - \log 4$.

</details>

**Exercise 8.3.** Write the update matrix for simultaneous gradient descent–ascent on $\min_x \max_y \, xy$ and prove its eigenvalues have modulus $\sqrt{1 + \eta^2}$. Repeat for alternating updates and compute the eigenvalue modulus for $\eta < 2$.

<details>
<summary>Solution</summary>

- **Simultaneous:** $\begin{pmatrix} x' \\ y' \end{pmatrix} = \begin{pmatrix} 1 & -\eta \\ \eta & 1 \end{pmatrix} \begin{pmatrix} x \\ y \end{pmatrix}$. Eigenvalues are $\lambda = 1 \pm i\eta$, with $|\lambda| = \sqrt{1 + \eta^2} > 1$ (outward spiral).
- **Alternating:** $x' = x - \eta y$, $y' = y + \eta x' = \eta x + (1 - \eta^2)y$, giving matrix $\begin{pmatrix} 1 & -\eta \\ \eta & 1 - \eta^2 \end{pmatrix}$ with determinant $1$ and trace $2 - \eta^2$. For $0 < \eta < 2$, the discriminant $(2 - \eta^2)^2 - 4 < 0$, so eigenvalues are complex conjugates with $|\lambda|^2 = \det = 1$ (pure orbit, neither converging nor diverging).

</details>

**Exercise 8.4.** Suppose $G$ collapses to a single point $p_G = \delta_{x_0}$. Explain why the non-saturating loss pushes $x_0$ toward real data yet cannot by itself cure mode collapse.

<details>
<summary>Solution</summary>

A smooth discriminator $D$ assigns low probability near $x_0$ and higher probability toward the nearest data mode, so $-\nabla \log D(G(z))$ pushes $x_0$ toward that mode. However, because *every* $z$ maps to the same point $x_0$, the entire collapsed mass moves together as a single point rather than spreading out; once $D$ catches up, it simply chases the collapsed point to another mode. Nothing in the objective rewards spreading distinct $z$ vectors across distinct modes.

</details>
