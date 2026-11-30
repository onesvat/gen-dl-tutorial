# 9. Variational Autoencoders

GANs bypassed the missing $(z, x)$ pairing by introducing an adversarial referee. Kingma and Welling [[kingma2014]](../references.md#kingma2014) and Rezende et al. [[rezende2014]](../references.md#rezende2014) took a completely different route: learn a second network — an **encoder** — that predicts the distribution of latent codes $z$ likely to have generated each real $x$. Training turns into stable maximisation of a rigorous lower bound on log-likelihood (**ELBO**) [[kingma2019fnt]](../references.md#kingma2019fnt). Beyond its own theoretical elegance, the **Variational Autoencoder (VAE)** introduces the concept of a structured **latent space** and returns in [Chapter 13](13-latent-diffusion.md) as the image compressor powering Latent Diffusion.

## Latent-variable models

Assume every image $x \in \mathbb{R}^d$ arises from unobserved latent factors $z \in \mathbb{R}^k$ ($k \ll d$) via a two-step generative process:

$$z \sim p(z) = \mathcal{N}(0, \mathbf{I}), \qquad x \sim p_\theta(x \mid z).$$

Here $p_\theta(x \mid z)$ is the **decoder**: a neural network mapping $z$ to the parameters of an output distribution (e.g., pixelwise Bernoulli probabilities for binary MNIST, or a Gaussian mean for RGB images). The marginal data likelihood averages over all possible latents:

$$p_\theta(x) = \int p_\theta(x \mid z)\,p(z)\,\mathrm{d}z.$$

Even with simple Gaussian components, this continuous mixture can represent arbitrarily complex densities $p_\theta(x)$.

## Why direct maximum likelihood fails

In high dimensions the integral above has no closed form. Naive Monte Carlo, $p_\theta(x) \approx \frac{1}{K}\sum_k p_\theta(x \mid z_k)$ with $z_k \sim p(z)$, fails catastrophically: for a specific digit "7", almost every $z_k$ drawn from the prior decodes to other digits and yields astronomically tiny $p_\theta(x \mid z_k)$.

We should instead sample $z$ from the region that actually explains $x$ — ideally the true posterior $p_\theta(z \mid x)$, which is itself intractable. A VAE approximates it with a learned **encoder** (amortised inference network):

$$q_\phi(z \mid x) = \mathcal{N}\big(z;\; \mu_\phi(x),\; \mathrm{diag}\,\sigma_\phi^2(x)\big).$$

## Deriving the ELBO

### Derivation 1: importance sampling and Jensen's inequality

Multiply and divide inside the marginal integral by $q_\phi(z \mid x)$, then apply Jensen's inequality ([Chapter 3](03-information.md)) to the concave function $\log$:

$$\log p_\theta(x) = \log \mathbb{E}_{q_\phi(z \mid x)}\!\left[\frac{p_\theta(x \mid z)\,p(z)}{q_\phi(z \mid x)}\right] \;\ge\; \mathbb{E}_{q_\phi(z \mid x)}\!\left[\log \frac{p_\theta(x \mid z)\,p(z)}{q_\phi(z \mid x)}\right] \;\eqqcolon\; \mathcal{L}_{\theta,\phi}(x).$$

$\mathcal{L}_{\theta,\phi}(x)$ is the **Evidence Lower Bound (ELBO)**.

### Derivation 2: exact tightness gap

Using Bayes' rule $p_\theta(x \mid z)p(z) = p_\theta(z \mid x)\,p_\theta(x)$ reveals the exact gap between log-likelihood and ELBO:

$$\mathcal{L}_{\theta,\phi}(x) = \mathbb{E}_{q_\phi}\!\left[\log\frac{p_\theta(z \mid x)\,p_\theta(x)}{q_\phi(z \mid x)}\right] = \log p_\theta(x) - D_{\mathrm{KL}}\big(q_\phi(z \mid x) \,\|\, p_\theta(z \mid x)\big),$$

or equivalently

$$\log p_\theta(x) = \mathcal{L}_{\theta,\phi}(x) + D_{\mathrm{KL}}\big(q_\phi(z \mid x) \,\|\, p_\theta(z \mid x)\big).$$

Maximising $\mathcal{L}$ with respect to $\phi$ drives $q_\phi(z \mid x)$ toward the true posterior $p_\theta(z \mid x)$ (shrinking the gap); maximising with respect to $\theta$ pushes up $\log p_\theta(x)$. Both networks train jointly under a single objective.

### Practical form: reconstruction minus regularisation

Splitting the logarithm inside the ELBO yields

$$\mathcal{L}_{\theta,\phi}(x) = \underbrace{\mathbb{E}_{q_\phi(z \mid x)}\big[\log p_\theta(x \mid z)\big]}_{\text{reconstruction}} \;-\; \underbrace{D_{\mathrm{KL}}\big(q_\phi(z \mid x) \,\|\, p(z)\big)}_{\text{regularisation}}.$$

- The **reconstruction term** rewards decoding $z$ back to $x$.
- The **KL term** — closed-form for diagonal Gaussians ([Chapter 3](03-information.md)): $\frac{1}{2}\sum_j(\sigma_j^2 + \mu_j^2 - 1 - \log\sigma_j^2)$ — packs all encoded distributions smoothly around the $\mathcal{N}(0, \mathbf{I})$ prior so that sampling $z \sim \mathcal{N}(0, \mathbf{I})$ at test time lands in well-behaved regions.

**Worked example.** For a 1D latent where the encoder outputs $\mu = 0.5, \sigma = 0.8$: the KL penalty is $\frac{1}{2}(0.64 + 0.25 - 1 - \ln 0.64) \approx 0.168\text{ nat}$. Drawing $\varepsilon = 1.2$ gives $z = 0.5 + 0.8 \cdot 1.2 = 1.46$, which the decoder maps to a reconstructed image.

## The reparameterisation trick

To differentiate the reconstruction expectation $\mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)]$ with respect to $\phi$, we face an obstacle: the sampling distribution itself depends on $\phi$. The **reparameterisation trick** isolates randomness from parameters:

$$z = \mu_\phi(x) + \sigma_\phi(x) \odot \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, \mathbf{I}).$$

Now $\varepsilon$ is parameter-free noise and $z$ is a deterministic, differentiable function of $(\mu_\phi, \sigma_\phi)$ ($\partial z/\partial \mu = 1$, $\partial z/\partial \sigma = \varepsilon$), so gradients flow cleanly through $z$ back into the encoder:

$$\nabla_\phi\,\mathbb{E}_{q_\phi}[f(z)] = \mathbb{E}_{\varepsilon \sim \mathcal{N}(0, \mathbf{I})}\big[\nabla_\phi f(\mu_\phi + \sigma_\phi \odot \varepsilon)\big].$$

<Demo name="ReparamDemo" title="Reparameterisation trick: separating noise from parameters" :slide="36">
Adjust the encoder mean $\mu$ and standard deviation $\sigma$ to see how $z = \mu + \sigma\varepsilon$ keeps $\varepsilon$ fixed while shifting and scaling $q_\phi(z \mid x)$, along with the exact KL penalty to $\mathcal{N}(0, 1)$.
</Demo>

### Why not REINFORCE?

The score-function (REINFORCE) estimator $\nabla_\phi \mathbb{E}_{q_\phi}[f] = \mathbb{E}_{q_\phi}[f(z)\nabla_\phi \log q_\phi(z)]$ is also unbiased without reparameterisation, but suffers from much higher variance.

**Worked example.** Let $f(z) = z^2$ and $q = \mathcal{N}(\mu, 1)$, where the exact gradient is $\frac{\mathrm{d}}{\mathrm{d}\mu}(\mu^2 + 1) = 2\mu$:

- **Reparameterisation:** $2(\mu + \varepsilon)$ has mean $2\mu$ and variance $4$.
- **REINFORCE:** $(\mu + \varepsilon)^2 \varepsilon$ has mean $2\mu$ and variance $\mu^4 + 14\mu^2 + 15$ (Exercise 9.2), which equals $30$ at $\mu = 1$ — $7.5\times$ higher even in 1D, and orders of magnitude worse in high dimensions.

## Decoder variance and $\beta$-VAE

With an isotropic Gaussian decoder $p_\theta(x \mid z) = \mathcal{N}(x; \mathrm{Dec}_\theta(z), s^2\mathbf{I})$, the negative ELBO becomes

$$-\mathcal{L} = \frac{1}{2s^2}\|x - \mathrm{Dec}_\theta(z)\|^2 + D_{\mathrm{KL}}(q_\phi \,\|\, p) + \text{const},$$

which is equivalent to minimising $\|x - \mathrm{Dec}_\theta(z)\|^2 + \beta\,D_{\mathrm{KL}}(q_\phi \,\|\, p)$ with $\beta = 2s^2$. Tuning $\beta$ directly (**$\beta$-VAE**) trades off reconstruction sharpness against latent regularity: large $\beta$ yields smoother, more disentangled latents but blurrier reconstructions, whereas the VAE used in Latent Diffusion ([Chapter 13](13-latent-diffusion.md)) [[rombach2022]](../references.md#rombach2022) sets $\beta \sim 10^{-6}$ to prioritise razor-sharp compression.

## Exploring a 2D MNIST VAE

Training a 2D-latent MLP VAE on MNIST (30 epochs, Bernoulli decoder) lets us visualise the entire latent plane directly: encoder means $\mu_\phi(x)$ cluster naturally by digit without ever seeing labels, and decoding a uniform grid over $[-2.5, 2.5]^2$ reveals smooth morphing between digits. On 200 test images, the average ELBO is $-134.2\text{ nat}$ versus an importance-sampled log-likelihood estimate (2000 samples) of $-131.1\text{ nat}$, indicating a posterior gap of at least $3.1\text{ nat}$.

![2D MNIST VAE: encoded test digits coloured by class (left) and decoded latent grid (right)](../figures/09-vae-latent.svg)

<Demo name="VaeLatentDemo" title="Exploring a 2D MNIST VAE latent space" :slide="9">
Drag across the 2D latent plane to decode digits in real time using the pretrained MNIST VAE decoder running in your browser.
</Demo>

## Why VAE outputs are blurry — and two classic pathologies

![MNIST VAE reconstructions showing soft edges and averaged ambiguous digits](../figures/09-vae-reconstructions.svg)

VAE reconstructions typically exhibit soft edges for three compounding reasons:

1. **Pixelwise MSE rewards averaging:** whenever a latent code $z$ is compatible with several plausible sharp images, the squared-error optimum is their pixelwise conditional mean $\mathbb{E}[x \mid z]$ ([Chapter 2](02-probability.md)), which is blurry.
2. **Information bottleneck:** the KL penalty limits how many bits of detail $z$ can carry, forcing the decoder to average over uncertain fine texture.
3. **Forward-KL mass covering:** likelihood training covers all modes rather than committing sharply to one.

Two additional failure modes are worth knowing:

- **Posterior collapse:** if the decoder is overly powerful (e.g. autoregressive), it can model $p(x)$ while ignoring $z$, driving $q_\phi(z \mid x) = p(z)$ and $D_{\mathrm{KL}} = 0$. Warm-starting the KL weight from $0$ (**KL annealing**) mitigates this.
- **Prior holes:** the aggregate posterior $\mathbb{E}_{p_{\text{data}}}[q_\phi(z \mid x)]$ rarely fills $\mathcal{N}(0, \mathbf{I})$ uniformly; sampling $z \sim \mathcal{N}(0, \mathbf{I})$ from an unpopulated pocket produces distorted samples.

## Bridge to diffusion

VAEs leave two enduring legacies: (1) compact, continuous **latent spaces** and (2) stable likelihood-based training without adversarial games. Diffusion models ([Chapter 10](10-ddpm.md)) retain ELBO-based training while eliminating blurriness by splitting generation into hundreds of tiny denoising steps — and Latent Diffusion ([Chapter 13](13-latent-diffusion.md)) combines both directly by running diffusion inside a VAE's latent space.

## Summary

- A VAE pairs a latent-variable decoder $p_\theta(x \mid z)$ with an amortised encoder $q_\phi(z \mid x)$ trained by maximising the ELBO $= \log p_\theta(x) - D_{\mathrm{KL}}(q_\phi(z \mid x) \| p_\theta(z \mid x))$.
- The ELBO balances reconstruction fidelity $\mathbb{E}_q[\log p_\theta(x \mid z)]$ against prior regularisation $D_{\mathrm{KL}}(q_\phi(z \mid x) \| p(z))$.
- The reparameterisation trick $z = \mu_\phi + \sigma_\phi \odot \varepsilon$ enables low-variance backpropagation through stochastic sampling.
- Blurriness stems from pixelwise averaging, the KL bottleneck, and forward-KL mass covering.

## Exercises

**Exercise 9.1.** Starting from $\mathcal{L}_{\theta,\phi}(x) = \mathbb{E}_{q_\phi(z \mid x)}\!\left[\log \frac{p_\theta(x \mid z)p(z)}{q_\phi(z \mid x)}\right]$, derive the reconstruction-minus-KL form.

<details>
<summary>Solution</summary>

Split the logarithm:

$$\log\frac{p_\theta(x \mid z)p(z)}{q_\phi(z \mid x)} = \log p_\theta(x \mid z) - \log\frac{q_\phi(z \mid x)}{p(z)}.$$

Taking expectations under $q_\phi(z \mid x)$ gives $\mathbb{E}_{q_\phi}[\log p_\theta(x \mid z)] - D_{\mathrm{KL}}(q_\phi(z \mid x) \,\|\, p(z))$.

</details>

**Exercise 9.2.** Prove that for $\varepsilon \sim \mathcal{N}(0, 1)$, the REINFORCE estimator $X = (\mu + \varepsilon)^2 \varepsilon$ has variance $\mu^4 + 14\mu^2 + 15$. (Hint: $\mathbb{E}[\varepsilon^4] = 3$, $\mathbb{E}[\varepsilon^6] = 15$, and odd moments vanish.)

<details>
<summary>Solution</summary>

Expand $X = a\varepsilon + b\varepsilon^2 + \varepsilon^3$ with $a = \mu^2$ and $b = 2\mu$. Then $\mathbb{E}[X] = b = 2\mu$, and

$$X^2 = a^2\varepsilon^2 + b^2\varepsilon^4 + \varepsilon^6 + 2ab\varepsilon^3 + 2a\varepsilon^4 + 2b\varepsilon^5.$$

Taking expectations yields $\mathbb{E}[X^2] = a^2 + 3b^2 + 15 + 6a = \mu^4 + 12\mu^2 + 15 + 6\mu^2 = \mu^4 + 18\mu^2 + 15$. Subtracting $(\mathbb{E}[X])^2 = 4\mu^2$ gives $\mathrm{Var}[X] = \mu^4 + 14\mu^2 + 15$.

</details>

**Exercise 9.3.** Suppose the isotropic Gaussian decoder variance $s^2$ is also learned. For a fixed squared reconstruction error $r = \|x - \mathrm{Dec}(z)\|^2$ in $d$ dimensions, minimise $-\log p_\theta(x \mid z)$ over $s$. What is the optimal $s^2$, and what does this imply for the effective $\beta$?

<details>
<summary>Solution</summary>

$$-\log p_\theta(x \mid z) = \frac{d}{2}\log(2\pi s^2) + \frac{r}{2s^2}.$$

Differentiating with respect to $s$ and setting to zero gives $\frac{d}{s} - \frac{r}{s^3} = 0 \implies s^2 = r/d$, the per-pixel MSE. Thus the effective $\beta = 2s^2 = 2r/d$ shrinks automatically as reconstructions improve (though in practice $s$ is often lower-bounded to avoid instability as $s \to 0$).

</details>

**Exercise 9.4.** If posterior collapse occurs ($q_\phi(z \mid x) = p(z)$ for all $x$), what happens to both terms of the ELBO and what does the decoder learn?

<details>
<summary>Solution</summary>

The KL term vanishes ($0$), and the reconstruction term becomes $\mathbb{E}_{p(z)}[\log p_\theta(x \mid z)]$ with $z$ carrying zero information about $x$. The optimal decoder ignores $z$ and models the marginal data distribution — a blurry average image for an independent-pixel decoder, or a full unconditional model (with a useless latent space) for an autoregressive decoder.

</details>
