# 3. Information and Divergences

Training a generative model means moving the model distribution $p_\theta$ close to the data distribution $p_{\text{data}}$. To optimise "closeness" we need a numerical discrepancy between distributions. This chapter introduces entropy, cross-entropy, Kullback–Leibler (KL) divergence, Jensen–Shannon (JS) divergence, and Wasserstein distance [[murphy2023]](../references.md#murphy2023), [[prince2023]](../references.md#prince2023). The choice of divergence is not a technical detail: it directly governs whether a model blurs across modes (VAEs) or collapses onto a subset of them (GANs).

## Information content and entropy

How surprised are we when an event of probability $p$ occurs? Shannon's answer is $-\log p$: a certain event ($p = 1$) carries zero surprise, rare events carry large surprise, and independent events add ($-\log(p_1 p_2) = -\log p_1 - \log p_2$). The **entropy** of a distribution is its expected surprise:

$$H(p) = \mathbb{E}_{x \sim p}[-\log p(x)] = -\sum_x p(x)\log p(x) \quad \text{or} \quad -\int p(x)\log p(x)\,\mathrm{d}x.$$

Base-2 logarithms measure entropy in *bits*; natural logarithms (used throughout this guide) measure it in *nats*.

**Worked example.** A fair coin has $H = -2 \cdot 0.5 \ln 0.5 = \ln 2 \approx 0.693\text{ nat}$ ($1\text{ bit}$). A $90\%$ biased coin has $H = -0.9\ln 0.9 - 0.1\ln 0.1 \approx 0.325\text{ nat}$ — more predictable means lower entropy. For a continuous Gaussian $\mathcal{N}(\mu, \sigma^2)$, the differential entropy is $\frac{1}{2}\ln(2\pi e \sigma^2)$, which equals $\approx 1.419\text{ nat}$ at $\sigma = 1$. Among all continuous distributions with a given variance, the Gaussian maximises entropy.

## Cross-entropy

If data comes from $p$ but we assign probabilities using a model $q$, our average surprise is the **cross-entropy**:

$$H(p, q) = \mathbb{E}_{x \sim p}[-\log q(x)].$$

Standard classification cross-entropy is a special case where $p$ puts probability $1$ on the true label and $q$ is the network's softmax output.

## Kullback–Leibler divergence

The **Kullback–Leibler (KL) divergence** from $q$ to $p$ is the extra surprise incurred by encoding $p$ with $q$:

$$D_{\mathrm{KL}}(p \,\|\, q) = \mathbb{E}_{x \sim p}\!\left[\log \frac{p(x)}{q(x)}\right] = H(p, q) - H(p).$$

### Non-negativity of KL divergence

We first establish a tool used repeatedly across this guide (notably in the VAE ELBO derivation).

**Theorem (Jensen's inequality).** *If $f$ is concave, then $\mathbb{E}[f(X)] \le f(\mathbb{E}[X])$; if $f$ is convex, the inequality reverses. For strictly concave $f$, equality holds if and only if $X$ is constant almost surely.*

*Proof sketch.* A concave function lies on or below every tangent line. Let $\ell(x) = f(m) + f'(m)(x - m)$ be the tangent at $m = \mathbb{E}[X]$. Then $f(x) \le \ell(x)$ for all $x$; taking expectations gives $\mathbb{E}[f(X)] \le \mathbb{E}[\ell(X)] = f(m) + f'(m)(\mathbb{E}[X] - m) = f(m)$. $\blacksquare$

**Proposition (Gibbs' inequality).** *$D_{\mathrm{KL}}(p \,\|\, q) \ge 0$, with equality if and only if $p = q$ almost everywhere.*

*Proof.* Since $\log$ is strictly concave, Jensen's inequality gives

$$-D_{\mathrm{KL}}(p \,\|\, q) = \mathbb{E}_p\!\left[\log \frac{q(x)}{p(x)}\right] \le \log \mathbb{E}_p\!\left[\frac{q(x)}{p(x)}\right] = \log \int q(x)\,\mathrm{d}x = \log 1 = 0.$$

Equality holds iff $q(x)/p(x)$ is constant, which forces $p = q$ since both integrate to $1$. $\blacksquare$

KL is *not* a metric: it is asymmetric ($D_{\mathrm{KL}}(p \| q) \ne D_{\mathrm{KL}}(q \| p)$) and violates the triangle inequality. That asymmetry has profound consequences for generative models.

### KL divergence between two Gaussians

**Proposition.** *In one dimension,*

$$D_{\mathrm{KL}}\big(\mathcal{N}(\mu_1, \sigma_1^2) \,\|\, \mathcal{N}(\mu_2, \sigma_2^2)\big) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}.$$

*In $d$ dimensions,*

$$D_{\mathrm{KL}}\big(\mathcal{N}(\mu_1, \Sigma_1) \,\|\, \mathcal{N}(\mu_2, \Sigma_2)\big) = \frac{1}{2}\!\left[\mathrm{Tr}(\Sigma_2^{-1}\Sigma_1) + (\mu_2 - \mu_1)^\top \Sigma_2^{-1}(\mu_2 - \mu_1) - d + \log\frac{|\Sigma_2|}{|\Sigma_1|}\right].$$

*Proof (1D).* Subtracting log-densities gives $\log\frac{p(x)}{q(x)} = \log\frac{\sigma_2}{\sigma_1} - \frac{(x-\mu_1)^2}{2\sigma_1^2} + \frac{(x-\mu_2)^2}{2\sigma_2^2}$. Under $x \sim \mathcal{N}(\mu_1, \sigma_1^2)$, $\mathbb{E}[(x-\mu_1)^2] = \sigma_1^2$ and $\mathbb{E}[(x-\mu_2)^2] = \sigma_1^2 + (\mu_1 - \mu_2)^2$. Substituting produces the formula. $\blacksquare$

The special case $q = \mathcal{N}(0, 1)$ appears directly in the VAE objective ([Chapter 9](09-vae.md)):

$$D_{\mathrm{KL}}\big(\mathcal{N}(\mu, \sigma^2) \,\|\, \mathcal{N}(0, 1)\big) = \frac{1}{2}\big(\sigma^2 + \mu^2 - 1 - \log\sigma^2\big).$$

**Worked example.** For $\mu = 0.5$ and $\sigma = 0.8$: $\sigma^2 = 0.64$, $\mu^2 = 0.25$, $-\ln 0.64 \approx 0.446$, so

$$D_{\mathrm{KL}} = \tfrac{1}{2}(0.64 + 0.25 - 1 + 0.446) = 0.168\text{ nat}.$$

At $\mu = 0, \sigma = 1$ the KL vanishes. Moving $\mu$ away from $0$ costs $\mu^2/2$, while shrinking $\sigma \to 0$ sends $-\log\sigma^2 \to +\infty$ — preventing a VAE encoder from collapsing each image onto a zero-width point.

## Maximum likelihood equals minimising forward KL

In the infinite-data limit, the MLE objective from [Chapter 2](02-probability.md) converges to

$$\frac{1}{n}\sum_{i=1}^n \log p_\theta(x^{(i)}) \xrightarrow{n \to \infty} \mathbb{E}_{x \sim p_{\text{data}}}[\log p_\theta(x)] = -H(p_{\text{data}}, p_\theta) = -D_{\mathrm{KL}}(p_{\text{data}} \,\|\, p_\theta) - H(p_{\text{data}}).$$

Because $H(p_{\text{data}})$ does not depend on $\theta$,

$$\arg\max_\theta \mathbb{E}_{p_{\text{data}}}[\log p_\theta] = \arg\min_\theta D_{\mathrm{KL}}(p_{\text{data}} \,\|\, p_\theta).$$

Maximum likelihood minimises the **forward KL** from data to model.

## Forward vs. reverse KL: mass-covering vs. mode-seeking

Suppose $p$ is a bimodal mixture of two equal Gaussians centred at $-2$ and $+2$ with $\sigma = 0.5$, and we fit a single unimodal Gaussian $q = \mathcal{N}(\mu, \sigma^2)$. The model cannot represent both peaks cleanly, so the two KL directions produce dramatically different optima:

- **Forward KL** $D_{\mathrm{KL}}(p \,\|\, q) = \mathbb{E}_p[\log p - \log q]$ averages over the *data*. Wherever $p(x) > 0$, $q(x)$ must remain non-negligible or $-\log q(x)$ blows up. The optimum matches the mixture's mean and variance: $\mu = 0$, $\sigma = \sqrt{0.25 + 4} \approx 2.062$. This is **mass-covering** (mean-seeking): it covers both peaks, at the price of placing substantial probability in the empty valley between them.
- **Reverse KL** $D_{\mathrm{KL}}(q \,\|\, p) = \mathbb{E}_q[\log q - \log p]$ averages over the *model*. Placing $q$ where $p \approx 0$ is severely penalised, whereas missing one peak costs only $\ln 2 \approx 0.693$. The optimum locks onto a single peak ($\mu = +2$ or $-2$, $\sigma = 0.5$). This is **mode-seeking**.

![Fitting a single Gaussian to a bimodal distribution under forward KL (mass-covering) and reverse KL (mode-seeking)](../figures/03-forward-reverse-kl.svg)

This duality echoes throughout the rest of the guide: likelihood-based models (VAEs, diffusion) behave like forward KL — covering all modes, sometimes blurring across uncertain regions — whereas GANs behave closer to reverse KL, producing sharp samples while risking **mode collapse** ([Chapter 8](08-gan.md)).

## Jensen–Shannon divergence

Symmetrising KL via the mixture $m = \frac{1}{2}(p + q)$ yields the **Jensen–Shannon (JS) divergence**:

$$\mathrm{JS}(p, q) = \frac{1}{2}D_{\mathrm{KL}}(p \,\|\, m) + \frac{1}{2}D_{\mathrm{KL}}(q \,\|\, m).$$

$\mathrm{JS}$ is symmetric, bounded in $[0, \ln 2]$, and vanishes iff $p = q$. In [Chapter 8](08-gan.md) we prove that an idealised GAN game minimises $\mathrm{JS}(p_{\text{data}}, p_G)$ [[goodfellow2014]](../references.md#goodfellow2014).

### The disjoint-support problem

Whenever $p$ and $q$ have non-overlapping supports, $m = p/2$ where $p > 0$ and $m = q/2$ where $q > 0$, so

$$\mathrm{JS}(p, q) = \frac{1}{2}\mathbb{E}_p[\ln 2] + \frac{1}{2}\mathbb{E}_q[\ln 2] = \ln 2,$$

*regardless of how close the two distributions are*. For two point masses $\delta_0$ and $\delta_\theta$, $\mathrm{JS}(\delta_0, \delta_\theta) = \ln 2$ whether $\theta = 0.001$ or $\theta = 1000$. The gradient with respect to $\theta$ is identically zero. Because high-dimensional data lives on thin manifolds, initial model and data manifolds almost surely fail to overlap — the theoretical root of vanishing GAN gradients [[arjovsky2017principled]](../references.md#arjovsky2017principled).

## Wasserstein distance

The **Wasserstein-1 distance** (earth mover's distance) measures the minimum cost of transporting probability mass from $p$ to $q$:

$$W_1(p, q) = \inf_{\gamma \in \Pi(p, q)} \mathbb{E}_{(x, y) \sim \gamma}\big[\|x - y\|\big],$$

where $\Pi(p, q)$ is the set of all joint distributions (**couplings**) with marginals $p$ and $q$. For $\delta_0$ and $\delta_\theta$, the unique coupling moves all mass by distance $|\theta|$, giving $W_1(\delta_0, \delta_\theta) = |\theta|$: smooth and informative everywhere. In one dimension, $W_1(p, q) = \int |F_p(x) - F_q(x)|\,\mathrm{d}x$.

![Comparison of Jensen-Shannon divergence (flat at ln 2) and Wasserstein-1 distance (linear) between two point masses](../figures/03-js-wasserstein.svg)

Wasserstein distance reappears twice in this guide: motivating Wasserstein GAN ([Chapter 8](08-gan.md)) [[arjovsky2017wgan]](../references.md#arjovsky2017wgan), and through optimal transport couplings that straighten flow-matching trajectories ([Chapter 16](16-straight-paths.md)) [[tong2024otcfm]](../references.md#tong2024otcfm).

Both KL and JS belong to the family of **$f$-divergences** $D_f(p \| q) = \mathbb{E}_q[f(p/q)]$ (for convex $f$ with $f(1) = 0$; $f(t) = t\log t$ gives KL). Because $f$-divergences compare density ratios pointwise without using the metric geometry of the ambient space, they break down on disjoint supports; Wasserstein explicitly uses ambient distance $\|x - y\|$.

## Summary

- Entropy measures average surprise; cross-entropy measures surprise under a wrong model; KL divergence is their difference and is always non-negative by Jensen's inequality.
- Gaussian KL has a closed form, providing the regularisation term in VAEs.
- MLE minimises forward KL (mass-covering); reverse KL is mode-seeking.
- JS divergence saturates at $\ln 2$ with zero gradient on disjoint supports, whereas Wasserstein distance preserves geometric gradients.

## Exercises

**Exercise 3.1.** Use Jensen's inequality to show that a discrete distribution over $K$ outcomes has entropy at most $\ln K$, with equality iff the distribution is uniform.

<details>
<summary>Solution</summary>

$$H(p) = \mathbb{E}_p\!\left[\ln \frac{1}{p(x)}\right] \le \ln \mathbb{E}_p\!\left[\frac{1}{p(x)}\right] = \ln \sum_{x:\,p(x)>0} p(x)\frac{1}{p(x)} \le \ln K.$$

Equality requires $1/p(x)$ to be constant (Jensen) and all $K$ outcomes to have positive probability, i.e., $p(x) = 1/K$.

</details>

**Exercise 3.2.** Compute both $D_{\mathrm{KL}}(\mathcal{N}(1, 1) \,\|\, \mathcal{N}(0, 4))$ and $D_{\mathrm{KL}}(\mathcal{N}(0, 4) \,\|\, \mathcal{N}(1, 1))$. Why do they differ?

<details>
<summary>Solution</summary>

Using the 1D Gaussian KL formula:

$$D_{\mathrm{KL}}(\mathcal{N}(1, 1) \,\|\, \mathcal{N}(0, 4)) = \ln 2 + \frac{1 + 1}{8} - \frac{1}{2} \approx 0.693 + 0.25 - 0.5 = 0.443\text{ nat}.$$

In reverse:

$$D_{\mathrm{KL}}(\mathcal{N}(0, 4) \,\|\, \mathcal{N}(1, 1)) = \ln\frac{1}{2} + \frac{4 + 1}{2} - \frac{1}{2} \approx -0.693 + 2.5 - 0.5 = 1.307\text{ nat}.$$

The wider Gaussian ($\sigma = 2$) places substantial mass in tails where the narrower Gaussian ($\sigma = 1$) has near-zero density; integrating against the wider distribution heavily penalises those tails.

</details>

**Exercise 3.3.** Minimise $D_{\mathrm{KL}}(\mathcal{N}(\mu, \sigma^2) \,\|\, \mathcal{N}(0, 1)) = \frac{1}{2}(\sigma^2 + \mu^2 - 1 - \ln \sigma^2)$ with respect to $\sigma > 0$ for fixed $\mu$.

<details>
<summary>Solution</summary>

Differentiating gives $\frac{\partial}{\partial \sigma} = \sigma - \frac{1}{\sigma} = 0 \implies \sigma = 1$, where the KL equals $\mu^2/2$.

</details>

**Exercise 3.4.** Show in 1D that minimising forward KL $D_{\mathrm{KL}}(p \,\|\, \mathcal{N}(\mu, \sigma^2))$ matches the mean and variance of $p$.

<details>
<summary>Solution</summary>

Minimising $D_{\mathrm{KL}}(p \| q)$ is equivalent to maximising $\mathbb{E}_p[\ln q] = -\ln\sigma - \frac{1}{2\sigma^2}\mathbb{E}_p[(x - \mu)^2] + \text{const}$. Setting the $\mu$-derivative to zero gives $\mu = \mathbb{E}_p[x]$; setting the $\sigma$-derivative to zero gives $-\frac{1}{\sigma} + \frac{1}{\sigma^3}\mathbb{E}_p[(x-\mu)^2] = 0 \implies \sigma^2 = \mathrm{Var}_p[x]$. For the bimodal example in the text, $\mathrm{Var}_p[x] = 0.25 + 4 = 4.25$, so $\sigma = \sqrt{4.25} \approx 2.062$.

</details>

**Exercise 3.5.** Compute $\mathrm{JS}(p, q)$ and $W_1(p, q)$ for $p = \mathcal{U}(0, 1)$ and $q = \mathcal{U}(\theta, \theta + 1)$ as functions of $\theta \in [0, 2]$. What happens for $\theta \ge 1$?

<details>
<summary>Solution</summary>

For $0 \le \theta \le 1$, the mixture $m = \frac{1}{2}(p + q)$ equals $1$ on the overlap $[\theta, 1]$ and $\frac{1}{2}$ on $[0, \theta)$ and $(1, 1 + \theta]$. Thus $D_{\mathrm{KL}}(p \| m) = \int_0^\theta \ln(1 / \frac{1}{2})\,\mathrm{d}x = \theta \ln 2$, and by symmetry $D_{\mathrm{KL}}(q \| m) = \theta \ln 2$, giving $\mathrm{JS}(p, q) = \theta \ln 2$. Every point shifts right by $\theta$, so $W_1(p, q) = \theta$. Once $\theta \ge 1$, the supports separate: $\mathrm{JS}$ freezes at $\ln 2$ while $W_1 = \theta$ keeps increasing linearly.

</details>
