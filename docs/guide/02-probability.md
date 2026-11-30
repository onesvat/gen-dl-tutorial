# 2. Probability and Gaussians

Generative models learn probability distributions and sample from them, so probability is the native language of this guide. This chapter establishes every probabilistic tool used in later derivations [[bishop2024]](../references.md#bishop2024), [[murphy2023]](../references.md#murphy2023). Pay particular attention to the Gaussian section: four elementary properties of Gaussian distributions power almost every derivation in VAEs, diffusion, and flow matching.

## Random variables and densities

A **random variable** $X$ represents the numerical outcome of an uncertain experiment. Throughout this guide we work mainly with *continuous* random variables in $\mathbb{R}$ or $\mathbb{R}^d$, specified by a **probability density function (pdf)** $p(x)$:

$$P(X \in A) = \int_A p(x)\,\mathrm{d}x, \qquad p(x) \ge 0, \qquad \int_{\mathbb{R}^d} p(x)\,\mathrm{d}x = 1.$$

::: warning Density is not a probability
A density $p(x)$ can exceed $1$: the uniform distribution on $[0, 0.1]$ has density $p(x) = 10$ everywhere inside the interval. The probability of any single point is $0$; probabilities arise only by integrating $p(x)$ over a region. Intuitively, $p(x)\,\mathrm{d}x$ is the probability of landing inside an infinitesimal box of volume $\mathrm{d}x$ around $x$.
:::

Two random variables are described together by their **joint density** $p(x, y)$, yielding two fundamental rules:

$$\text{marginalisation:}\quad p(x) = \int p(x, y)\,\mathrm{d}y, \qquad \text{conditioning:}\quad p(y \mid x) = \frac{p(x, y)}{p(x)} \quad (p(x) > 0).$$

Rearranging conditioning gives the **product rule** $p(x, y) = p(x)\,p(y \mid x)$, which extends by induction to the **chain rule of probability**:

$$p(x_1, \dots, x_n) = p(x_1)\,p(x_2 \mid x_1)\,p(x_3 \mid x_1, x_2) \cdots p(x_n \mid x_1, \dots, x_{n-1}).$$

This chain rule underpins both autoregressive models ([Chapter 7](07-families.md), [Chapter 20](20-discrete-visual.md)) and the Markov forward process of diffusion ([Chapter 10](10-ddpm.md)). Two variables are **independent** when $p(x, y) = p(x)p(y)$, equivalently $p(y \mid x) = p(y)$.

### Bayes' theorem

Applying the product rule in both orders gives $p(x)p(y \mid x) = p(y)p(x \mid y)$, hence **Bayes' theorem**:

$$\underbrace{p(z \mid x)}_{\text{posterior}} = \frac{\overbrace{p(x \mid z)}^{\text{likelihood}}\;\overbrace{p(z)}^{\text{prior}}}{\underbrace{p(x)}_{\text{evidence}}}, \qquad p(x) = \int p(x \mid z)\,p(z)\,\mathrm{d}z.$$

Bayes' theorem plays two starring roles in this guide. In VAEs ([Chapter 9](09-vae.md)), $z$ is an unobserved latent code and $x$ is an observed image; because the evidence integral makes $p(z \mid x)$ intractable, we train an encoder network to approximate it. In classifier-free guidance ([Chapter 12](12-guidance.md)), writing $p(x \mid c) \propto p(c \mid x)\,p(x)$ lets us combine an unconditional score with a prompt-alignment signal.

**Worked example.** A box holds $90\%$ fair coins ($P(\text{H}) = 0.5$) and $10\%$ biased coins ($P(\text{H}) = 0.9$). We draw one coin at random, flip it three times, and observe three heads ($\text{HHH}$). What is the probability the coin is biased?

- Likelihoods: $p(\text{HHH} \mid \text{fair}) = 0.5^3 = 0.125$, $p(\text{HHH} \mid \text{biased}) = 0.9^3 = 0.729$.
- Evidence: $p(\text{HHH}) = 0.9 \times 0.125 + 0.1 \times 0.729 = 0.1125 + 0.0729 = 0.1854$.
- Posterior: $p(\text{biased} \mid \text{HHH}) = \frac{0.729 \times 0.1}{0.1854} \approx 0.393$.

Three observations nearly quadrupled our belief from $0.10$ to $0.393$.

## Expectation, variance and covariance

The **expectation** of $f(X)$ under $p$ is $\mathbb{E}_{x \sim p}[f(x)] = \int f(x)\,p(x)\,\mathrm{d}x$. Expectation is always linear: $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$, regardless of independence. The scalar **variance** is $\mathrm{Var}[X] = \mathbb{E}[(X - \mathbb{E}[X])^2] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$, and for vector $X \in \mathbb{R}^d$ with mean $\mu = \mathbb{E}[X]$, the symmetric positive semidefinite **covariance matrix** is

$$\mathrm{Cov}[X] = \mathbb{E}\big[(X - \mu)(X - \mu)^\top\big].$$

Two identities recur throughout diffusion derivations:

$$\mathrm{Cov}[AX + b] = A\,\mathrm{Cov}[X]\,A^\top, \qquad \mathrm{Var}[X + Y] = \mathrm{Var}[X] + \mathrm{Var}[Y] + 2\,\mathrm{Cov}[X, Y].$$

For independent unit-variance variables $X$ and $\varepsilon$, $\mathrm{Var}[aX + b\varepsilon] = a^2 + b^2$. Choosing $a^2 + b^2 = 1$ (as in $x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon$) preserves unit variance while progressively replacing signal with noise.

### Conditional expectation as the optimal MSE predictor

The conditional expectation $m(x) = \mathbb{E}[Y \mid X = x] = \int y\,p(y \mid x)\,\mathrm{d}y$ has a fundamental optimality property.

**Proposition (Conditional expectation minimises MSE).** *Among all functions $f(X)$ predicting $Y$ from $X$, the unique minimiser of $\mathbb{E}\big[\|Y - f(X)\|^2\big]$ is $f^*(x) = \mathbb{E}[Y \mid X = x]$.*

*Proof.* Write $Y - f(X) = \big(Y - m(X)\big) + \big(m(X) - f(X)\big)$ and expand the squared norm:

$$\mathbb{E}\|Y - f(X)\|^2 = \mathbb{E}\|Y - m(X)\|^2 + \mathbb{E}\|m(X) - f(X)\|^2 + 2\,\mathbb{E}\big[(Y - m(X))^\top (m(X) - f(X))\big].$$

Conditioning on $X$ in the cross term pulls $m(X) - f(X)$ outside the inner expectation, leaving $\mathbb{E}[Y - m(X) \mid X] = 0$. The remaining second term is non-negative and vanishes if and only if $f(X) = m(X)$ almost surely. $\blacksquare$

This may be the single most important proposition in generative modelling. Whenever we train a neural network with mean squared error (MSE), an expressive network with enough data converges to the **conditional expectation**: diffusion noise predictors learn $\mathbb{E}[\varepsilon \mid x_t]$ ([Chapter 10](10-ddpm.md)), and flow-matching velocity networks learn $\mathbb{E}[x_1 - x_0 \mid x_t]$ ([Chapter 15](15-flow-matching.md)). This also explains *blurriness*: when multiple clean outputs are consistent with an input, the conditional expectation averages over them.

## Gaussian distributions

The univariate **Gaussian (normal)** density is

$$\mathcal{N}(x; \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right).$$

In $d$ dimensions, with mean $\mu \in \mathbb{R}^d$ and positive definite covariance $\Sigma \in \mathbb{R}^{d \times d}$:

$$\mathcal{N}(x; \mu, \Sigma) = \frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}\exp\!\left(-\tfrac{1}{2}(x - \mu)^\top \Sigma^{-1} (x - \mu)\right),$$

whose logarithm is a quadratic form in $x$:

$$\log \mathcal{N}(x; \mu, \Sigma) = -\tfrac{1}{2}(x - \mu)^\top \Sigma^{-1}(x - \mu) - \tfrac{1}{2}\log|\Sigma| - \tfrac{d}{2}\log(2\pi).$$

When $\Sigma = \sigma^2\mathbf{I}$ (**isotropic** Gaussian), the quadratic term reduces to $-\|x - \mu\|^2/(2\sigma^2)$. Maximising Gaussian log-likelihood is literally equivalent to minimising squared error.

### Property 1: Linear transformations and reparameterisation

**Proposition.** *If $\varepsilon \sim \mathcal{N}(0, \mathbf{I})$, then $x = A\varepsilon + b$ follows $\mathcal{N}(b, AA^\top)$. Conversely, if $\Sigma = LL^\top$ (e.g., Cholesky factorisation), then $x = \mu + L\varepsilon \sim \mathcal{N}(\mu, \Sigma)$.*

Geometrically, $A$ stretches and rotates the spherical unit-Gaussian cloud into an ellipsoid whose shape is encoded by $AA^\top$ and whose centre is $b$. Both the VAE **reparameterisation trick** $z = \mu + \sigma \odot \varepsilon$ ([Chapter 9](09-vae.md)) and the closed-form diffusion forward step $x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon$ ([Chapter 10](10-ddpm.md)) are direct instances of this proposition.

![Affine transformation of a 2D standard Gaussian cloud into an elliptical Gaussian](../figures/02-gaussian-2d.svg)

### Property 2: Sums of independent Gaussians

If $X \sim \mathcal{N}(\mu_1, \Sigma_1)$ and $Y \sim \mathcal{N}(\mu_2, \Sigma_2)$ are independent, then

$$X + Y \sim \mathcal{N}(\mu_1 + \mu_2,\; \Sigma_1 + \Sigma_2).$$

Because $(X, Y)$ is jointly Gaussian and addition is a linear map, the sum stays Gaussian with added means and variances. This is why hundreds of consecutive Gaussian noise additions in diffusion collapse into a single closed-form step.

**Worked example.** Fix $x_0 = 2$ and apply two independent noise steps: $x_1 = \sqrt{0.9}\,x_0 + \sqrt{0.1}\,\varepsilon_1$ and $x_2 = \sqrt{0.8}\,x_1 + \sqrt{0.2}\,\varepsilon_2$. Substituting $x_1$ into $x_2$ yields

$$x_2 = \sqrt{0.72}\,x_0 + \underbrace{\sqrt{0.08}\,\varepsilon_1 + \sqrt{0.2}\,\varepsilon_2}_{\text{variance } 0.08 + 0.20 = 0.28} \stackrel{d}{=} \sqrt{0.72}\,x_0 + \sqrt{0.28}\,\varepsilon.$$

Two steps collapsed into one, with cumulative signal retention $\bar{\alpha}_2 = 0.9 \times 0.8 = 0.72$ and mean $\sqrt{0.72}\cdot 2 \approx 1.697$.

### Property 3: Conditioning jointly Gaussian vectors

**Theorem (Gaussian conditioning).** *Suppose $(a, b)$ are jointly Gaussian:*

$$\begin{pmatrix} a \\ b \end{pmatrix} \sim \mathcal{N}\!\left(\begin{pmatrix} \mu_a \\ \mu_b \end{pmatrix}, \begin{pmatrix} \Sigma_{aa} & \Sigma_{ab} \\ \Sigma_{ba} & \Sigma_{bb} \end{pmatrix}\right).$$

*Then $a \mid b \sim \mathcal{N}(\mu_{a \mid b}, \Sigma_{a \mid b})$, where*

$$\mu_{a \mid b} = \mu_a + \Sigma_{ab}\Sigma_{bb}^{-1}(b - \mu_b), \qquad \Sigma_{a \mid b} = \Sigma_{aa} - \Sigma_{ab}\Sigma_{bb}^{-1}\Sigma_{ba}.$$

*Proof.* Set $K = \Sigma_{ab}\Sigma_{bb}^{-1}$ and define the residual $r = a - Kb$. Being a linear function of $(a, b)$, $(r, b)$ is jointly Gaussian, and $\mathrm{Cov}[r, b] = \Sigma_{ab} - K\Sigma_{bb} = 0$. Uncorrelated jointly Gaussian vectors are independent, so $r \perp b$. Writing $a = r + Kb$ and conditioning on $b$ (so $Kb$ is constant) immediately gives $\mathbb{E}[a \mid b] = \mathbb{E}[r] + Kb = \mu_a + K(b - \mu_b)$ and $\mathrm{Cov}[a \mid b] = \mathrm{Cov}[r] = \Sigma_{aa} - \Sigma_{ab}\Sigma_{bb}^{-1}\Sigma_{ba}$. $\blacksquare$

**Worked example.** Let a scalar "data" variable $x_0 \sim \mathcal{N}(0, 1)$ be corrupted to $x_t = 0.6\,x_0 + 0.8\,\varepsilon$ with independent $\varepsilon \sim \mathcal{N}(0, 1)$. Then $\mathrm{Var}[x_t] = 0.36 + 0.64 = 1$ and $\mathrm{Cov}[x_0, x_t] = 0.6$. By the theorem,

$$\mathbb{E}[x_0 \mid x_t] = 0.6\,x_t, \qquad \mathrm{Var}[x_0 \mid x_t] = 1 - 0.6^2 = 0.64.$$

Observing $x_t = 1$ yields the optimal clean estimate $\hat{x}_0 = 0.6$, with posterior standard deviation $0.8$. As noise grows (the $0.6$ coefficient shrinks toward $0$), the optimal estimate shrinks toward the prior mean $0$ — the exact reason early diffusion denoising estimates $\hat{x}_0$ look grey and blurry.

### Property 4: Products of Gaussian densities

The product of two Gaussian densities over the same variable $x$ is proportional to another Gaussian:

$$\mathcal{N}(x; a, A)\,\mathcal{N}(x; b, B) \propto \mathcal{N}(x; c, C), \qquad C = (A^{-1} + B^{-1})^{-1}, \quad c = C(A^{-1}a + B^{-1}b).$$

*Proof sketch:* add the two quadratic log-densities and complete the square in $x$. **Precisions** (inverse covariances) add, and the new mean is the precision-weighted average. In [Chapter 10](10-ddpm.md), this identity gives the exact reverse diffusion posterior $q(x_{t-1} \mid x_t, x_0)$.

## Change of variables

Suppose $Z$ has known density $p_Z$ and $X = g(Z)$ for a differentiable, invertible map $g$. In 1D, probability mass in an infinitesimal interval is conserved: $p_X(x)\,|\mathrm{d}x| = p_Z(z)\,|\mathrm{d}z|$. In $d$ dimensions, the scalar derivative becomes the determinant of the Jacobian matrix:

$$p_X(x) = p_Z\big(g^{-1}(x)\big)\,\left|\det \frac{\partial g^{-1}(x)}{\partial x}\right| = p_Z(z)\,\left|\det \frac{\partial g(z)}{\partial z}\right|^{-1}.$$

The Jacobian determinant measures local volume distortion: stretching space dilutes probability density; compressing space concentrates it.

**Worked example.** Let $Z \sim \mathcal{N}(0, 1)$ and $X = e^Z$ (log-normal). Here $g^{-1}(x) = \ln x$ with derivative $1/x$, so $p_X(x) = \mathcal{N}(\ln x; 0, 1)/x$ for $x > 0$. At $x = 1$, $p_X(1) = \mathcal{N}(0; 0, 1) \approx 0.399$; at $x = e \approx 2.718$, $p_X(e) = \mathcal{N}(1; 0, 1)/e \approx 0.242 / 2.718 \approx 0.089$.

![Change of variables transforming a standard Gaussian under exp(z) into a log-normal density](../figures/02-change-of-variables.svg)

This formula is the exact foundation of **normalizing flows** ([Chapter 7](07-families.md)), and its continuous-time limit is the **continuity equation** ([Chapter 6](06-ode-sde.md)).

## Monte Carlo estimation

When an expectation cannot be integrated analytically, **Monte Carlo estimation** replaces it with an empirical average over i.i.d. samples $x^{(1)}, \dots, x^{(n)} \sim p$:

$$\mathbb{E}_{x \sim p}[f(x)] \approx \frac{1}{n}\sum_{i=1}^n f(x^{(i)}).$$

The estimator is **unbiased** and has variance $\mathrm{Var}[f(X)]/n$, so standard error shrinks at rate $1/\sqrt{n}$ — remarkably, independent of the dimension $d$. Every mini-batch loss in deep learning is a Monte Carlo estimate of an intractable population expectation.

![Monte Carlo estimation error decaying as 1/sqrt(n)](../figures/02-monte-carlo.svg)

## Maximum likelihood estimation

Given a parametric model $p_\theta$ and i.i.d. data $\{x^{(i)}\}_{i=1}^n$, **maximum likelihood estimation (MLE)** chooses $\theta$ to maximise the probability assigned to the training data:

$$\theta^* = \arg\max_\theta \prod_{i=1}^n p_\theta(x^{(i)}) = \arg\max_\theta \frac{1}{n}\sum_{i=1}^n \log p_\theta(x^{(i)}).$$

Taking logarithms turns products into sums and prevents floating-point underflow.

**Worked example.** For data $\{1.2, 0.7, 2.1\}$ and model $\mathcal{N}(\mu, 1)$, the log-likelihood is $-\frac{1}{2}\sum_i (x_i - \mu)^2 + \text{const}$. Setting its derivative to zero gives the sample mean $\mu^* = (1.2 + 0.7 + 2.1)/3 = 1.333$.

### Logits, softmax and probabilistic origins of loss functions

Neural networks output unconstrained real numbers called **logits**. For binary outcomes, a single logit $a \in \mathbb{R}$ maps to a probability via the **sigmoid** $\sigma(a) = 1/(1 + e^{-a})$. For $K$ classes, logits $a_1, \dots, a_K$ map to a probability vector via **softmax**:

$$\mathrm{softmax}(a)_k = \frac{e^{a_k}}{\sum_{j=1}^K e^{a_j}}.$$

Nearly every loss function in deep learning is a negative log-likelihood:

- **Gaussian model** $\mathcal{N}(y; f_\theta(x), \sigma^2\mathbf{I}) \implies$ **MSE** $\frac{1}{2\sigma^2}\|y - f_\theta(x)\|^2 + \text{const}$.
- **Bernoulli model** $\mathrm{Bernoulli}(y; \pi_\theta(x)) \implies$ **binary cross-entropy** $-y\log\pi_\theta - (1-y)\log(1-\pi_\theta)$.
- **Categorical softmax model** $\implies$ **cross-entropy** $-\log \pi_{\theta, y}(x)$.

## Summary

- Densities integrate to probabilities; marginalisation, conditioning, and Bayes' theorem govern all inference.
- Training with MSE targets the conditional expectation $\mathbb{E}[Y \mid X]$, explaining both denoising optimality and averaging blur.
- Four Gaussian properties — linear transport, independent sums, conditioning, and density products — drive the algebra of VAEs and diffusion.
- Change of variables tracks density via the Jacobian determinant; Monte Carlo estimates expectations at rate $1/\sqrt{n}$; MLE turns distributional assumptions into familiar losses.

## Exercises

**Exercise 2.1.** What is the density value of the uniform distribution on $[0, 0.25]$? Is this a probability?

<details>
<summary>Solution</summary>

Since $\int_0^{0.25} p(x)\,\mathrm{d}x = 0.25\,p = 1$, we have $p(x) = 4$ on $[0, 0.25]$. It is a probability *density*, not a probability; probabilities over subintervals $[a, b] \subseteq [0, 0.25]$ are $4(b - a) \le 1$.

</details>

**Exercise 2.2.** Let $\varepsilon \sim \mathcal{N}(0, \mathbf{I}_2)$, $A = \begin{pmatrix} 2 & 0 \\ 1 & 1 \end{pmatrix}$, and $b = (1, 0)^\top$. Find the mean, covariance matrix, and correlation coefficient between $x_1$ and $x_2$ for $x = A\varepsilon + b$.

<details>
<summary>Solution</summary>

$\mathbb{E}[x] = b = (1, 0)^\top$, and

$$\mathrm{Cov}[x] = AA^\top = \begin{pmatrix} 2 & 0 \\ 1 & 1 \end{pmatrix}\begin{pmatrix} 2 & 1 \\ 0 & 1 \end{pmatrix} = \begin{pmatrix} 4 & 2 \\ 2 & 2 \end{pmatrix}.$$

The correlation is $\rho = \frac{2}{\sqrt{4 \times 2}} = \frac{1}{\sqrt{2}} \approx 0.707$.

</details>

**Exercise 2.3.** Generalise the Gaussian conditioning example to $x_t = \sqrt{\bar{\alpha}}\,x_0 + \sqrt{1 - \bar{\alpha}}\,\varepsilon$ with independent $x_0, \varepsilon \sim \mathcal{N}(0, 1)$. Find $\mathbb{E}[x_0 \mid x_t]$ and $\mathrm{Var}[x_0 \mid x_t]$ and interpret the limits $\bar{\alpha} \to 1$ and $\bar{\alpha} \to 0$.

<details>
<summary>Solution</summary>

Here $\mathrm{Var}[x_t] = \bar{\alpha} + (1 - \bar{\alpha}) = 1$ and $\mathrm{Cov}[x_0, x_t] = \sqrt{\bar{\alpha}}$. By Gaussian conditioning,

$$\mathbb{E}[x_0 \mid x_t] = \sqrt{\bar{\alpha}}\,x_t, \qquad \mathrm{Var}[x_0 \mid x_t] = 1 - \bar{\alpha}.$$

As $\bar{\alpha} \to 1$ (zero noise), the estimate equals $x_t$ with zero variance. As $\bar{\alpha} \to 0$ (pure noise), the estimate collapses to the prior mean $0$ with full prior variance $1$: the observation carries no information.

</details>

**Exercise 2.4.** Prove the 1D Gaussian product rule $\mathcal{N}(x; a, \sigma_a^2)\,\mathcal{N}(x; b, \sigma_b^2) \propto \mathcal{N}(x; c, s^2)$ and find $c$ and $s^2$. What happens when $\sigma_a = \sigma_b$?

<details>
<summary>Solution</summary>

Adding the exponents gives

$$-\frac{(x-a)^2}{2\sigma_a^2} - \frac{(x-b)^2}{2\sigma_b^2} = -\frac{1}{2}\!\left(\frac{1}{\sigma_a^2} + \frac{1}{\sigma_b^2}\right)x^2 + x\!\left(\frac{a}{\sigma_a^2} + \frac{b}{\sigma_b^2}\right) + \text{const}.$$

Matching this to $-\frac{(x-c)^2}{2s^2} + \text{const}$ yields $\frac{1}{s^2} = \frac{1}{\sigma_a^2} + \frac{1}{\sigma_b^2}$ and $c = s^2\!\left(\frac{a}{\sigma_a^2} + \frac{b}{\sigma_b^2}\right)$. When $\sigma_a = \sigma_b = \sigma$, $c = (a + b)/2$ and $s^2 = \sigma^2/2$: averaging two equally precise measurements halves the variance.

</details>

**Exercise 2.5.** Let $Z \sim \mathcal{U}(0, 1)$ and $X = Z^2$. Find $p_X(x)$ using the change-of-variables formula, verify $\int_0^1 p_X(x)\,\mathrm{d}x = 1$, and relate this to Exercise 1.2.

<details>
<summary>Solution</summary>

Here $g^{-1}(x) = \sqrt{x}$ and $|\mathrm{d}g^{-1}/\mathrm{d}x| = \frac{1}{2\sqrt{x}}$, with $p_Z = 1$ on $(0, 1)$, so $p_X(x) = \frac{1}{2\sqrt{x}}$ for $x \in (0, 1]$. Integrating gives $\int_0^1 \frac{\mathrm{d}x}{2\sqrt{x}} = [\sqrt{x}]_0^1 = 1$. In Exercise 1.2, $g(u) = \sqrt{u}$ produced $p(x) = 2x$; squaring is the inverse map, piling density near $0$ instead of $1$.

</details>

**Exercise 2.6.** Derive the MLEs $\hat{\mu}$ and $\hat{\sigma}^2$ for i.i.d. scalar data $\{x_i\}_{i=1}^n$ under $\mathcal{N}(\mu, \sigma^2)$.

<details>
<summary>Solution</summary>

The log-likelihood is $\ell(\mu, \sigma^2) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^n(x_i - \mu)^2$. Setting $\partial \ell / \partial \mu = 0$ gives $\hat{\mu} = \frac{1}{n}\sum_i x_i = \bar{x}$. Setting $\partial \ell / \partial (\sigma^2) = -\frac{n}{2\sigma^2} + \frac{1}{2\sigma^4}\sum_i (x_i - \mu)^2 = 0$ gives $\hat{\sigma}^2 = \frac{1}{n}\sum_{i=1}^n(x_i - \bar{x})^2$.

</details>
