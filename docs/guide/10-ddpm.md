# 10. Denoising Diffusion (DDPM)

GANs generate in a single step but rely on an unstable game; VAEs train stably via ELBO but blur fine detail. **Diffusion models** [[sohldickstein2015]](../references.md#sohldickstein2015), [[ho2020]](../references.md#ho2020) break this deadlock by decomposing generation from noise to data into *hundreds of tiny denoising steps*, turning every step into a simple supervised regression problem. This chapter derives the **Denoising Diffusion Probabilistic Model (DDPM)** from scratch using only the Gaussian identities of [Chapter 2](02-probability.md) and the ELBO of [Chapter 9](09-vae.md) [[luo2022]](../references.md#luo2022), [[chan2024]](../references.md#chan2024).

## The two-process idea

A diffusion model defines two Markov chains:

- A **forward process** that gradually adds small amounts of Gaussian noise to a clean data sample $x_0$ over $T$ steps until $x_T$ is indistinguishable from $\mathcal{N}(0, \mathbf{I})$. This process is **fixed** — it has no learned parameters.
- A **reverse process** that starts from pure noise $x_T \sim \mathcal{N}(0, \mathbf{I})$ and removes noise one small step at a time using a **learned neural network**.

Because each forward step adds only a small perturbation, reversing it ("what tiny noise was just added?") is dramatically easier than synthesising an entire image from scratch in one shot.

## The forward process

Given a variance schedule $\beta_1, \dots, \beta_T \in (0, 1)$, define

$$q(x_t \mid x_{t-1}) = \mathcal{N}\big(x_t;\; \sqrt{1 - \beta_t}\,x_{t-1},\; \beta_t \mathbf{I}\big), \qquad t = 1, \dots, T.$$

Equivalently, $x_t = \sqrt{1 - \beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\varepsilon_t$ with $\varepsilon_t \sim \mathcal{N}(0, \mathbf{I})$. The shrinkage factor $\sqrt{1 - \beta_t}$ preserves unit variance ($\mathrm{Var}[x_{t-1}] = 1 \implies \mathrm{Var}[x_t] = (1 - \beta_t) + \beta_t = 1$), making this a **variance-preserving (VP)** process. Writing $\beta_t = \beta(t)\Delta t$ and expanding $\sqrt{1 - \beta_t} \approx 1 - \frac{1}{2}\beta_t$ recovers the Euler–Maruyama step of the Ornstein–Uhlenbeck / VP-SDE from [Chapter 6](06-ode-sde.md).

Set $\alpha_t = 1 - \beta_t$ and $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$.

### Closed-form sampling at any timestep

**Proposition.** *For every $t \in \{1, \dots, T\}$,*

$$q(x_t \mid x_0) = \mathcal{N}\big(x_t;\; \sqrt{\bar{\alpha}_t}\,x_0,\; (1 - \bar{\alpha}_t)\mathbf{I}\big), \qquad x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon, \quad \varepsilon \sim \mathcal{N}(0, \mathbf{I}).$$

*Proof.* By induction. Base case $t = 1$ holds by definition. Assuming the claim for $t - 1$,

$$x_t = \sqrt{\alpha_t}\big(\sqrt{\bar{\alpha}_{t-1}}\,x_0 + \sqrt{1 - \bar{\alpha}_{t-1}}\,\varepsilon'\big) + \sqrt{1 - \alpha_t}\,\varepsilon_t = \sqrt{\bar{\alpha}_t}\,x_0 + \underbrace{\sqrt{\alpha_t(1 - \bar{\alpha}_{t-1})}\,\varepsilon' + \sqrt{1 - \alpha_t}\,\varepsilon_t}_{\text{sum of independent Gaussians}}.$$

By [Chapter 2](02-probability.md), the noise variance is $\alpha_t(1 - \bar{\alpha}_{t-1}) + (1 - \alpha_t) = 1 - \bar{\alpha}_t$. $\blacksquare$

This identity makes training fast: we can jump straight to any timestep $t$ in a single vector operation without simulating steps $1, \dots, t - 1$.

### Noise schedules

Ho et al. [[ho2020]](../references.md#ho2020) used $T = 1000$ with a **linear schedule** from $\beta_1 = 10^{-4}$ to $\beta_T = 0.02$, giving $\bar{\alpha}_{250} \approx 0.524$, $\bar{\alpha}_{500} \approx 0.0786$, $\bar{\alpha}_{750} \approx 0.0034$, and $\bar{\alpha}_{1000} \approx 4 \times 10^{-5}$. A schedule's profile is best summarised by its **signal-to-noise ratio (SNR)**:

$$\mathrm{SNR}(t) = \frac{\bar{\alpha}_t}{1 - \bar{\alpha}_t}.$$

Because the linear schedule destroys signal too rapidly (spending hundreds of steps near pure noise), Nichol and Dhariwal [[nichol2021]](../references.md#nichol2021) introduced the **cosine schedule**:

$$\bar{\alpha}_t = \frac{f(t)}{f(0)}, \qquad f(t) = \cos^2\!\left(\frac{t/T + s}{1 + s}\cdot\frac{\pi}{2}\right), \quad s = 0.008,$$

where $\bar{\alpha}_{500} \approx 0.49$ decays much more evenly across $t$ [[kingma2021vdm]](../references.md#kingma2021vdm).

![Linear vs cosine noise schedules: signal and noise coefficients (left) and log-SNR (right)](../figures/10-noise-schedules.svg)

![Forward diffusion process gradually turning 2D two-moons data into standard Gaussian noise](../figures/10-forward-moons.svg)

<Demo name="ForwardDiffusion" title="Forward diffusion on an image and a 1D density" :slide="12">
Scrub the timestep slider to compare linear and cosine schedules on a real image alongside the closed-form 1D marginal density $q(x_t)$.
</Demo>

## The reverse process and exact posterior

To generate data, we reverse the chain from $x_T \sim \mathcal{N}(0, \mathbf{I})$. When $\beta_t$ is small, the true reverse transition $q(x_{t-1} \mid x_t)$ is approximately Gaussian [[feller1949]](../references.md#feller1949), so we parameterise it as

$$p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\big(x_{t-1};\; \mu_\theta(x_t, t),\; \sigma_t^2 \mathbf{I}\big).$$

Crucially, although $q(x_{t-1} \mid x_t)$ is intractable, conditioning on $x_0$ makes the posterior **exact and Gaussian**:

**Proposition (Forward-process posterior).**

$$q(x_{t-1} \mid x_t, x_0) = \mathcal{N}\big(x_{t-1};\; \tilde{\mu}_t(x_t, x_0),\; \tilde{\beta}_t \mathbf{I}\big),$$

$$\tilde{\mu}_t(x_t, x_0) = \frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t}{1 - \bar{\alpha}_t}\,x_0 + \frac{\sqrt{\alpha_t}\,(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t}\,x_t, \qquad \tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\,\beta_t.$$

*Proof.* By Bayes' rule and the Markov property, $q(x_{t-1} \mid x_t, x_0) \propto q(x_t \mid x_{t-1})\,q(x_{t-1} \mid x_0)$. As a function of $x_{t-1}$, the first factor is a Gaussian with mean $x_t/\sqrt{\alpha_t}$ and precision $\alpha_t/\beta_t$; the second has mean $\sqrt{\bar{\alpha}_{t-1}}\,x_0$ and precision $1/(1 - \bar{\alpha}_{t-1})$. Multiplying two Gaussians ([Chapter 2](02-probability.md)) adds their precisions:

$$\frac{1}{\tilde{\beta}_t} = \frac{\alpha_t}{\beta_t} + \frac{1}{1 - \bar{\alpha}_{t-1}} = \frac{\alpha_t(1 - \bar{\alpha}_{t-1}) + \beta_t}{\beta_t(1 - \bar{\alpha}_{t-1})} = \frac{1 - \bar{\alpha}_t}{\beta_t(1 - \bar{\alpha}_{t-1})},$$

and takes the precision-weighted mean:

$$\tilde{\mu}_t = \tilde{\beta}_t\!\left(\frac{\alpha_t}{\beta_t}\cdot\frac{x_t}{\sqrt{\alpha_t}} + \frac{\sqrt{\bar{\alpha}_{t-1}}\,x_0}{1 - \bar{\alpha}_{t-1}}\right) = \frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t}\,x_t + \frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t}{1 - \bar{\alpha}_t}\,x_0. \quad \blacksquare$$

## From the variational bound to simple noise prediction

Treating $x_{1:T}$ as latents, the exact same Jensen derivation as in VAEs yields the diffusion ELBO:

$$\log p_\theta(x_0) \ge \mathbb{E}_q\!\left[\log\frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)}\right].$$

Applying Bayes' rule $q(x_t \mid x_{t-1}) = \frac{q(x_{t-1} \mid x_t, x_0)\,q(x_t \mid x_0)}{q(x_{t-1} \mid x_0)}$ for $t \ge 2$ telescopes all intermediate $q(x_t \mid x_0)$ terms, leaving:

$$\log p_\theta(x_0) \ge \underbrace{\mathbb{E}_q[\log p_\theta(x_0 \mid x_1)]}_{L_0} - \sum_{t=2}^T \underbrace{\mathbb{E}_q\!\Big[D_{\mathrm{KL}}\big(q(x_{t-1} \mid x_t, x_0) \,\|\, p_\theta(x_{t-1} \mid x_t)\big)\Big]}_{L_{t-1}} - \underbrace{D_{\mathrm{KL}}\big(q(x_T \mid x_0) \,\|\, p(x_T)\big)}_{L_T}.$$

Here $L_T$ has no learnable parameters and is $\approx 0$. Each $L_{t-1}$ is a KL divergence between two Gaussians; with fixed variance $\sigma_t^2$, it reduces to squared error between means:

$$L_{t-1} = \frac{1}{2\sigma_t^2}\,\mathbb{E}_q\big\|\tilde{\mu}_t(x_t, x_0) - \mu_\theta(x_t, t)\big\|^2 + \text{const}.$$

### Noise parameterisation ($\mathcal{L}_{\text{simple}}$)

Substituting $x_0 = (x_t - \sqrt{1 - \bar{\alpha}_t}\,\varepsilon)/\sqrt{\bar{\alpha}_t}$ into $\tilde{\mu}_t$ simplifies cleanly to

$$\tilde{\mu}_t = \frac{1}{\sqrt{\alpha_t}}\!\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\,\varepsilon\right).$$

Parameterising the model identically in terms of a **noise-prediction network** $\varepsilon_\theta(x_t, t)$,

$$\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\!\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\,\varepsilon_\theta(x_t, t)\right),$$

turns $L_{t-1}$ into weighted MSE on $\varepsilon$. Ho et al. [[ho2020]](../references.md#ho2020) discovered that dropping the timestep-dependent prefactor improves sample quality markedly:

$$\mathcal{L}_{\text{simple}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}\{1..T\},\; x_0 \sim p_{\text{data}},\; \varepsilon \sim \mathcal{N}(0, \mathbf{I})}\!\Big[\big\|\varepsilon - \varepsilon_\theta\big(\sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon,\, t\big)\big\|^2\Big].$$

Dropping the weight re-weights the ELBO to emphasise higher-noise timesteps where global composition is formed [[kingma2023]](../references.md#kingma2023). The entire probabilistic machinery collapses into one clean supervised regression loss: *given a noisy image $x_t$ and timestep $t$, predict the Gaussian noise $\varepsilon$ that was added.*

### Training and sampling algorithms

- **Training:** sample $x_0 \sim p_{\text{data}}$, $t \sim \mathcal{U}\{1, \dots, T\}$, $\varepsilon \sim \mathcal{N}(0, \mathbf{I})$; form $x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1 - \bar{\alpha}_t}\varepsilon$; take a gradient step on $\|\varepsilon - \varepsilon_\theta(x_t, t)\|^2$.
- **Sampling:** draw $x_T \sim \mathcal{N}(0, \mathbf{I})$; for $t = T, \dots, 1$, draw $z \sim \mathcal{N}(0, \mathbf{I})$ (with $z = 0$ at $t = 1$) and update

$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\!\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\,\varepsilon_\theta(x_t, t)\right) + \sigma_t z,$$

where $\sigma_t^2 = \beta_t$ or $\sigma_t^2 = \tilde{\beta}_t$ (or learned as in [[nichol2021]](../references.md#nichol2021)).

## What the network predicts: $\hat{x}_0$ and error amplification

From any noise prediction $\varepsilon_\theta(x_t, t)$ we can form the implied one-step clean-data estimate:

$$\hat{x}_0(x_t) = \frac{x_t - \sqrt{1 - \bar{\alpha}_t}\,\varepsilon_\theta(x_t, t)}{\sqrt{\bar{\alpha}_t}}.$$

Because MSE trains $\varepsilon_\theta$ to approximate the conditional expectation, $\hat{x}_0 \approx \mathbb{E}[x_0 \mid x_t]$. At high noise, $\hat{x}_0$ collapses near the dataset mean and amplifies any noise-prediction error by $\sqrt{(1 - \bar{\alpha}_t)/\bar{\alpha}_t}$!

**Worked example.** Consider a single pixel at $t = 500$ under the linear schedule ($\bar{\alpha}_{500} = 0.0786$, $\sqrt{\bar{\alpha}} = 0.280$, $\sqrt{1 - \bar{\alpha}} = 0.960$). With clean value $x_0 = 2.0$ and noise $\varepsilon = 0.5$, we observe $x_{500} = 0.280 \cdot 2 + 0.960 \cdot 0.5 = 1.041$. If the network predicts $\hat{\varepsilon} = 0.45$ (an error of just $0.05$), then $\hat{x}_0 = (1.041 - 0.960 \cdot 0.45)/0.280 = 2.171$ — an error of $0.171$, amplified by $3.4\times$. At $t = 1000$, this gain reaches $157\times$. That is why we never jump straight to $\hat{x}_0$ from high noise, but instead step gently toward it and re-predict.

<Demo name="PixelCalc" title="Single-pixel noise prediction error amplification" :slide="37">
Vary $t$ and the prediction error $\Delta\varepsilon$ to inspect the amplification factor $\sqrt{1 - \bar{\alpha}_t}/\sqrt{\bar{\alpha}_t}$ under linear and cosine schedules.
</Demo>

![DDPM reverse sampling on 8 Gaussians showing noisy samples x_t and clean predictions x0_hat across timesteps](../figures/10-reverse-8gauss.svg)

<Demo name="DenoiseStrip" title="Real Stable Diffusion denoising trajectory: x_t vs. x̂₀" :slide="16">
Compare the noisy latent $x_t$ with the model's one-step clean prediction $\hat{x}_0$ along a real Stable Diffusion trajectory: global composition emerges first, fine detail last.
</Demo>

## How many steps are needed?

We can subsample the reverse trajectory on a sparser grid $T = \tau_S > \dots > \tau_1 > \tau_0 = 0$ with effective step variance $\beta'_i = 1 - \bar{\alpha}_{\tau_i}/\bar{\alpha}_{\tau_{i-1}}$. On 2D benchmarks, 100 steps match 1000 steps closely, 20 steps remain strong, and below 10 steps stochastic DDPM degrades rapidly.

![DDPM sample quality vs number of sampling steps across four 2D datasets](../figures/10-steps-quality.svg)

<Demo name="DdpmSampler" title="DDPM and DDIM sampling in 2D: quality vs. steps" :slide="15">
Run pretrained 2D DDPM and DDIM samplers in the browser across 5 to 1000 steps and inspect mode coverage and precision.
</Demo>

## Alternative parameterisations: $x_0$, $\varepsilon$, and $v$

Given $x_t$, predicting $\varepsilon$, $x_0$, or **velocity $v$** [[salimans2022prog]](../references.md#salimans2022prog) are linearly interchangeable:

- **$\varepsilon$-prediction:** well-conditioned at low noise (high SNR); amplifies error by $\sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ at high noise.
- **$x_0$-prediction:** well-conditioned at high noise; amplifies implied noise error by $\sqrt{\bar{\alpha}_t/(1-\bar{\alpha}_t)}$ at low noise.
- **$v$-prediction:** $v = \sqrt{\bar{\alpha}_t}\,\varepsilon - \sqrt{1 - \bar{\alpha}_t}\,x_0$, well-conditioned at both ends, with $\hat{x}_0 = \sqrt{\bar{\alpha}_t}\,x_t - \sqrt{1 - \bar{\alpha}_t}\,v$ and $\hat{\varepsilon} = \sqrt{1 - \bar{\alpha}_t}\,x_t + \sqrt{\bar{\alpha}_t}\,v$. This is a close cousin of flow-matching velocity ([Chapter 15](15-flow-matching.md)).

## Summary

- The fixed forward process corrupts $x_0$ in closed form: $x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon$.
- Conditioning on $x_0$ gives an exact Gaussian posterior $q(x_{t-1} \mid x_t, x_0)$.
- Rewriting the variational lower bound in terms of noise prediction and dropping the SNR weight yields $\mathcal{L}_{\text{simple}} = \mathbb{E}[\|\varepsilon - \varepsilon_\theta(x_t, t)\|^2]$.
- The implied clean estimate $\hat{x}_0 = \mathbb{E}[x_0 \mid x_t]$ amplifies error by $\sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ at high noise, necessitating iterative denoising.
- Reducing the hundreds of reverse steps is the central challenge solved in [Chapter 11](11-score-sde.md) and [Chapter 15](15-flow-matching.md).

## Exercises

**Exercise 10.1.** For $\beta_1 = 0.1$, $\beta_2 = 0.2$, $x_0 = 2$, and $x_2 = 1$, compute the mean and variance of $q(x_1 \mid x_2, x_0)$.

<details>
<summary>Solution</summary>

$\alpha_1 = 0.9$, $\alpha_2 = 0.8$, $\bar{\alpha}_1 = 0.9$, $\bar{\alpha}_2 = 0.72$. The posterior coefficients are:
- on $x_2$: $\sqrt{0.8} \cdot 0.1 / 0.28 = 0.3194$,
- on $x_0$: $\sqrt{0.9} \cdot 0.2 / 0.28 = 0.6776$.

Hence $\tilde{\mu}_2 = 0.3194(1) + 0.6776(2) = 1.675$, and $\tilde{\beta}_2 = (0.1 \cdot 0.2)/0.28 = 0.0714$.

</details>

**Exercise 10.2.** Under the linear schedule with $\bar{\alpha}_T = 4.04 \times 10^{-5}$ and $x_0 = 1$, compute $L_T = D_{\mathrm{KL}}(q(x_T \mid x_0) \,\|\, \mathcal{N}(0, 1))$. Why can we ignore this term?

<details>
<summary>Solution</summary>

With $\mu = \sqrt{\bar{\alpha}_T} = 0.00636$ and $\sigma^2 = 1 - \bar{\alpha}_T$,

$$L_T = \frac{1}{2}(\sigma^2 + \mu^2 - 1 - \ln \sigma^2) = -\frac{1}{2}\ln(1 - 4.04 \times 10^{-5}) \approx 2.02 \times 10^{-5}\text{ nat}.$$

It is both negligible and completely independent of $\theta$.

</details>

**Exercise 10.3.** From $v = \sqrt{\bar{\alpha}}\,\varepsilon - \sqrt{1 - \bar{\alpha}}\,x_0$ and $x_t = \sqrt{\bar{\alpha}}\,x_0 + \sqrt{1 - \bar{\alpha}}\,\varepsilon$, verify that $\hat{x}_0 = \sqrt{\bar{\alpha}}\,x_t - \sqrt{1 - \bar{\alpha}}\,v$ and $\hat{\varepsilon} = \sqrt{1 - \bar{\alpha}}\,x_t + \sqrt{\bar{\alpha}}\,v$.

<details>
<summary>Solution</summary>

$$\sqrt{\bar{\alpha}}\,x_t - \sqrt{1 - \bar{\alpha}}\,v = \bar{\alpha} x_0 + \sqrt{\bar{\alpha}(1 - \bar{\alpha})}\,\varepsilon - \sqrt{\bar{\alpha}(1 - \bar{\alpha})}\,\varepsilon + (1 - \bar{\alpha})x_0 = x_0.$$

Similarly, $\sqrt{1 - \bar{\alpha}}\,x_t + \sqrt{\bar{\alpha}}\,v = \sqrt{\bar{\alpha}(1 - \bar{\alpha})}\,x_0 + (1 - \bar{\alpha})\varepsilon + \bar{\alpha}\varepsilon - \sqrt{\bar{\alpha}(1 - \bar{\alpha})}\,x_0 = \varepsilon$.

</details>

**Exercise 10.4.** When $\sigma_t^2 = \tilde{\beta}_t$, show that the ELBO weight on $\|\varepsilon - \varepsilon_\theta\|^2$ is $\frac{\beta_t}{2\alpha_t(1 - \bar{\alpha}_{t-1})}$. Compare this weight at $t = 2$ versus $t = 1000$ under the linear schedule: which noise levels does $\mathcal{L}_{\text{simple}}$ emphasise relative to the ELBO?

<details>
<summary>Solution</summary>

Substituting $\tilde{\beta}_t = \beta_t(1 - \bar{\alpha}_{t-1})/(1 - \bar{\alpha}_t)$ into $\frac{\beta_t^2}{2\tilde{\beta}_t \alpha_t (1 - \bar{\alpha}_t)}$ cancels $(1 - \bar{\alpha}_t)$ and one $\beta_t$, leaving $\frac{\beta_t}{2\alpha_t(1 - \bar{\alpha}_{t-1})}$.
- At $t = 2$: $\beta_2 \approx 1.2 \times 10^{-4}$, $1 - \bar{\alpha}_1 = 10^{-4}$, weight $\approx 0.6$.
- At $t = 1000$: $\beta_{1000} = 0.02$, $1 - \bar{\alpha}_{999} \approx 1$, weight $\approx 0.01$.

The true ELBO weights low-noise fine-detail steps roughly $60\times$ more heavily; uniform weighting in $\mathcal{L}_{\text{simple}}$ shifts relative emphasis onto high-noise steps where global structure is decided, improving perceptual quality.

</details>
