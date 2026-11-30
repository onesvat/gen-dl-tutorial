# Notation

Consistent mathematical notation used throughout the guide. Where diffusion and flow matching use opposite time directions, the convention is stated explicitly at the top of each chapter.

| Symbol | Meaning |
|---|---|
| $x$, $x_0$ / $x_1$ | Data sample ($x_0$ in diffusion chapters; $x_1$ in flow matching chapters) |
| $z$, $\varepsilon$ | Latent vector or standard Gaussian noise drawn from $\mathcal{N}(0, \mathbf{I})$ |
| $p_{\text{data}}$ | True (unknown) data distribution |
| $p_\theta$, $q_\phi$ | Model (generative) distribution and approximate posterior (encoder) distribution |
| $\mathcal{N}(\mu, \Sigma)$ | Multivariate Gaussian distribution with mean $\mu$ and covariance $\Sigma$ |
| $\mathbf{I}$ | Identity matrix |
| $\mathbb{E}_{x \sim p}[f(x)]$ | Expectation of $f(x)$ under $p$ |
| $\mathrm{Var}[X]$, $\mathrm{Cov}(X, Y)$ | Variance and covariance |
| $H(p)$, $H(p, q)$ | Shannon entropy and cross-entropy (in nats unless noted as bits) |
| $D_{\mathrm{KL}}(p \,\|\, q)$, $\mathrm{JS}(p, q)$ | Kullback–Leibler and Jensen–Shannon divergences |
| $W_1(p, q)$ | Wasserstein-1 (earth mover's) distance |
| $\beta_t$, $\alpha_t = 1 - \beta_t$, $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$ | Discrete diffusion variance schedule and cumulative signal factor |
| $\mathrm{SNR}(t) = \bar{\alpha}_t / (1 - \bar{\alpha}_t)$ | Signal-to-noise ratio at timestep $t$ |
| $\varepsilon_\theta(x_t, t)$ | Learned noise-prediction network |
| $\hat{x}_0$, $\hat{x}_1$ | One-step clean data prediction ($\mathbb{E}[\text{clean} \mid x_t]$) |
| $s(x) = \nabla_x \log p(x)$ | Score function (gradient of log-density with respect to data) |
| $v_\theta(x, t)$, $u_t(x)$ | Learned and target velocity fields in flow matching |
| $W_t$, $\bar{W}_t$ | Forward and reverse-time Brownian motion (Wiener process) |
| $c$, $\varnothing$ | Conditioning input (class label or text prompt) and null (unconditional) token |
| $w$ | Classifier-free guidance (CFG) scale |
| $E$, $D$ | Autoencoder encoder and decoder (in GANs, $D$ denotes the discriminator and $G$ the generator) |
| $f$, $p$, $N$, $d$, $L$ | VAE spatial downsampling factor, DiT patch size, token count, hidden dimension, and block depth |
| $\mathrm{sg}[\cdot]$ | Stop-gradient operator (identity in forward pass, zero derivative in backward pass) |
| $\odot$ | Elementwise (Hadamard) product |

## Colour convention

In all figures and embedded browser demos across this guide:
- **Orange** (`#c9561b`) represents noise, prior samples, or model/generated distributions.
- **Blue** (`#20639b`) represents real data, signal, or target distributions.
- **Dark ink** (`#1e293b`) represents neural networks, operators, and axes.
