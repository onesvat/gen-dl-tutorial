# 20. Discrete Visual & Autoregressive Models

Continuous latent diffusion and flow matching dominate megapixel image synthesis, yet a parallel lineage treats images the way large language models treat text: **compress an image into discrete integer tokens, then model the token sequence**. Discrete visual models bring exact likelihoods, seamless integration with multimodal LLMs ([Chapter 25](25-multimodal-audio.md)), and strong scaling laws. This chapter covers vector-quantised tokenisers (**VQ-VAE**, **VQGAN**), discrete diffusion (**D3PM**), parallel masked generation (**MaskGIT**), and **next-scale visual autoregression (VAR)**.

## Discrete tokenisation: VQ-VAE and VQGAN

### VQ-VAE

A **Vector-Quantised VAE (VQ-VAE)** [[vandenoord2017]](../references.md#vandenoord2017) replaces the continuous Gaussian latent of [Chapter 9](09-vae.md) with a finite **codebook** $\mathcal{E} = \{e_1, \dots, e_K\} \subset \mathbb{R}^d$. An encoder maps an image $x$ to a spatial grid of vectors $z_e(x) \in \mathbb{R}^{h \times w \times d}$; each spatial vector is replaced by its nearest codebook entry:

$$k^* = \arg\min_{k \in \{1, \dots, K\}} \|z_e - e_k\|_2, \qquad z_q = e_{k^*}.$$

Because $\arg\min$ has zero gradient almost everywhere, gradients pass from the decoder input $z_q$ to the encoder output $z_e$ via the **straight-through estimator**:

$$z_q^{\text{st}} = z_e + \mathrm{sg}[z_q - z_e],$$

where $\mathrm{sg}[\cdot]$ is the stop-gradient operator (forward pass equals $z_q$; backward pass has $\partial z_q^{\text{st}}/\partial z_e = \mathbf{I}$). The training loss combines reconstruction, codebook learning, and encoder commitment:

$$\mathcal{L}_{\text{VQ}} = \|x - D(z_q^{\text{st}})\|^2 + \underbrace{\|\mathrm{sg}[z_e] - e_{k^*}\|^2}_{\text{codebook loss}} + \beta\underbrace{\|z_e - \mathrm{sg}[e_{k^*}]\|^2}_{\text{commitment loss}},$$

with typical $\beta \approx 0.25$. In practice, the codebook loss is often replaced by exponential moving average (EMA) updates of codebook entries to prevent unused "dead" codes (**codebook collapse**).

### VQGAN

Just as LDM upgraded the continuous VAE with perceptual and adversarial losses, **VQGAN** [[esser2021vqgan]](../references.md#esser2021vqgan) adds LPIPS and a PatchGAN discriminator to VQ-VAE, enabling aggressive $16\times$ spatial compression ($256 \times 256 \to 16 \times 16 = 256$ discrete tokens) with sharp reconstructions. A decoder-only Transformer then models the raster-ordered token sequence via standard next-token cross-entropy:

$$p_\theta(s) = \prod_{i=1}^{hw} p_\theta(s_i \mid s_{<i}).$$

**Worked example.** A $256 \times 256$ image with $f = 16$ and codebook size $K = 1024$ becomes $16 \times 16 = 256$ tokens of $\log_2 1024 = 10\text{ bits}$ each — $2{,}560\text{ bits}$ total, versus $256 \cdot 256 \cdot 3 \cdot 8 = 1{,}572{,}864\text{ bits}$ raw ($614\times$ bitrate compression).

## Discrete diffusion: D3PM

Can we run diffusion directly on discrete tokens without continuous Gaussian noise? **D3PM (Discrete Denoising Diffusion Probabilistic Models)** [[austin2021d3pm]](../references.md#austin2021d3pm) replaces the Gaussian forward kernel with a Markov transition matrix $Q_t \in \mathbb{R}^{K \times K}$ over categorical states:

$$q(x_t \mid x_{t-1}) = \mathrm{Cat}(x_t;\; x_{t-1} Q_t), \qquad q(x_t \mid x_0) = \mathrm{Cat}(x_t;\; x_0 \bar{Q}_t), \quad \bar{Q}_t = Q_1 Q_2 \cdots Q_t.$$

Two canonical forward corruption matrices are:

1. **Uniform transition:** with probability $\beta_t$, replace the token with a uniformly random category; as $t \to T$, $q(x_t \mid x_0)$ converges to uniform over $\{1, \dots, K\}$.
2. **Absorbing-state (mask) transition:** add a special `[MASK]` token; at each step, unmasked tokens transition to `[MASK]` with probability $\beta_t$ and stay masked forever.

The reverse model predicts $p_\theta(\tilde{x}_0 \mid x_t)$ and uses the exact categorical posterior $q(x_{t-1} \mid x_t, \tilde{x}_0) \propto q(x_t \mid x_{t-1}) q(x_{t-1} \mid \tilde{x}_0)$. Absorbing-state D3PM revealed a deep connection: **masked token modelling is discrete-state diffusion**.

## Parallel masked generation: MaskGIT

Raster-order VQGAN still requires $256$ sequential Transformer passes for a $16 \times 16$ token grid. **MaskGIT** [[chang2022maskgit]](../references.md#chang2022maskgit) replaces causal attention with a **bidirectional Transformer** trained to predict randomly masked VQGAN tokens (with masking ratio drawn from a cosine schedule).

At inference, MaskGIT starts from all $N$ tokens masked and decodes in only $8\text{--}16$ parallel iterations:

1. Predict categorical probabilities for every currently masked position in parallel.
2. Sample tokens at all masked positions and rank them by model confidence (plus Gumbel temperature noise for diversity).
3. Keep the top $n_k$ most confident tokens fixed according to a **cosine unmasking schedule** (unmasking few tokens early when uncertainty is high, and many tokens late once structure is fixed), re-masking the rest for the next iteration.

MaskGIT achieves up to $30\text{--}64\times$ faster sampling than raster autoregressive models while allowing bidirectional global context at every step.

## Next-scale prediction: Visual Autoregressive Modeling (VAR)

Raster scanning imposes an unnatural 1D order on 2D images: the top-left pixel cannot see the bottom-right pixel, and nearby pixels in the same column sit far apart in sequence index. **VAR** [[tian2024var]](../references.md#tian2024var) redefines visual autoregression as **coarse-to-fine next-scale prediction**:

$$p(r_1, r_2, \dots, r_K) = \prod_{k=1}^K p\big(r_k \mid r_1, r_2, \dots, r_{k-1}\big),$$

where $r_k \in \{1, \dots, V\}^{h_k \times w_k}$ is a residual quantised token map at resolution scale $k$ (e.g., $1\times 1 \to 2\times 2 \to 3\times 3 \to \dots \to 16\times 16$). Within each scale, all tokens attend to each other bidirectionally and are predicted **in parallel**; across scales, attention is strictly causal.

- **Speed:** generating $K = 10$ scales requires only $10$ Transformer passes instead of $256$!
- **Scaling:** VAR exhibits clean power-law scaling with model size and compute, surpassing DiT-XL/2 in ImageNet $256 \times 256$ FID while sampling an order of magnitude faster.

## Summary

- VQ-VAE and VQGAN quantise spatial features into discrete codebook indices using straight-through gradients and perceptual/adversarial losses.
- D3PM extends diffusion to discrete spaces via categorical transition matrices; absorbing-state `[MASK]` diffusion bridges diffusion and masked language/image modelling.
- MaskGIT decodes VQGAN tokens in 8–16 parallel bidirectional steps using confidence-based cosine unmasking.
- VAR replaces raster next-token prediction with coarse-to-fine next-scale prediction, combining causal scaling laws with fast parallel decoding per scale.

## Exercises

**Exercise 20.1.** Explain why removing the commitment loss $\beta\|z_e - \mathrm{sg}[e_{k^*}]\|^2$ in VQ-VAE can destabilise training.

<details>
<summary>Solution</summary>

Without the commitment loss, the codebook vectors $e_k$ are pulled toward $z_e$, but the encoder outputs $z_e$ have no incentive to stay close to the codebook. Encoder activations can grow arbitrarily in norm faster than the codebook tracks them, causing quantisation error and training instability.

</details>

**Exercise 20.2.** For an absorbing-state D3PM with constant per-step mask probability $\beta = 0.05$, what is the probability that a token remains unmasked after $t = 20$ steps?

<details>
<summary>Solution</summary>

Each step keeps an unmasked token unmasked with probability $1 - \beta = 0.95$. After 20 independent steps, $(0.95)^{20} \approx 0.3585$ ($35.9\%$ remain unmasked; $64.1\%$ are `[MASK]`).

</details>

**Exercise 20.3.** Compare the number of sequential forward passes needed to generate a $16 \times 16$ token grid under: (a) raster VQGAN, (b) MaskGIT with 12 iterations, and (c) VAR with 10 scales ($1^2, 2^2, 3^2, 4^2, 5^2, 6^2, 8^2, 10^2, 13^2, 16^2$). Also compute the total number of tokens in VAR's multi-scale pyramid.

<details>
<summary>Solution</summary>

Sequential passes: (a) $256$, (b) $12$, (c) $10$. Total VAR tokens across all 10 scales: $1 + 4 + 9 + 16 + 25 + 36 + 64 + 100 + 169 + 256 = 680$ tokens (about $2.66\times$ the final-scale token count, decoded in $25.6\times$ fewer sequential passes than raster AR).

</details>
