# 14. Diffusion Transformers (DiT)

Latent diffusion solved the resolution bottleneck, yet its backbone remained a hand-crafted U-Net full of ad-hoc choices (resolution stages, skip connections, where to insert attention). In language and vision, meanwhile, uniform **Transformers** scaled predictably with compute. Peebles and Xie [[peebles2023]](../references.md#peebles2023) proved that replacing the U-Net with a plain Vision Transformer [[dosovitskiy2021]](../references.md#dosovitskiy2021) operating on latent patches — the **Diffusion Transformer (DiT)** — yields clean, predictable compute–quality scaling. Today's frontier image and video generators (SD3, FLUX, Lumina, Wan) are all descendants of DiT.

## Architecture: patchifying latents

DiT operates on $256 \times 256$ ImageNet latents $z \in \mathbb{R}^{32 \times 32 \times 4}$ from the Stable Diffusion VAE ($f = 8$):

1. **Patchify:** divide the $32 \times 32 \times 4$ latent into non-overlapping $p \times p$ patches and project each patch linearly to a $d$-dimensional token. The sequence length is

   $$N = \left(\frac{32}{p}\right)^2,$$

   giving $N = 16$ for $p = 8$, $N = 64$ for $p = 4$, and $N = 256$ for $p = 2$.
2. **2D positional embedding:** add fixed 2D sinusoidal positional embeddings to every token.
3. **$L$ DiT blocks:** standard pre-norm Transformer blocks conditioned on timestep $t$ and class label $y$ via **adaLN-Zero**.
4. **Unpatchify:** a final adaLN and linear layer project each token back to $p \times p \times 2c$ values (predicting both noise $\hat{\varepsilon}$ and diagonal variance $\hat{\Sigma}$ [[nichol2021]](../references.md#nichol2021)), reshaped to $32 \times 32 \times 8$.

<Demo name="PatchifyDemo" title="Patchify a real latent and compute DiT token cost" :slide="22">
Switch between patch sizes $p = 8, 4, 2, 1$ on a real $32 \times 32$ latent to see token counts quadruple each time $p$ halves, along with the live Transformer FLOP count.
</Demo>

## Conditioning with adaLN-Zero

Peebles and Xie systematically compared four ways of injecting conditioning $c = \mathrm{emb}(t) + \mathrm{emb}(y)$ into a Transformer block:

- **In-context:** append $\mathrm{emb}(t)$ and $\mathrm{emb}(y)$ as extra tokens.
- **Cross-attention:** add a cross-attention sublayer per block.
- **adaLN:** regress LayerNorm scale $\gamma$ and shift $\beta$ from $c$.
- **adaLN-Zero:** also regress residual gates $\alpha_1, \alpha_2$ from $c$, and **zero-initialise** the final linear layer of the conditioning MLP:

$$\begin{aligned}
(\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2) &= \mathrm{MLP}(c), \\
H &\leftarrow H + \alpha_1 \odot \mathrm{Attn}\big((1 + \gamma_1) \odot \mathrm{LN}(H) + \beta_1\big), \\
H &\leftarrow H + \alpha_2 \odot \mathrm{MLP}\big((1 + \gamma_2) \odot \mathrm{LN}(H) + \beta_2\big).
\end{aligned}$$

Because $\alpha_1 = \alpha_2 = 0$ at step $0$, **every DiT block starts as the exact identity map** $H \leftarrow H$, letting signals and gradients flow cleanly through deep stacks [[goyal2017]](../references.md#goyal2017). Yet gradients with respect to $\alpha_1$ are immediately nonzero ($\partial H_{\text{out}}/\partial \alpha_1 = \mathrm{Attn}(\cdot) \ne 0$), so blocks smoothly "open up" during early training.

<Demo name="DitBlockDiagram" title="DiT block with adaLN-Zero conditioning" :slide="23">
Structure of a single DiT block: conditioning $c$ generates six modulation vectors $(\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2)$ with zero-initialised residual gates.
</Demo>

<Demo name="AdaLNDemo" title="adaLN-Zero modulation on a toy token" :slide="40">
Step through LayerNorm, scale/shift $(1+\gamma)\odot\cdot + \beta$, and the residual gate $\alpha$ on an 8-dimensional token, and verify the exact identity behaviour at $\alpha = 0$.
</Demo>

### Conditioning ablation (DiT-XL/2, 400K steps, ImageNet 256, no CFG)

| Conditioning | FID-50K | Gflops |
|---|---|---|
| In-context | $35.24$ | $119.37$ |
| Cross-attention | $26.14$ | $137.62$ |
| adaLN | $25.21$ | $118.56$ |
| **adaLN-Zero** | **$19.47$** | **$118.64$** |

adaLN-Zero wins decisively with virtually zero extra compute over plain LayerNorm (cross-attention adds $+16\%$ compute). Note that adaLN-Zero excels for single-vector conditions (timestep, class, pooled text); full text token sequences still use cross-attention or joint multimodal attention (MMDiT below).

## Model sizes and compute–FID scaling

Pairing four ViT capacities (S: $L{=}12, d{=}384$; B: $12, 768$; L: $24, 1024$; XL: $28, 1152$) with three patch sizes $p \in \{8, 4, 2\}$ yields 12 models. From [Chapter 5](05-architectures.md), forward compute is

$$\text{Gflops (multiply–adds)} \approx \frac{L\,(12 N d^2 + 2 N^2 d)}{10^9}.$$

For DiT-XL ($L = 28, d = 1152$), this formula predicts $7.15, 28.80, 118.38$ Gflops for $p = 8, 4, 2$ — within $0.2\text{--}3\%$ of the paper's measured $7.39, 29.05, 118.64$ Gflops. Crucially, **parameters do not equal compute**: DiT-XL/8 and DiT-XL/2 both have $\approx 675\text{M}$ parameters, yet DiT-XL/2 processes $16\times$ more tokens and uses $16\times$ more compute.

The headline result of Peebles and Xie is that **compute (Gflops), not parameter count, governs FID**:

- DiT-S/2 ($6.06$ Gflops, $33\text{M}$ params) achieves FID $68.40$, virtually identical to DiT-B/4 ($5.56$ Gflops, $130\text{M}$ params, FID $68.38$).
- Across all 12 models, correlation between $\log(\text{Gflops})$ and FID is **$-0.93$**.
- Trained for 7M steps with CFG ($w = 1.5$), DiT-XL/2 reached FID **$2.27$** on ImageNet $256 \times 256$.

![DiT compute-FID scaling across all 12 model configurations and FLOP formula accuracy](../figures/14-dit-scaling.svg)

<Demo name="DitScaling" title="DiT compute–FID scaling (Peebles & Xie 2023, Table 4)" :slide="41">
Explore all 12 DiT configurations (S, B, L, XL across patch sizes 8, 4, 2) plotted by Gflops vs. ImageNet 256 FID.
</Demo>

## Scaling to text-to-image: MMDiT

To condition DiT on variable-length text prompts, **Stable Diffusion 3** [[esser2024sd3]](../references.md#esser2024sd3) introduced **MMDiT (Multimodal Diffusion Transformer)**: text tokens and image latent tokens are concatenated into one **joint self-attention** sequence while keeping separate modality-specific projections ($W_Q, W_K, W_V$, MLPs, and adaLN modulations) for text and image. Information flows bidirectionally — text updates image representations and image context refines text representations in every layer. Subsequent systems such as FLUX and **Lumina-Image-2.0** [[qin2025lumina]](../references.md#qin2025lumina) combine this with **Rotary Position Embeddings (RoPE)** and single-stream unified blocks ([Chapter 17](17-image-systems.md)).

## Summary

- DiT replaces the diffusion U-Net with a uniform Transformer operating on $p \times p$ patches of VAE latents ($N = (H/f/p)^2$ tokens).
- adaLN-Zero injects timestep and class conditioning by modulating LayerNorm and zero-initialising residual gates so every block starts as an identity map.
- Sample quality (FID) correlates strongly ($r = -0.93$) with forward compute $\approx L(12 N d^2 + 2 N^2 d)$ rather than parameter count alone.
- MMDiT extends DiT to text-to-image synthesis via joint text–image self-attention.

## Exercises

**Exercise 14.1.** Estimate the parameter count of DiT-XL/2 ($L = 28, d = 1152$) assuming $\approx 12 d^2$ Transformer weights and a $d \to 6d$ adaLN MLP per block. Compare with the reported $675\text{M}$ parameters.

<details>
<summary>Solution</summary>

- Transformer weights: $28 \cdot 12 \cdot 1152^2 \approx 445.9\text{M}$.
- adaLN modulation layers: $28 \cdot 6 \cdot 1152^2 \approx 223.0\text{M}$.
- Sum: $\approx 668.9\text{M}$. The remaining $\approx 6\text{M}$ come from the timestep MLP, class embedding table ($1001 \times 1152 \approx 1.15\text{M}$), patchify/unpatchify layers, and final adaLN. Remarkably, roughly one-third of all DiT parameters live in the adaLN modulation layers.

</details>

**Exercise 14.2.** For $512 \times 512$ images ($64 \times 64 \times 4$ latent), compute token counts and Gflops for DiT-XL with $p = 4$ and $p = 2$.

<details>
<summary>Solution</summary>

- $p = 4$: $N = (64/4)^2 = 256$, giving $\approx 118.4$ Gflops (identical to $256^2$ DiT-XL/2).
- $p = 2$: $N = (64/2)^2 = 1024$, giving $\approx 524.3$ Gflops.

Doubling both image resolution and patch size keeps token count and compute unchanged.

</details>

**Exercise 14.3.** In an adaLN-Zero block at initialisation ($\alpha_1 = 0$), what is $\partial H_{\text{out}} / \partial \gamma_1$? Which parameters receive nonzero gradients on the very first training step?

<details>
<summary>Solution</summary>

Because $H_{\text{out}} = H + \alpha_1 \odot \mathrm{Attn}(\cdot)$ and $\gamma_1$ enters only inside $\mathrm{Attn}$, we have $\partial H_{\text{out}}/\partial \gamma_1 = \alpha_1 \odot (\dots) = 0$. At step 0, only the rows producing $\alpha_1, \alpha_2$ receive nonzero gradients ($\partial H_{\text{out}}/\partial \alpha_1 = \mathrm{Attn}(\cdot) \ne 0$); once $\alpha$ moves away from $0$, gradients flow into $\gamma, \beta$, attention, and MLP weights.

</details>

**Exercise 14.4.** DiT-S/2 and DiT-B/4 have nearly identical Gflops. Which uses less parameter memory, and which has the larger attention matrix?

<details>
<summary>Solution</summary>

DiT-S/2 ($\approx 33\text{M}$ params) uses $4\times$ less parameter memory than DiT-B/4 ($\approx 130\text{M}$). However, S/2 has $N = 256$ tokens ($256^2 = 65{,}536$ attention entries per head), which is $16\times$ larger than B/4's $N = 64$ ($4{,}096$ entries).

</details>
