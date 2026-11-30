# 5. Architectures: CNN, U-Net, Transformer

The multilayer perceptron (MLP) of [Chapter 4](04-neural-networks.md) treats every input as a flat vector. For structured data such as images, that assumption is both wasteful and structurally wrong. This chapter introduces the three backbone architectures used across modern generative models: **convolutional neural networks (CNNs)** that exploit spatial structure, the **U-Net** that powered the first wave of diffusion models, and the **Transformer** that underpins today's largest image and video generators. We close by deriving the exact FLOP count of a Transformer block, which will explain Diffusion Transformer (DiT) scaling in [Chapter 14](14-dit.md) and video token budgets in [Chapter 18](18-video-systems.md).

## Why specialised architectures?

Flattening a $512 \times 512$ RGB image into a vector yields $786{,}432$ coordinates. Even a single hidden layer of just $64$ MLP units requires $786{,}432 \times 64 \approx 5 \times 10^7$ weights. Worse, an MLP ignores two fundamental properties of visual data:

- **Locality:** the meaning of a pixel is determined primarily by its neighbours; edges, corners, and textures live in small spatial patches.
- **Translation equivariance:** a cat on the left of a photograph is still a cat on the right; a pattern detector learned at one location should apply everywhere.

Convolution builds both inductive biases directly into the layer.

## Convolution

A **convolutional layer** slides a small weight window (a **kernel** of size $k \times k$) across the spatial grid and computes a weighted sum over the overlapping patch at every position. Given an input $x$ with $C_{\text{in}}$ channels, output channel $o$ at spatial position $(i, j)$ is

$$y_{o,i,j} = b_o + \sum_{c=1}^{C_{\text{in}}} \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} W_{o,c,u,v}\,x_{c,\,i+u,\,j+v}.$$

The same kernel $W$ is reused at every spatial coordinate (**weight sharing**), so the parameter count is independent of image resolution:

$$\text{parameters} = C_{\text{in}} \cdot C_{\text{out}} \cdot k^2 + C_{\text{out}}.$$

**Worked example.** An RGB input ($C_{\text{in}} = 3$) mapped to $C_{\text{out}} = 64$ channels with $3 \times 3$ kernels uses $3 \cdot 64 \cdot 9 + 64 = 1{,}792$ parameters. Achieving the same input–output dimensionality ($786{,}432 \to 512^2 \cdot 64 \approx 1.7 \times 10^7$) with a dense layer would require $\approx 1.3 \times 10^{13}$ parameters. Even local connectivity without weight sharing would require $512^2 \cdot 27 \cdot 64 \approx 4.5 \times 10^8$ parameters.

### Output dimensions and receptive field

With zero-padding $p$ on each border and stride $s$, an $n \times n$ input produces an $n_{\text{out}} \times n_{\text{out}}$ output where

$$n_{\text{out}} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1.$$

Setting $k = 3, p = 1, s = 1$ preserves spatial size; setting $s = 2$ halves it (**downsampling**). **Upsampling** doubles spatial size via nearest-neighbour interpolation followed by convolution, or via transposed convolution.

Stacking $L$ consecutive $3 \times 3$ convolutions gives each output neuron a **receptive field** of $(2L + 1) \times (2L + 1)$ input pixels, and downsampling multiplies that field exponentially. Deep layers therefore form a hierarchy from local edges to object parts to whole scenes.

## U-Net

Classification networks collapse an image to a single class vector. Denoising, by contrast, must produce an output of the *same spatial resolution* as the input — one prediction per pixel. The **U-Net** [[ronneberger2015]](../references.md#ronneberger2015) achieves this with a symmetric encoder–decoder layout:

- **Encoder path:** at each resolution level, several residual convolutional blocks are followed by $\downarrow 2$ downsampling; spatial resolution halves while channel count doubles, capturing global semantics ("what is where").
- **Bottleneck:** the lowest resolution, where receptive fields span the entire image.
- **Decoder path:** symmetric $\uparrow 2$ upsampling and convolutional blocks restoring the original resolution.
- **Skip connections:** each encoder level feeds directly into the matching decoder level by channel concatenation, restoring fine spatial detail lost during downsampling.

![U-Net architecture with encoder, bottleneck, decoder, skip connections, and timestep conditioning](../figures/05-unet.svg)

### Diffusion U-Net modifications

The U-Net used in diffusion models [[ho2020]](../references.md#ho2020) adds three ingredients to the original medical-segmentation design:

1. **Residual blocks** built from GroupNorm, SiLU, and $3 \times 3$ convolutions.
2. **Timestep conditioning:** the noise level $t$ is embedded into a vector and injected into every residual block so one shared network can denoise at all noise levels.
3. **Self-attention** at low spatial resolutions (e.g. $16 \times 16$ and $8 \times 8$), allowing distant regions of the image to coordinate globally. Text-to-image models such as Stable Diffusion additionally insert **cross-attention** layers to inject text tokens ([Chapter 13](13-latent-diffusion.md)) [[rombach2022]](../references.md#rombach2022).

## Timestep and positional embeddings

Feeding a raw integer $t \in \{1, \dots, 1000\}$ (or a token index) directly into a neural network is poorly conditioned across scales. The standard solution maps $t$ into a vector of sines and cosines across geometrically spaced frequencies [[vaswani2017]](../references.md#vaswani2017):

$$\mathrm{emb}(t) = \big[\sin(\omega_1 t), \dots, \sin(\omega_{d/2} t),\; \cos(\omega_1 t), \dots, \cos(\omega_{d/2} t)\big], \qquad \omega_k = 10000^{-k/(d/2)}.$$

High frequencies distinguish adjacent steps while low frequencies encode coarse position. Because $\cos(\omega_k(t - t')) = \cos(\omega_k t)\cos(\omega_k t') + \sin(\omega_k t)\sin(\omega_k t')$, the inner product $\mathrm{emb}(t)^\top \mathrm{emb}(t')$ depends only on $|t - t'|$ and decays smoothly with distance. In practice, $\mathrm{emb}(t)$ is passed through a small two-layer MLP before entering each block.

![Sinusoidal timestep embedding frequencies and cosine similarity around t=500](../figures/05-sinusoidal-embedding.svg)

## Attention

Convolution is local: two distant pixels interact only after many layers. **Attention** lets every element in a sequence attend to every other element with data-dependent weights [[vaswani2017]](../references.md#vaswani2017).

Let $X \in \mathbb{R}^{N \times d}$ be a sequence of $N$ **tokens** of dimension $d$. Linear projections form **queries**, **keys**, and **values**:

$$Q = X W_Q, \qquad K = X W_K, \qquad V = X W_V.$$

Scaled dot-product attention computes

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V.$$

The softmax is applied row-wise: row $i$ is a probability distribution over all $N$ tokens, and the $i$-th output token is the corresponding convex combination of value rows.

**Worked example.** Take $N = 3$ tokens with $d_k = 2$ and $Q = K$:

$$Q = K = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{pmatrix}, \qquad V = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 0.5 & 0.5 \end{pmatrix}.$$

Row 1 of $QK^\top / \sqrt{2}$ is $(1, 0, 1) / 1.414 \approx (0.707, 0, 0.707)$. Exponentiating gives $(2.028, 1.000, 2.028)$ with sum $5.056$, yielding attention weights $(0.401, 0.198, 0.401)$ and output

$$0.401\,(1, 0) + 0.198\,(0, 1) + 0.401\,(0.5, 0.5) = (0.602,\, 0.398).$$

Token 1 attends most strongly to itself and to the similar token 3.

![Attention weight matrix for the 3-token worked example](../figures/05-attention-weights.svg)

### Why divide by $\sqrt{d_k}$?

If the components of $q$ and $k$ are independent with mean $0$ and variance $1$, then $\mathrm{Var}[q^\top k] = d_k$. Without scaling, large $d_k$ pushes dot products into the saturated tails of softmax where gradients vanish; dividing by $\sqrt{d_k}$ restores unit variance.

### Multi-head, self- and cross-attention

- **Multi-head attention (MHA)** splits $d$ into $h$ heads of dimension $d_k = d / h$, computes attention independently per head with separate $(W_Q, W_K, W_V)$, concatenates the results, and applies an output projection $W_O$. Different heads specialise in different relationships.
- **Self-attention** draws $Q, K, V$ from the same sequence. **Cross-attention** draws $Q$ from one sequence (e.g. image tokens) and $K, V$ from another (e.g. text prompt tokens), letting every spatial location select the relevant words in the prompt ([Chapter 13](13-latent-diffusion.md)).
- **Positional information:** without positional embeddings, self-attention is **permutation equivariant** — shuffling the input rows shuffles the output rows identically (Exercise 5.4). Images therefore add 2D positional encodings (concatenating row and column sinusoidal embeddings, or using rotary embeddings, RoPE).

## Transformer block and FLOP accounting

A pre-norm **Transformer** block combines multi-head attention and a position-wise MLP, each wrapped in LayerNorm and a residual connection:

$$\begin{aligned}
H &\leftarrow H + \mathrm{MHA}\big(\mathrm{LN}(H)\big), \\
H &\leftarrow H + \mathrm{MLP}\big(\mathrm{LN}(H)\big), \qquad \mathrm{MLP}(u) = W_2\,\mathrm{GELU}(W_1 u), \quad W_1 \in \mathbb{R}^{4d \times d}.
\end{aligned}$$

Attention mixes information *across* tokens; the MLP processes each token *independently*. A Transformer stacks $L$ such blocks.

### Computational cost

Counting multiply–add operations (MACs) in one forward pass of a block with $N$ tokens and width $d$:

- $Q, K, V$ projections: $3 \cdot N d^2$.
- Attention scores $QK^\top$ and weighted values $AV$: $N^2 d + N^2 d = 2 N^2 d$.
- Output projection $W_O$: $N d^2$.
- MLP ($d \to 4d \to d$): $2 \cdot 4 N d^2 = 8 N d^2$.

Summing all terms gives

$$\text{MACs per Transformer block} \approx 12 N d^2 + 2 N^2 d.$$

(In FLOPs, counting a multiply and an add as two operations, this is $24 N d^2 + 4 N^2 d$.)

The first term scales **linearly** with $N$ and the second **quadratically**. The crossover occurs at $12 N d^2 = 2 N^2 d \iff N = 6d$:

- For image models ($d \approx 1152$, $N \in [256, 4096]$), the linear term dominates, though the quadratic term grows from $3.7\%$ of the linear term at $N = 256$ to $59\%$ at $N = 4096$.
- For video models ($N \sim 10^5$), the quadratic $2N^2 d$ term dominates overwhelmingly ([Chapter 18](18-video-systems.md)).

Naively storing the $N \times N$ attention matrix also costs $O(N^2)$ memory; FlashAttention computes it in tiled blocks to reduce memory to $O(N)$, while compute remains $O(N^2)$.

## Vision Transformer: turning an image into tokens

The **Vision Transformer (ViT)** [[dosovitskiy2021]](../references.md#dosovitskiy2021) applies a standard Transformer directly to images: split an $H \times W$ image into non-overlapping $p \times p$ **patches**, flatten each patch and project it linearly to dimension $d$, and add 2D positional embeddings. The token count is $N = HW / p^2$ (for example, $224 \times 224$ with $p = 16$ gives $N = 196$). In [Chapter 14](14-dit.md), Diffusion Transformers (DiT) apply this exact patchification to compressed VAE latents rather than raw pixels, and the formula $12 N d^2 + 2 N^2 d$ explains why halving the patch size $p$ increases compute by more than $4\times$.

## Summary

- Convolutions bake locality and translation equivariance into the architecture, making parameter count independent of image resolution.
- U-Net pairs an encoder–decoder hierarchy with skip connections so a network can capture global context while outputting full-resolution predictions; diffusion U-Nets add residual blocks, timestep embeddings, and low-resolution attention.
- Sinusoidal embeddings represent discrete timesteps and spatial positions smoothly across multiple frequencies.
- Scaled dot-product attention lets every token attend globally based on content; cross-attention bridges image and text sequences.
- One Transformer block costs $\approx 12 N d^2 + 2 N^2 d$ multiply–adds, transitioning from linear to quadratic scaling in token count $N$ around $N = 6d$.

## Exercises

**Exercise 5.1.** A $64 \times 64 \times 3$ input passes through three $3 \times 3$ convolutional layers: (1) $64$ channels, $p = 1, s = 1$; (2) $128$ channels, $p = 1, s = 2$; (3) $256$ channels, $p = 1, s = 2$. Find the output shape after each layer and the total number of parameters (including biases).

<details>
<summary>Solution</summary>

1. Layer 1: $64 \times 64 \times 64$; parameters $3 \cdot 64 \cdot 9 + 64 = 1{,}792$.
2. Layer 2: $\lfloor(64 + 2 - 3)/2\rfloor + 1 = 32$, so $32 \times 32 \times 128$; parameters $64 \cdot 128 \cdot 9 + 128 = 73{,}856$.
3. Layer 3: $16 \times 16 \times 256$; parameters $128 \cdot 256 \cdot 9 + 256 = 295{,}168$.

Total parameters: $1{,}792 + 73{,}856 + 295{,}168 = 370{,}816$.

</details>

**Exercise 5.2.** Compute the attention weights and output vectors for the second and third tokens in the 3-token worked example above.

<details>
<summary>Solution</summary>

- **Token 2:** scaled scores $(0, 0.707, 0.707)$, weights $(0.198, 0.401, 0.401)$, output $0.198(1, 0) + 0.401(0, 1) + 0.401(0.5, 0.5) = (0.398, 0.602)$.
- **Token 3:** scaled scores $(0.707, 0.707, 1.414)$, exponentials $(2.028, 2.028, 4.113)$ summing to $8.169$, weights $(0.248, 0.248, 0.503)$, output $0.248(1, 0) + 0.248(0, 1) + 0.503(0.5, 0.5) = (0.500, 0.500)$.

</details>

**Exercise 5.3.** Let $q, k \in \mathbb{R}^d$ have independent coordinates with mean $0$ and variance $1$. Prove that $\mathrm{Var}[q^\top k] = d$.

<details>
<summary>Solution</summary>

Write $q^\top k = \sum_{i=1}^d q_i k_i$. The terms are independent with mean $\mathbb{E}[q_i k_i] = \mathbb{E}[q_i]\mathbb{E}[k_i] = 0$, and each has variance

$$\mathrm{Var}[q_i k_i] = \mathbb{E}[q_i^2 k_i^2] - 0 = \mathbb{E}[q_i^2]\mathbb{E}[k_i^2] = 1 \cdot 1 = 1.$$

Summing variances of $d$ independent terms gives $\mathrm{Var}[q^\top k] = d$.

</details>

**Exercise 5.4.** Let $P$ be an $N \times N$ permutation matrix. Show that without positional embeddings, self-attention satisfies $\mathrm{Attn}(PX) = P\,\mathrm{Attn}(X)$.

<details>
<summary>Solution</summary>

Replacing $X$ by $PX$ transforms $Q \mapsto PQ$, $K \mapsto PK$, $V \mapsto PV$, so the score matrix becomes $S' = (PQ)(PK)^\top / \sqrt{d_k} = P S P^\top$. Applying softmax row-wise commutes with simultaneous row and column permutations: $\mathrm{softmax}(P S P^\top) = P\,\mathrm{softmax}(S)\,P^\top$. Multiplying by $PV$ and using $P^\top P = \mathbf{I}$ gives

$$\mathrm{Attn}(PX) = P\,\mathrm{softmax}(S)\,P^\top P V = P\,\mathrm{Attn}(X).$$

</details>

**Exercise 5.5.** Using $12 N d^2 + 2 N^2 d$, compute the total multiply–adds (in billions) for a Transformer with $d = 1152$ and $L = 28$ layers at $N = 256$ and $N = 1024$ tokens. By what factor does the cost grow when $N$ quadruples? At what $N$ does the quadratic term equal the linear term?

<details>
<summary>Solution</summary>

- **$N = 256$:** linear $12 \cdot 256 \cdot 1152^2 \approx 4.077 \times 10^9$, quadratic $2 \cdot 256^2 \cdot 1152 \approx 0.151 \times 10^9$; per block $4.228 \times 10^9$; across $28$ layers $\approx 118.4\text{ billion}$.
- **$N = 1024$:** linear $16.307 \times 10^9$, quadratic $2.416 \times 10^9$; per block $18.723 \times 10^9$; across $28$ layers $\approx 524.2\text{ billion}$.
- **Growth factor:** $524.2 / 118.4 \approx 4.43\times$ (the linear term grew $4\times$, the quadratic term $16\times$).
- **Crossover:** $12 N d^2 = 2 N^2 d \iff N = 6d = 6912$.

</details>
