# 18. Video Generation Systems

A video is an image with a time axis: a tensor of shape $F \times H \times W \times 3$. Every principle from image generation — latent compression, DiT, flow matching, CFG — transfers directly [[xing2024csur]](../references.md#xing2024csur). What changes dramatically in practice are **compute** (quadratic attention over tens of thousands of spatio-temporal tokens), **temporal coherence** (preserving object identity and physics across frames), and **data scarcity**. This chapter develops the spatio-temporal token math, compares factorised vs. full 3D attention, and examines a real open-weight video generator, **Wan 2.1 T2V 1.3B** [[wan2025]](../references.md#wan2025).

## 3D causal video autoencoders

A 121-frame $720 \times 1280$ RGB clip contains $121 \cdot 720 \cdot 1280 \cdot 3 \approx 3.3 \times 10^8$ values. Compressing frames independently with an image VAE wastes temporal redundancy and introduces frame-to-frame flicker. Video generators therefore use a **3D causal VAE** (e.g., Wan-VAE [[wan2025]](../references.md#wan2025)):

- Compresses **$8\times$ spatially** and **$4\times$ temporally** into 16 latent channels.
- **Temporally causal:** each frame depends only on current and past frames, and the first frame is encoded standalone, mapping $F$ frames to $1 + (F - 1)/4$ latent frames. Consequently, a single photograph ($F = 1$) is simply a 1-frame video, enabling **joint image–video training** and chunked streaming inference on long clips.

A 121-frame 720p clip compresses to $31 \times 90 \times 160 \times 16 \approx 7.1 \times 10^6$ latent values ($47\times$ compression).

## Spatio-temporal token budgets

Patchifying the 3D latent with patch size $(p_t, p_h, p_w) = (1, 2, 2)$ yields

$$N = \left(1 + \frac{F - 1}{4}\right) \cdot \frac{H}{16} \cdot \frac{W}{16}.$$

**Worked example.**
- $81$ frames at $480 \times 832$: $21 \times 30 \times 52 = 32{,}760$ tokens.
- $121$ frames at $720 \times 1280$: $31 \times 45 \times 80 = 111{,}600$ tokens — **$27\times$ more tokens** than a $1024^2$ image ($4{,}096$ tokens).

In full 3D attention, the $N \times N$ score matrix has $111{,}600^2 \approx 1.25 \times 10^{10}$ entries per head (25 GB in FP16 if materialised!). FlashAttention keeps memory $O(N)$, yet compute still scales as $N^2$: $(111{,}600 / 4{,}096)^2 \approx \mathbf{742\times}$ the attention FLOPs of a megapixel image! Because $N \gg 6d$, the quadratic $2N^2 d$ term in $12 N d^2 + 2 N^2 d$ now completely dominates.

![Comparison of linear vs quadratic Transformer cost and full 3D vs factorised spatio-temporal attention across video resolutions](../figures/18-video-attention-cost.svg)

## Factorised vs. full 3D attention

- **Factorised spatio-temporal attention** (Video LDM [[blattmann2023videoldm]](../references.md#blattmann2023videoldm), AnimateDiff [[guo2024animatediff]](../references.md#guo2024animatediff)): alternates spatial attention within each frame ($F \cdot (HW)^2$) and temporal attention across frames at each pixel ($HW \cdot F^2$). Cheap, and easy to bolt onto pretrained image models, but weak at large camera motion and long-range consistency.
- **Full 3D self-attention** (Wan 2.1, HunyuanVideo, CogVideoX): every spatio-temporal token attends to every other token with **3D RoPE** positional encodings. Expensive, yet dramatically stronger motion physics and identity consistency.

Temporal coherence arises fundamentally because the model denoises the **entire 3D noise block jointly** along one coupled ODE trajectory, rather than generating frames independently.

## Case study: Wan 2.1 T2V 1.3B

Running the Apache-2.0 **Wan 2.1 T2V 1.3B** model (30 DiT blocks, $d = 1536$, flow matching, umT5 text encoder, 3D Wan-VAE) on an RTX 3090 for an 81-frame (5 s at 16 fps) $480 \times 832$ clip (40 steps, CFG $5$):

- Latent tensor: $16 \times 21 \times 60 \times 104 \to 32{,}760$ tokens.
- Runtime: $418\text{ s}$ denoising + $30\text{ s}$ VAE decoding ($\approx 7.5$ minutes, compared to $33\text{ s}$ for a $1024^2$ image on the same GPU).

<Demo name="VideoTokens" title="Video token calculator and Wan 2.1 1.3B generated clip" :slide="31">
Adjust frame count, resolution, and patch size to compute exact 3D video token counts and attention costs, and play the 81-frame Wan 2.1 1.3B clip generated on an RTX 3090.
</Demo>

## Long videos and evaluation

### Extending beyond a few seconds

Full 3D attention caps single-pass clips to ~5–10 seconds. Two main strategies extend duration:

- **Autoregressive chunking:** generate sequential chunks conditioned on the previous chunk's final frames (prone to slow error drift).
- **Diffusion Forcing** [[chen2024forcing]](../references.md#chen2024forcing): assigns an *independent* noise level to every frame during training, so one model handles both clean history and noisy future frames inside a sliding denoising window — bridging full-sequence diffusion and autoregressive rollout.

### Video metrics

- **FVD (Fréchet Video Distance)** [[unterthiner2019fvd]](../references.md#unterthiner2019fvd): video analogue of FID using pretrained I3D video features (inherits FID's two-moment caveats).
- **VBench** [[huang2024vbench]](../references.md#huang2024vbench): decomposes video quality into subject consistency, background consistency, motion smoothness, dynamic degree, aesthetics, and prompt alignment.
- **Speedups:** FlashAttention, sequence parallelism across GPUs, sparse/windowed attention, step distillation, and cascaded low-res $\to$ super-resolution pipelines.

## Summary

- 3D causal VAEs compress space ($8\times$) and time ($4\times$) while treating images as 1-frame videos.
- Spatio-temporal token count $N = (1 + (F-1)/4)\cdot(H/16)\cdot(W/16)$ pushes video DiTs deep into the quadratic $2N^2 d$ attention regime.
- Full 3D attention over a jointly denoised noise block produces superior temporal coherence compared to factorised spatial+temporal layers.
- Diffusion Forcing enables sliding-window long-video generation by training with per-frame noise levels.

## Exercises

**Exercise 18.1.** Compute the latent tensor shape and token count for a 49-frame $480 \times 832$ video under Wan-VAE ($4\times$ time, $8\times$ space, 16 channels) and patch size $(1, 2, 2)$.

<details>
<summary>Solution</summary>

Latent frames: $1 + (49 - 1)/4 = 13$. Spatial latent: $480/8 = 60$, $832/8 = 104$, so latent shape is $16 \times 13 \times 60 \times 104$. With $(1, 2, 2)$ patches: $N = 13 \times 30 \times 52 = 20{,}280$ tokens.

</details>

**Exercise 18.2.** For $F_{\text{lat}} = 31$ latent frames and $45 \times 80 = 3{,}600$ spatial tokens per frame, compare the attention score counts of full 3D attention ($(FHW)^2$) vs. factorised attention ($F(HW)^2 + HW F^2$).

<details>
<summary>Solution</summary>

- Full 3D: $(31 \cdot 3600)^2 = 111{,}600^2 \approx 1.25 \times 10^{10}$.
- Factorised: $31 \cdot 3600^2 + 3600 \cdot 31^2 \approx 4.02 \times 10^8 + 3.46 \times 10^6 \approx 4.05 \times 10^8$ — roughly **$31\times$ fewer** scores.

</details>

**Exercise 18.3.** For Wan 1.3B ($d = 1536$, $N = 32{,}760$), compute the linear ($12 N d^2$) and quadratic ($2 N^2 d$) MAC terms per block. Which dominates and by what factor?

<details>
<summary>Solution</summary>

- Linear: $12 \cdot 32{,}760 \cdot 1536^2 \approx 9.27 \times 10^{11}$.
- Quadratic: $2 \cdot 32{,}760^2 \cdot 1536 \approx 3.30 \times 10^{12}$.

The quadratic term is **$3.6\times$ larger** ($N = 32{,}760 > 6d = 9{,}216$), inverting the image regime where the linear term dominated.

</details>
