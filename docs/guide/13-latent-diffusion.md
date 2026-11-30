# 13. Latent Diffusion Models

Pixel-space diffusion produces sharp, diverse images, but running a large U-Net over $512 \times 512 \times 3 = 786{,}432$ pixels dozens of times per sample is prohibitively expensive. Rombach et al. [[rombach2022]](../references.md#rombach2022) solved this by combining two ideas we have already built: compress images into a compact spatial latent space with a pretrained autoencoder ([Chapter 9](09-vae.md)), then run diffusion entirely inside that latent space ([Chapter 10](10-ddpm.md)). Known widely through **Stable Diffusion**, **Latent Diffusion Models (LDMs)** brought high-resolution text-to-image synthesis to commodity GPUs.

## Separating perceptual compression from semantic generation

Most bits in a raw photograph encode high-frequency perceptual detail that human vision barely notices (the very reason JPEG compresses images aggressively without visible degradation). Likelihood-based pixel diffusion wastes most of its capacity modelling these imperceptible bits. LDMs split the problem cleanly into two stages:

1. **Perceptual compression:** train an autoencoder $(E, D)$ once to discard imperceptible detail while preserving sharp reconstruction, then freeze it.
2. **Semantic generation:** train a diffusion model in the compressed latent space $z = E(x)$ to model global structure, objects, and composition.

## The autoencoder

A fully convolutional encoder $E$ maps $x \in \mathbb{R}^{H \times W \times 3}$ to a spatial latent $z = E(x) \in \mathbb{R}^{h \times w \times c}$ with downsampling factor $f = H/h = W/w$, and a decoder $D$ reconstructs $\tilde{x} = D(z)$. In Stable Diffusion 1.5, $f = 8$ and $c = 4$, reducing $512 \times 512 \times 3$ to $64 \times 64 \times 4$ — a **$48\times$ reduction** in dimensionality ($786{,}432 \to 16{,}384$). Crucially, because $E$ is fully convolutional, $z$ remains a 2D spatial feature map: the top-left of $z$ corresponds to the top-left of $x$, so convolutional and patch-based diffusion backbones still enjoy spatial locality.

### Training objective: escaping VAE blurriness

To avoid the blurry reconstructions of a plain MSE VAE ([Chapter 9](09-vae.md)), the LDM autoencoder combines four losses:

$$\mathcal{L}_{\text{AE}} = \underbrace{\|x - \tilde{x}\|_1}_{\text{pixel}} + \lambda_{\text{P}}\underbrace{\mathcal{L}_{\text{LPIPS}}(x, \tilde{x})}_{\text{perceptual}} + \lambda_{\text{G}}\underbrace{\mathcal{L}_{\text{GAN}}(\tilde{x})}_{\text{patch discriminator}} + \lambda_{\text{KL}}\,D_{\mathrm{KL}}\big(q(z \mid x) \,\|\, \mathcal{N}(0, \mathbf{I})\big).$$

- **LPIPS perceptual loss** [[zhang2018lpips]](../references.md#zhang2018lpips) compares normalised intermediate VGG/AlexNet features rather than raw pixels, aligning with human visual similarity.
- **PatchGAN adversarial loss** ([Chapter 8](08-gan.md)) forces the decoder to synthesise crisp local texture rather than averaging uncertain detail.
- **Tiny KL weight** ($\lambda_{\text{KL}} \sim 10^{-6}$): keeps latent variance well-behaved without sacrificing reconstruction fidelity, since diffusion (not the VAE prior) will handle generation.

Reconstruction quality is commonly tracked with **PSNR** ($\mathrm{PSNR} = 10\log_{10}(1/\mathrm{MSE})$ in dB; $+3\text{ dB}$ halves MSE) and **LPIPS**.

### Downsampling factor $f$, channel count, and latent scaling

- **Downsampling $f$:** $f = 8$ became the standard trade-off between compression and reconstruction fidelity ($f = 32$ degrades fine detail too severely).
- **Channels $c$:** upgrading from 4 channels (SD 1.5) to **16 channels** (SD3 [[esser2024sd3]](../references.md#esser2024sd3), FLUX, Lumina [[qin2025lumina]](../references.md#qin2025lumina)) jumps reconstruction PSNR dramatically (e.g., $22.1\text{ dB} \to 30.9\text{ dB}$ on architectural stone texture), raising the hard quality ceiling imposed by the decoder on small faces and fine text. The trade-off is a richer $4\times$ larger latent distribution that requires a larger diffusion backbone.
- **Latent scaling:** because diffusion assumes unit-variance inputs, latents are rescaled by $z \leftarrow 0.18215\,z$ in SD 1.5 (the inverse empirical standard deviation), or shifted and scaled as $z \leftarrow (E(x) - \text{shift}) \cdot \text{scale}$ in 16-channel VAEs (e.g., shift $0.1159$, scale $0.3611$ in FLUX/Lumina).

<Demo name="VaeCompress" title="VAE compression, channel ablation, and 4- vs. 16-channel autoencoders" :slide="21">
Inspect the four spatial latent channels of a real photograph, click any channel to ablate it, and zoom in to compare 4-channel SD-VAE (22.1 dB) against 16-channel FLUX-VAE (30.9 dB).
</Demo>

## Diffusion in latent space

With $(E, D)$ frozen, training simply replaces $x_0$ with $z_0 = E(x_0)$:

$$\mathcal{L}_{\text{LDM}} = \mathbb{E}_{z_0 = E(x),\; c,\; t,\; \varepsilon}\Big\|\varepsilon - \varepsilon_\theta\big(\sqrt{\bar{\alpha}_t}\,z_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon,\; t,\; \tau(c)\big)\Big\|^2.$$

Note the asymmetry: **training never runs the decoder $D$, and sampling never runs the encoder $E$** — sampling denoises $z_T \sim \mathcal{N}(0, \mathbf{I})$ to $z_0$ over 20–50 steps and calls $x = D(z_0)$ just once at the end. Spatial convolution cost drops by $f^2 = 64\times$ and self-attention cost drops by $f^4 = 4096\times$.

![Latent diffusion training and inference pipeline separating frozen autoencoder from latent denoising](../figures/13-ldm-pipeline.svg)

## Text conditioning via cross-attention

In Stable Diffusion 1.5, a frozen **CLIP ViT-L/14** text encoder [[radford2021clip]](../references.md#radford2021clip) converts the prompt $c$ into a sequence of $77$ token embeddings $\tau(c) \in \mathbb{R}^{77 \times 768}$. Inside the U-Net, **cross-attention** layers let every spatial latent position attend to the text tokens:

$$Q = \varphi(z_t) W_Q \in \mathbb{R}^{hw \times d}, \qquad K = \tau(c) W_K, \quad V = \tau(c) W_V \in \mathbb{R}^{77 \times d}, \qquad \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) V.$$

Without any explicit bounding-box or segmentation supervision, cross-attention maps spontaneously localise nouns ("tower", "seagulls", "sky") onto the corresponding regions of the image while spreading style words ("photograph") globally.

<Demo name="LdmArch" title="Latent diffusion architecture and real Stable Diffusion cross-attention maps" :slide="39">
Toggle between the training and inference data-flow paths, and switch to the cross-attention tab to inspect real Stable Diffusion 1.5 attention maps per prompt word.
</Demo>

## Stable Diffusion 1.5 and SDXL at a glance

| Component | SD 1.5 role | Parameters |
|---|---|---|
| Text encoder | Frozen CLIP ViT-L/14 ($\to 77 \times 768$) | $\approx 123\text{M}$ |
| Denoising U-Net $\varepsilon_\theta$ | Noise prediction with cross-attention | $\approx 860\text{M}$ |
| Autoencoder $(E, D)$ | $512^2 \times 3 \leftrightarrow 64^2 \times 4$ | $\approx 84\text{M}$ |

**SDXL** [[podell2024]](../references.md#podell2024) scaled the U-Net to $2.6\text{B}$ parameters, paired two text encoders (CLIP ViT-L + OpenCLIP ViT-bigG) at $1024^2$ resolution, and introduced **micro-conditioning** on original image size and crop coordinates so the model could learn from low-resolution or cropped images without leaking cropping artefacts at inference.

### Discrete latents: VQ-VAE and VQGAN

Instead of continuous KL-regularised latents, **VQ-VAE** [[vandenoord2017]](../references.md#vandenoord2017) and **VQGAN** [[esser2021vqgan]](../references.md#esser2021vqgan) quantise each encoder vector to the nearest entry in a learned codebook using straight-through gradient estimation, turning an image into a grid of discrete integers suitable for autoregressive Transformers or masked token prediction (**MaskGIT** [[chang2022maskgit]](../references.md#chang2022maskgit)) — explored in [Chapter 20](20-discrete-visual.md).

## Summary

- Separating perceptual compression (frozen VAE) from semantic generation (latent diffusion) cuts compute by orders of magnitude while preserving visual fidelity.
- The autoencoder trains with L1 + LPIPS + PatchGAN + tiny KL; its reconstruction quality sets an absolute ceiling on system sharpness.
- Upgrading from 4 to 16 latent channels dramatically improves reconstruction of fine detail and text, given a sufficiently large diffusion backbone.
- Cross-attention binds image spatial queries to text keys and values, learning word-to-region alignment purely from image–caption pairs.

## Exercises

**Exercise 13.1.** For a $1024 \times 1024 \times 3$ image, compute the latent element count and compression ratio for: (a) $f = 8, c = 4$; (b) $f = 8, c = 16$; (c) $f = 16, c = 64$.

<details>
<summary>Solution</summary>

Raw pixels: $1024^2 \cdot 3 = 3{,}145{,}728$.
- (a) $128^2 \cdot 4 = 65{,}536$ ($48\times$ compression).
- (b) $128^2 \cdot 16 = 262{,}144$ ($12\times$ compression).
- (c) $64^2 \cdot 64 = 262{,}144$ (also $12\times$ compression, but $4\times$ fewer spatial positions for the Transformer backbone and a harder compression task per spatial token).

</details>

**Exercise 13.2.** If raw encoder latents have standard deviation $5.49$, what scaling factor normalises them to unit variance? What goes wrong at $t = T$ if you omit this scaling?

<details>
<summary>Solution</summary>

The scaling factor is $1 / 5.49 \approx 0.182$. Without scaling, latent variance is $\approx 30$, so at every timestep the signal is $\approx 5.5\times$ stronger than the schedule assumes. Even at $t = T$ ($\bar{\alpha}_T \approx 0.0047$ in SD 1.5), $\sqrt{\bar{\alpha}_T} \cdot 5.49 \approx 0.38$ of signal standard deviation remains: the model never sees pure $\mathcal{N}(0, \mathbf{I})$ during training, creating a severe train–test mismatch at $z_T \sim \mathcal{N}(0, \mathbf{I})$.

</details>

**Exercise 13.3.** On a $64 \times 64$ latent with $77$ text tokens, compare the size of the cross-attention score matrix against the self-attention score matrix. Which is larger and by what factor?

<details>
<summary>Solution</summary>

There are $64 \times 64 = 4{,}096$ spatial positions. Cross-attention scores have $4{,}096 \times 77 = 315{,}392$ entries; self-attention scores have $4{,}096 \times 4{,}096 = 16{,}777{,}216$ entries — about **$53.2\times$ larger**. (In $512^2$ pixel space, self-attention would have $6.9 \times 10^{10}$ entries!)

</details>
