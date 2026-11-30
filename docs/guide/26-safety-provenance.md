# 26. Memorization, Provenance and Safety

Generative models trained on hundreds of millions of web images are now virtually indistinguishable from photography. That capability brings concrete technical challenges in **privacy**, **intellectual property**, **authenticity**, and **content safety**. This final chapter studies four technical mechanisms at the frontier of responsible generative AI: **training-data memorisation and extraction**, **invisible watermarking (Tree-Ring)**, **concept erasure (ESD)**, and **adversarial style protection (Glaze)**.

## Memorisation and training-data extraction

Do diffusion models truly generalise, or do they sometimes copy training images verbatim? Carlini et al. [[carlini2023mem]](../references.md#carlini2023mem) demonstrated that state-of-the-art diffusion models (including Stable Diffusion) **memorise and regenerate near-exact copies** of specific training photographs — including private portraits and copyrighted stock imagery — when prompted with their captions.

Key empirical findings:
- **Duplication drives memorisation:** images duplicated tens or hundreds of times in the training set (e.g. LAION) are orders of magnitude more likely to be memorised verbatim.
- **Extraction attack:** generate $N$ candidate images for a target prompt and cluster them by perceptual similarity; memorised training images appear as unusually tight, near-identical clusters across independent random noise seeds!
- **Higher leakage than GANs:** diffusion models memorise significantly more training data than comparably sized GANs, partly because likelihood/MSE objectives explicitly fit every training point.

Deduplicating training corpora, conditioning caption diversity, and monitoring per-prompt generation variance are essential mitigations.

## Provenance and invisible watermarking: Tree-Ring

As synthetic images proliferate, distinguishing AI-generated media from real photographs requires reliable provenance. Metadata standards such as C2PA attach cryptographic signatures to image files, but metadata is stripped easily by screenshots or social-media recompression. **Watermarking** embeds a statistical signal directly into the pixels or latent generation process.

Traditional post-hoc watermarks perturb pixels *after* generation and are often destroyed by cropping, blurring, or re-encoding. **Tree-Ring Watermarks** [[wen2023treering]](../references.md#wen2023treering) instead embed a secret key directly into the **initial Gaussian noise** $z_T$ in the **Fourier frequency domain**:

1. Sample $z_T \sim \mathcal{N}(0, \mathbf{I})$ and take its 2D Fast Fourier Transform $\mathcal{F}(z_T)$.
2. Stamp a rotation-invariant pattern of concentric rings (the secret key $k^*$) into the low-frequency disk of $\mathcal{F}(z_T)$, keeping the marginal distribution close to Gaussian so image quality is unaffected.
3. Generate the image $x_0$ normally via deterministic sampling (DDIM / ODE).
4. **Detection:** given a suspect image $\tilde{x}_0$ (even after heavy cropping, colour jitter, JPEG compression, or rotation), run **DDIM inversion** ([Chapter 21](21-editing-control.md)) back to $\hat{z}_T$, compute $\mathcal{F}(\hat{z}_T)$, and test the $L_1$ distance to the secret ring key $k^*$.

Because the watermark is baked into the semantic layout of the ODE trajectory itself, it survives aggressive image transformations that erase post-hoc pixel watermarks.

## Concept erasure: Erased Stable Diffusion (ESD)

Filtering training datasets before pretraining is expensive, and retraining a multi-billion-parameter model whenever a safety policy changes is infeasible. **ESD (Erasing Concepts from Diffusion Models)** [[gandikota2023esd]](../references.md#gandikota2023esd) removes an unwanted concept $c$ (e.g., unsafe content or a copyrighted artistic style) directly from a pretrained model's weights using **negative classifier-free guidance** as a self-supervised target:

$$\mathcal{L}_{\text{ESD}}(\theta) = \mathbb{E}_{z_t, t}\Big\|\varepsilon_\theta(z_t, t, c) - \Big(\varepsilon_{\theta^*}(z_t, t, \varnothing) - \eta\,\big(\varepsilon_{\theta^*}(z_t, t, c) - \varepsilon_{\theta^*}(z_t, t, \varnothing)\big)\Big)\Big\|^2,$$

where $\theta^*$ are the frozen original weights and $\eta > 0$. Intuitively, whenever the model sees concept $c$, fine-tuning pushes its score *away* from $c$ toward the unconditional distribution — without needing any new training images! Updating only cross-attention weights erases targeted styles/objects selectively, while updating unconditional layers erases broader visual concepts.

## Protecting artists from style mimicry: Glaze

Tools like DreamBooth and LoRA ([Chapter 22](22-personalization.md)) allow anyone to mimic a living artist's personal style from just a handful of artworks scraped online. **Glaze** [[shan2023glaze]](../references.md#shan2023glaze) offers a proactive defence: before publishing artwork $x$, the artist adds an **imperceptible adversarial perturbation** $\delta$ (bounded in perceptual distance $\mathrm{LPIPS}(x, x + \delta) \le p$) that shifts the artwork's representation inside the diffusion VAE/feature space toward a completely different target style $T$ (e.g., cubism):

$$\min_\delta \; \big\|\Phi(x + \delta) - \Phi(\Omega(x, T))\big\|_2^2 + \alpha\,\max\big(\mathrm{LPIPS}(x, x + \delta) - p,\; 0\big),$$

where $\Phi$ is the feature extractor (e.g. the latent encoder) and $\Omega(x, T)$ is a style-transferred version of $x$. To human eyes, $x + \delta$ looks identical to the original artwork; to a fine-tuning model, the cloaked images pull the learned style LoRA toward the decoy style $T$, degrading unauthorised mimicry.

## Summary

- **Memorisation** occurs especially for duplicated web images and can be detected by clustering outputs across random seeds; dataset deduplication is the primary defence.
- **Tree-Ring watermarks** embed a secret Fourier-domain ring pattern into initial noise $z_T$ and detect it via DDIM inversion, surviving severe image edits.
- **ESD** erases targeted concepts from pretrained weights via negative-guidance self-distillation with no external data.
- **Glaze** protects published artwork with imperceptible perceptual-bounded perturbations that misdirect downstream style fine-tuning.

## Exercises

**Exercise 26.1.** Why does Tree-Ring watermarking use concentric rings in the Fourier domain rather than an asymmetric 2D pattern?

<details>
<summary>Solution</summary>

Rotating an image in spatial space rotates its 2D Fourier transform by the same angle. Concentric rings are rotationally symmetric, so the watermark key remains aligned and detectable even if an adversary rotates the generated image before posting it.

</details>

**Exercise 26.2.** Compare the ESD target $\varepsilon_{\theta^*}(\varnothing) - \eta(\varepsilon_{\theta^*}(c) - \varepsilon_{\theta^*}(\varnothing))$ with standard CFG ([Chapter 12](12-guidance.md)). What effective guidance scale $w$ does ESD correspond to?

<details>
<summary>Solution</summary>

Standard CFG is $\varepsilon_\varnothing + w(\varepsilon_c - \varepsilon_\varnothing)$. ESD corresponds to setting a **negative guidance scale** $w = -\eta < 0$, actively steering probability density *away* from $p(c \mid x)$ — proportional to $p(x)\,p(c \mid x)^{-\eta}$.

</details>
