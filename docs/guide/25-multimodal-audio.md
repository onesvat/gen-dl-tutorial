# 25. Audio, Multimodal and Unified Models

Everything we developed for images and video — latent compression, diffusion, discrete tokenisation, and autoregressive Transformers — extends naturally to **audio, music, and unified multimodal systems** that generate text and images inside a single model. This chapter examines **AudioLDM** (latent diffusion over spectrograms), **MusicGen** (multi-codebook autoregressive audio), and **Transfusion** (a single Transformer trained jointly with next-token prediction and continuous diffusion).

## Text-to-audio via latent diffusion: AudioLDM

Raw audio waveforms sampled at $16\text{--}48\text{ kHz}$ are notoriously long ($10\text{ s}$ at $44.1\text{ kHz}$ is $441{,}000$ samples). **AudioLDM** [[liu2023audioldm]](../references.md#liu2023audioldm) transforms sound generation into a 2D image-generation problem:

1. Convert the 1D waveform into a 2D **mel-spectrogram** $X \in \mathbb{R}^{T \times F}$ (time $\times$ frequency bins).
2. Compress $X$ with a pretrained 2D VAE into a compact latent $z$.
3. Train a latent diffusion model conditioned on **CLAP** (Contrastive Language–Audio Pretraining) embeddings — the audio analogue of CLIP. Because CLAP embeds both audio clips and text captions into a *shared* vector space, AudioLDM can train purely on unlabelled audio (conditioning on CLAP audio embeddings) and accept text prompts zero-shot at inference!
4. Decode $z_0$ back to a mel-spectrogram and invert it to a waveform with a pretrained neural **vocoder** (HiFi-GAN).

## Autoregressive music generation: MusicGen

Rather than spectrograms and diffusion, **MusicGen** [[copet2023musicgen]](../references.md#copet2023musicgen) operates on discrete neural audio codec tokens produced by **EnCodec** (a Residual Vector Quantisation, RVQ, autoencoder). At each time frame ($50\text{ Hz}$), EnCodec emits $K = 4$ codebook indices simultaneously — coarse acoustics in codebook $1$, progressively finer harmonic detail in codebooks $2, 3, 4$.

Flattening all $K$ codebooks into a single sequence quadruples sequence length; predicting all $K$ codebooks independently ignores their dependence. MusicGen introduces a clever **delay pattern**: codebook $k$ is shifted right by $k - 1$ timesteps, so at step $t$ the Transformer predicts $(c_{t,1},\; c_{t-1,2},\; c_{t-2,3},\; c_{t-3,4})$ **in parallel**!

- Sequence length remains just $50\text{ steps/second}$ (not $200$), while finer codebooks at frame $t$ still condition causally on coarser codebooks from the same frame!

**Worked example.** Generating a $30\text{ s}$ stereo track at $50\text{ Hz}$ with $K = 4$ codebooks requires $30 \cdot 50 = 1{,}500$ sequential steps with the delay pattern (plus $3$ flush steps) instead of $30 \cdot 50 \cdot 4 = 6{,}000$ steps when flattened — a **$4\times$ speedup** and **$16\times$ reduction** in quadratic attention cost.

## Unified multimodal generation: Transfusion

Historically, text lived in autoregressive discrete Transformers while high-fidelity images lived in continuous diffusion/flow models. **Transfusion** [[zhou2025transfusion]](../references.md#zhou2025transfusion) merges both paradigms inside **one single Transformer** sharing all parameters:

- **Unified sequence:** a document is an interleaved sequence of discrete text tokens and continuous VAE image patches (bracketed by `<BOI>` and `<EOI>` tokens).
- **Hybrid attention mask:** causal attention across text tokens and across different images, but **bidirectional attention** among all patches belonging to the same image!
- **Joint training objective:** sum of standard next-token cross-entropy on text tokens and continuous diffusion/flow MSE on noisy image patches:

$$\mathcal{L}_{\text{Transfusion}} = \mathcal{L}_{\text{LM}}(\text{text tokens}) + \lambda\,\mathcal{L}_{\text{diff}}(\text{image patches}).$$

At inference, the model switches seamlessly between autoregressive text decoding and multi-step ODE/diffusion image synthesis whenever it emits `<BOI>`, outperforming purely discrete multimodal models (such as VQ-token-only Transformers) on image fidelity at identical compute while retaining full language fluency.

## Summary

- **AudioLDM** maps audio to 2D mel-spectrograms, trains latent diffusion conditioned on shared CLAP audio–text embeddings, and converts spectrograms to waveforms via a vocoder.
- **MusicGen** models multi-codebook RVQ audio tokens autoregressively using a **delay pattern** that preserves inter-codebook conditioning while keeping sequence length $K\times$ shorter.
- **Transfusion** unifies next-token language modelling and continuous image diffusion in a single shared Transformer with hybrid causal/bidirectional attention.

## Exercises

**Exercise 25.1.** Why does conditioning AudioLDM on CLAP *audio* embeddings during training allow *text*-to-audio generation at inference without paired text–audio diffusion training?

<details>
<summary>Solution</summary>

CLAP is contrastively pretrained so that matching audio clips and text descriptions map to nearly identical unit-normalised embedding vectors. A diffusion model trained to reconstruct audio from CLAP audio embeddings therefore responds coherently when fed a CLAP text embedding at inference time.

</details>

**Exercise 25.2.** Under MusicGen's delay pattern with $K = 4$ codebooks, at decoding step $t = 10$, which frame index is being predicted for each of the 4 codebooks?

<details>
<summary>Solution</summary>

Codebook $1$ predicts frame $10$, codebook $2$ predicts frame $9$, codebook $3$ predicts frame $8$, and codebook $4$ predicts frame $7$.

</details>
