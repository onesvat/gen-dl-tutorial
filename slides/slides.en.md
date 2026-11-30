---
theme: default
title: Modern Generative Deep Learning Models
info: |
  GAN/VAE → Diffusion → Latent Diffusion → DiT → Flow Matching → Image/Video
  PhD course tutorial talk (English version)
lang: en
htmlAttrs:
  lang: en
colorSchema: light
canvasWidth: 1280
aspectRatio: 16/9
fonts:
  provider: none
transition: fade
drawings:
  persist: false
mdc: true
layout: cover
class: dark-slide
---

<div class="eyebrow">Tutorial</div>

# Modern Generative Deep Learning Models

<div class="mono muted text-xl mt-5">GAN/VAE → Diffusion → Latent Diffusion → DiT → Flow Matching → Image/Video</div>

<div class="text-xl mt-10 leading-relaxed" style="max-width: 56rem; color: #C9CEDC">
How models that generate images and video from Gaussian noise work: the data flow, the core mathematics, and why each approach leads to the next.
</div>

<div class="absolute bottom-12 left-14 right-14 flex justify-between muted">
  <span>Onur Nesvat · Deep Learning Architectures and Applications</span>
</div>

---

<div class="eyebrow">Roadmap</div>

# The flow of the talk

<div class="grid grid-cols-7 gap-3.5 mt-8">
  <SlideLink v-for="(s, i) in [
    ['00', 'Foundations', 'Problem definition and basic concepts', 'giris'],
    ['01', 'GAN / VAE', 'One-step generation from noise', 'gan'],
    ['02', 'Diffusion', 'Denoising in small steps', 'diffusion'],
    ['03', 'Latent Diffusion', '48× fewer dimensions in a compressed space', 'ldm'],
    ['04', 'DiT', 'Transformer backbone and scaling', 'dit'],
    ['05', 'Flow Matching', 'Straight paths and velocity-field prediction', 'flow'],
    ['06', 'Image / Video', 'Putting the components together in a pipeline', 'goruntu'],
  ]" :key="i" :to="s[3]" class="card min-h-[12.5rem] flex flex-col justify-between !no-underline !text-inherit hover:border-[var(--c-data)] transition">
    <div>
      <div class="mono noise text-sm font-semibold">{{ s[0] }}</div>
      <div class="font-semibold text-[1.12rem] leading-snug mt-2" style="font-family: var(--f-display); color: var(--c-ink)">{{ s[1] }}</div>
    </div>
    <div class="text-[0.92rem] muted leading-snug mt-3">{{ s[2] }}</div>
  </SlideLink>
</div>

<div class="text-[0.92rem] muted mt-3"><b>GAN</b>: Generative Adversarial Network · <b>VAE</b>: Variational Autoencoder · <b>DiT</b>: Diffusion Transformer</div>

<div v-click class="grid grid-cols-2 gap-7 mt-9 text-[1.08rem] leading-relaxed">
<div class="card roomy !py-6">
<b>Central question.</b> How can we transform a distribution that is easy to sample (Gaussian noise) into the distribution of real data (e.g. images)?
</div>
<div class="card roomy !py-6">
<b>How each part runs.</b> In every section we go through the core idea and data flow, the mathematical operations, a simple numerical example or demo, and the limit of that approach.
</div>
</div>

<div v-click class="callout roomy !py-5 text-[1.08rem] mt-8 leading-relaxed">
<b>Overall direction.</b> First a <b>smaller space</b> (Latent Diffusion), then an <b>architecture that scales better</b> (DiT), then a <b>simpler, straighter path</b> (Flow Matching).
</div>

---
routeAlias: giris
---

<div class="eyebrow">00 · Problem definition</div>

# Generative modelling: learning the data distribution

<div class="grid grid-cols-2 gap-7 mt-7 text-[1.12rem] leading-relaxed">
<div class="card roomy !py-7">

A <b>discriminative model</b> looks at an image and outputs a label: $p(y\,|\,x)$. Example: "Is this a cat or a dog?" The output is a label.

</div>
<div class="card roomy !py-7" style="border-color: var(--c-data)">

A <b>generative model</b> learns the data itself: $p_\text{data}(x)$. The goal is to produce <b>new samples</b> never seen in training but indistinguishable from real ones: images, audio, video.

</div>
</div>

<div class="grid grid-cols-3 gap-6 mt-8 text-[1.06rem] leading-relaxed">
<div v-click class="card roomy !py-7">

<b>Why is it hard? (1) Dimension.</b> A 512×512 colour image is $512\cdot512\cdot3 = 786{,}432$ numbers. A random point in this space is almost always meaningless noise.

</div>
<div v-click class="card roomy !py-7">

<b>Why is it hard? (2) No formula.</b> We cannot write $p_\text{data}(x)$ as an equation. We only have samples.

</div>
<div v-click class="card roomy !py-7">

<b>Why is it hard? (3) Quality and diversity.</b> The result must be both realistic and diverse. Achieving both at once is difficult.

</div>
</div>

<div v-click class="callout roomy !py-6 mt-8 text-[1.1rem] leading-relaxed">

<b>The solution.</b> Instead of writing the formula, we learn a <b>transformation</b> that turns easy noise into real data. All of today's models do this in different ways.

</div>

---

<div class="eyebrow">00 · Basic concepts</div>

# Four basic concepts we will use

<div class="grid grid-cols-2 gap-8 mt-8 text-[1.12rem] leading-relaxed">
<div class="card roomy !py-7">

<b>Gaussian distribution.</b> The familiar bell curve: $\mathcal{N}(\mu, \sigma^2)$. The standard form is $\mathcal{N}(0, I)$: mean 0, variance 1. Sampling is very easy, so it is the <span class="noise font-semibold">starting point</span> of every method.

</div>
<div v-click class="card roomy !py-7">

<b>Reparameterisation.</b> Instead of sampling $z \sim \mathcal{N}(\mu, \sigma^2)$, we write $z = \mu + \sigma\,\varepsilon$, $\varepsilon\sim\mathcal{N}(0,1)$. The randomness stays in $\varepsilon$; the gradient flows freely through $\mu$ and $\sigma$.

</div>
<div v-click class="card roomy !py-7">

<b>Likelihood.</b> $p_\theta(x)$: how much probability does the model give a real $x$? Training maximises $\mathbb{E}_{x\sim p_\text{data}}[\log p_\theta(x)]$. In practice we can think of $\mathbb{E}$ as a mini-batch average.

</div>
<div v-click class="card roomy !py-7">

<b>KL (Kullback–Leibler) divergence.</b> Measures how different two distributions are: $\mathrm{KL}(q\,\|\,p) = \mathbb{E}_{q}\big[\log q(x) - \log p(x)\big] \ge 0$. It is zero only when $q = p$. Maximising likelihood is the same as minimising $\mathrm{KL}(p_\text{data}\,\|\,p_\theta)$.

</div>
</div>

<div v-click class="mathbox roomy !py-6 mt-9 text-[1.1rem] leading-relaxed">

<b>Notation.</b> $z$ or $\varepsilon$: Gaussian noise · $x, x_0, x_1$: data (direction stated at the start of each section) · $\theta$: network parameters · $t$: time / noise level · $\hat{\cdot}$: network prediction · $\|\cdot\|^2$: squared error (MSE, Mean Squared Error).

</div>

---

<div class="eyebrow">00 · Common framework · demo</div>

# Common framework: carrying a simple distribution to the data distribution

<div class="grid grid-cols-[1fr_23rem] gap-8 mt-4 items-stretch">
<DistributionMorph />
<div class="flex flex-col justify-between gap-4 text-[1.02rem] leading-relaxed">
  <div><span class="mono noise font-semibold">z ~ N(0, I)</span><br><span class="muted">easy-to-sample starting distribution (orange)</span></div>
  <div><span class="mono data font-semibold">x ~ p<sub>data</sub>(x)</span><br><span class="muted">target distribution known only through samples (blue)</span></div>
  <div class="mathbox roomy !py-4">

Goal: learn the transformation $x = G_\theta(z)$ so that the outputs look as if they came from $p_\text{data}$.

  </div>
  <div v-click class="card roomy !py-5">
    <b>Two routes.</b> <b>One step:</b> the network turns noise into data in a single move (GAN, VAE). <b>Many steps:</b> the path is split into small, easy steps (Diffusion, Flow Matching).
  </div>
  <div v-click class="text-[0.9rem] muted">The colour code is the same throughout the talk: orange = noise, blue = data, navy box = neural network.</div>
</div>
</div>

---
routeAlias: gan
---

<div class="eyebrow">01 · GAN · Generative Adversarial Network</div>

# GAN: the min-max game between generator and discriminator

<FlowRow :items="[
  { label: 'z ~ N(0, I)', kind: 'noise' },
  { label: 'G', kind: 'net', sub: 'generator' },
  { label: 'x̂ (fake)' },
  { label: 'D', kind: 'net', sub: 'discriminator' },
  { label: 'D(·) ∈ [0, 1]', sub: '“is it real?”' },
]" />
<div class="text-[0.84rem] muted mt-1.5 ml-[27.5rem]">↑ the real data x also goes into D</div>

<div v-click class="grid grid-cols-[1fr_23.5rem] gap-6 mt-5">
<div class="mathbox roomy !py-5">

<div class="text-[1.22rem]">

$$\min_G \max_D \; \underbrace{\mathbb{E}_{x\sim p_\text{data}}[\log D(x)]}_{\text{recognise real as real}} + \underbrace{\mathbb{E}_{z}[\log(1 - D(G(z)))]}_{\text{recognise fake as fake}}$$

</div>

<div class="text-[1.02rem] leading-relaxed">

The <b>police</b> $D$ <b>maximises</b> this expression: it wants to say 1 for real and 0 for fake. The <b>forger</b> $G$ <b>minimises</b> it: it pushes $D(G(z))$ towards 1 to fool the police.

</div>
</div>
<div class="card roomy !py-5 text-[1.02rem] leading-relaxed flex flex-col justify-center">

<b>Training loop.</b> (1) Update $D$ with real and fake samples. (2) Update $G$ with $D$ fixed. (3) Repeat in turns.

</div>
</div>

<div class="grid grid-cols-3 gap-6 mt-6 text-[0.99rem] leading-relaxed">
<div v-click class="card roomy !py-5">

<b>Numerical example.</b> If $D(x)=0.9$ and $D(G(z))=0.2$, the value is $\log 0.9 + \log 0.8 = -0.33$. The best value is 0; so $D$ is separating well right now.

</div>
<div v-click class="card roomy !py-5">

<b>Early-training problem.</b> At the start $D(G(z))\approx0$ and almost no gradient reaches $G$. Fix: use $-\log D(G(z))$ for $G$. Same goal, stronger signal.

</div>
<div v-click class="card roomy !py-5"><b>Pros / cons.</b> Sharp samples, fast one-step generation. But training is unstable, <b>mode collapse</b> can occur, and the likelihood cannot be computed.</div>
</div>

<Derivation title="Optimal D and the JS divergence">

For a fixed $G$ the objective is: $V(D,G)=\int \big[p_\text{data}(x)\log D(x) + p_g(x)\log(1-D(x))\big]\,dx$

The expression $a\log y + b\log(1-y)$ is maximised at $y = \frac{a}{a+b}$. Pointwise: $\;D^*(x) = \dfrac{p_\text{data}(x)}{p_\text{data}(x) + p_g(x)}$

Substituting: $\;V(D^*,G) = -\log 4 + 2\,\mathrm{JSD}(p_\text{data}\,\|\,p_g)$. So G minimises the Jensen–Shannon divergence; the minimum is attained when $p_g = p_\text{data}$.

Practical problem: if the supports of the two distributions do not overlap, $\mathrm{JSD} = \log 2$ stays constant and no meaningful gradient reaches G. This is one of the main causes of instability and mode collapse.

</Derivation>

---

<div class="eyebrow">01 · GAN · demo</div>

# Instability of GAN training: same algorithm, different outcomes

<GanDemo />

<div class="text-[0.95rem] mt-3 leading-relaxed">

<b>Setup.</b> Target: 8 clusters on a circle. Both networks are trained from scratch in the browser. The background is $D$'s decision: blue "real", orange "fake". <b>Setting A</b> finds all 8 clusters. <b>Setting B</b> collapses onto 1–2 clusters (<b>mode collapse</b>).

</div>

---
routeAlias: vae
---

<div class="eyebrow">01 · VAE · Variational Autoencoder</div>

# VAE: encoding data into a probabilistic latent space

<FlowRow :items="[
  { label: 'x', kind: 'data' },
  { label: 'Encoder', kind: 'net', sub: 'q<sub>φ</sub>(z|x)' },
  { label: 'μ, σ' },
  { label: 'z = μ + σ ⊙ ε', sub: 'ε ~ N(0, I)' },
  { label: 'Decoder', kind: 'net', sub: 'p<sub>θ</sub>(x|z)' },
  { label: 'x̂', kind: 'data' },
]" />

<div v-click="1" class="mathbox roomy !py-5 mt-6 text-center text-[1.28rem]">

$$\mathcal{L}_\text{ELBO} = \underbrace{\mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)]}_{\text{reconstruction: } \hat x \approx x} - \underbrace{\mathrm{KL}\big(q_\phi(z|x)\,\|\,\mathcal{N}(0,I)\big)}_{\text{regularisation: latent} \approx \mathcal{N}(0,I)}$$

</div>

<div class="grid grid-cols-3 gap-6 mt-6 text-[1.0rem] leading-relaxed">
<div v-click="2" class="card roomy !py-5">

<b>How it works.</b> The encoder maps an image not to a single point but to a Gaussian $(\mu, \sigma)$. A $z$ is sampled from it, and the decoder draws $\hat x$ from $z$. The ELBO (Evidence Lower Bound) is a lower bound on $\log p_\theta(x)$.

</div>
<div v-click="2" class="card roomy !py-5">

<b>Two terms.</b> The first: the output should resemble the input. The second (KL): the latent should be close to $\mathcal{N}(0,I)$. That way, at generation time we can sample $z\sim\mathcal{N}(0,I)$ and feed it straight to the decoder.

</div>
<div v-click="3" class="card roomy !py-5">

<b>Numerical example (1D).</b> For $\mu=0.5,\ \sigma=0.8,\ \varepsilon=1.2$: $z = 0.5+0.8\cdot1.2 = 1.46$. KL term: $\tfrac12(\sigma^2+\mu^2-1-\ln\sigma^2) = 0.168$. When $\mu=0$ and $\sigma=1$, the KL is exactly 0.

</div>
</div>

<div v-click="4" class="callout roomy !py-4 text-[1.0rem] mt-6 leading-relaxed"><b>Limit.</b> The loss reduces to L2 (MSE). When L2 is uncertain it picks the mean; the average of several sharp images is a <b>blurry</b> image.</div>

<Derivation title="ELBO (via Jensen's inequality)">

$\log p_\theta(x) = \log \int p_\theta(x|z)\,p(z)\,dz = \log \mathbb{E}_{q_\phi(z|x)}\!\left[\dfrac{p_\theta(x|z)\,p(z)}{q_\phi(z|x)}\right]$

Jensen ($\log$ is concave): $\;\log p_\theta(x) \ge \mathbb{E}_{q}[\log p_\theta(x|z)] - \mathrm{KL}(q_\phi(z|x)\,\|\,p(z)) = \mathcal{L}_\text{ELBO}$

The gap: $\;\log p_\theta(x) - \mathcal{L}_\text{ELBO} = \mathrm{KL}\big(q_\phi(z|x)\,\|\,p_\theta(z|x)\big) \ge 0$. As the encoder approaches the true posterior, the bound becomes tight.

Closed form for Gaussians (per dimension): $\;\mathrm{KL}\big(\mathcal{N}(\mu,\sigma^2)\,\|\,\mathcal{N}(0,1)\big) = \tfrac12\left(\mu^2 + \sigma^2 - 1 - \ln\sigma^2\right)$; for $\mu=0,\sigma=1$ it is 0.

If we choose $p_\theta(x|z) = \mathcal{N}(x;\,\text{Dec}(z),\,s^2 I)$, then $-\log p = \frac{1}{2s^2}\|x-\text{Dec}(z)\|^2 + C$. This is the L2 loss; under uncertainty it prefers the mean and leads to blurriness.

</Derivation>

---

<div class="eyebrow">01 · VAE · Latent space · demo</div>

# Latent space: a regular representation and probabilistic generation

<div class="grid grid-cols-[1fr_19rem] gap-5 mt-4 text-[0.95rem] leading-relaxed items-stretch">
<VaeLatentDemo />
<div class="flex flex-col justify-between gap-4">
<div class="card roomy">
<b>Observation.</b> A VAE with a 2D latent trained on handwritten digits (MNIST). Nearby points give similar digits; thanks to the KL term there are no holes in the space.
</div>
<div v-click class="mathbox roomy">

<b>Linear interpolation</b>

<div class="text-[1.08rem] my-1.5">

$z(\lambda) = (1-\lambda)\,z_A + \lambda\,z_B$

</div>

<div class="text-[0.86rem] mono mt-1">z<sub>A</sub> = (−1, 0.5), z<sub>B</sub> = (1, −0.5)<br>λ = 0.25 → (−0.5, 0.25)</div>

</div>
<div v-click class="card roomy">

<b>Generating new samples.</b> The orange circles are the $1\sigma$ and $2\sigma$ bounds of $\mathcal{N}(0,I)$. Sampling $z$ from here gives new but slightly blurry digits.

</div>
</div>
</div>

---

<div class="eyebrow">01 · Interim assessment</div>

# The limit of one-step models

<div class="summary-wrap mt-6">
  <table class="summary-table">
    <thead>
      <tr>
        <th style="width: 24%">Criterion</th>
        <th style="width: 38%">GAN</th>
        <th style="width: 38%">VAE</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="col-method">Sample quality</td>
        <td class="col-gain">Sharp, realistic</td>
        <td class="col-limit">Blurry (L2 loss drifts towards the mean)</td>
      </tr>
      <tr>
        <td class="col-method">Training stability</td>
        <td class="col-limit">Low (the min-max game is sensitive)</td>
        <td class="col-gain">High (a single objective)</td>
      </tr>
      <tr>
        <td class="col-method">Diversity</td>
        <td class="col-limit">Risk of mode collapse</td>
        <td class="col-gain">Covers the whole distribution</td>
      </tr>
      <tr>
        <td class="col-method">Likelihood</td>
        <td class="col-limit">Cannot be computed</td>
        <td class="col-gain">Lower bound (ELBO) is computed</td>
      </tr>
      <tr>
        <td class="col-method">Generation speed</td>
        <td>One forward pass</td>
        <td>One forward pass</td>
      </tr>
    </tbody>
  </table>
</div>

<div class="grid grid-cols-2 gap-6 mt-6 text-[1.02rem] leading-relaxed">
<div v-click class="card roomy !py-5">

<b>The idea we take with us: the latent space.</b> Compressing an image into a small, regular representation. We will return to this idea in Latent Diffusion.

</div>
<div v-click class="card roomy !py-5">

<b>The shared problem: one step.</b> Both try to go from noise to data <b>in a single move</b>. For a complex, 786,432-dimensional distribution this is very hard.

</div>
</div>

<div v-click class="callout roomy !py-4 mt-6 flex gap-6 items-center text-[1.02rem] leading-relaxed">
<b class="tracking-widest shrink-0">NEXT STEP</b>
<span>What if we split this one big leap into many small, easy steps?</span>
</div>

---
routeAlias: diffusion
---

<div class="eyebrow">02 · Diffusion models · DDPM: Denoising Diffusion Probabilistic Model</div>

# Diffusion: splitting the transformation into small denoising steps

<div class="text-[1.4rem] mt-8 leading-relaxed" style="max-width: 72rem">
Producing a sharp image from pure noise in one go is hard. But cleaning up a <b>slightly</b> noisy image a little is easy. Diffusion learns this easy task and repeats it about a thousand times.
</div>

<div class="grid grid-cols-2 gap-8 mt-10 text-[1.15rem] leading-relaxed">
<div v-click class="card roomy !py-9">

<b>Forward process: fixed, nothing to learn.</b> Noise is added to the image little by little over $T=1000$ steps: $x_0 \to x_1 \to \dots \to x_T$. In the end only pure noise remains: $x_T \approx \mathcal{N}(0, I)$.

</div>
<div v-click class="card roomy !py-9" style="border-color: var(--c-data)">

<b>Reverse process: learned.</b> A network predicts the noise that was added at each step. At generation time we start from pure noise and clean it step by step (denoising).

</div>
</div>

<div v-click class="grid grid-cols-3 gap-6 mt-9 text-[1.12rem] leading-relaxed">
<div class="card roomy !py-9">

<b>1 · Forward process.</b> How is noise added? How do we jump to a given $t$ without waiting through 1000 steps?

</div>
<div class="card roomy !py-9"><b>2 · Training.</b> Exactly what target does the network learn?</div>
<div class="card roomy !py-9"><b>3 · Sampling.</b> How is a new image generated? How do we add a prompt?</div>
</div>

---

<div class="eyebrow">02 · Forward process · demo</div>

# Forward process: adding noise step by step

<div class="grid grid-cols-[auto_1fr] gap-6 mt-4 items-stretch">
<ForwardDiffusion />
<div class="flex flex-col justify-between gap-4 text-[0.98rem] leading-relaxed">
<div class="mathbox roomy !py-4">

<b>Single step.</b> Shrink the image a little and add $\beta_t$ worth of noise:

<div class="text-[1.06rem] my-1.5">

$q(x_t\,|\,x_{t-1}) = \mathcal{N}\big(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\big)$

</div>

$\beta_t$ is a small number; in the linear schedule it rises from $10^{-4}$ to $0.02$.

</div>
<div v-click class="mathbox roomy !py-4" style="background: var(--c-data-soft); border: 1.5px solid var(--c-data)">

<b class="data">Shortcut (closed form):</b> jump to any $t$ in one step:

<div class="text-[1.08rem] my-1.5">

$x_t = {\color{#2556C4}\sqrt{\bar\alpha_t}\,x_0} + {\color{#B4531A}\sqrt{1-\bar\alpha_t}\,\varepsilon}$

</div>

$\bar\alpha_t = \prod_{s\le t}(1-\beta_s)$: the share of the image remaining at time $t$. Close to 1 at the start, nearly 0 at the end.

</div>
<div v-click class="card roomy !py-4 text-[0.97rem] leading-relaxed">

<b>Why does it matter?</b> In training we do not need to run all 1000 steps one by one; for a random $t$, $x_t$ is available immediately. The squares of the coefficients sum to 1, so the magnitude is preserved.

</div>
</div>
</div>

<Derivation title="Derivation of the closed form">

With $\alpha_t = 1-\beta_t$ a single step is: $\;x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{1-\alpha_t}\,\varepsilon_{t-1}$

Combining two steps: $\;x_t = \sqrt{\alpha_t\alpha_{t-1}}\,x_{t-2} + \sqrt{\alpha_t(1-\alpha_{t-1})}\,\varepsilon_{t-2} + \sqrt{1-\alpha_t}\,\varepsilon_{t-1}$

The sum of two independent Gaussians is again Gaussian; the variance is: $\;\alpha_t(1-\alpha_{t-1}) + (1-\alpha_t) = 1 - \alpha_t\alpha_{t-1}$

By induction: $\;x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon,\quad \bar\alpha_t=\prod_{s=1}^t\alpha_s$, i.e. $q(x_t|x_0)=\mathcal{N}(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)$

Cosine schedule (Nichol & Dhariwal): $\bar\alpha_t = f(t)/f(0)$, $f(t)=\cos^2\!\big(\tfrac{t/T+s}{1+s}\cdot\tfrac{\pi}{2}\big)$. The linear schedule destroys information too early (the two can be compared in the demo).

</Derivation>

---

<div class="eyebrow">02 · Numerical example</div>

# Forward step and backward estimate on a single pixel

<div class="grid grid-cols-2 gap-7 mt-7 text-[1.08rem] leading-relaxed">
<div class="flex flex-col gap-6">
<div class="card roomy !py-6">

<b>Step 1 · Adding noise.</b> Let the pixel value be $x_0 = 2.0$, the noise $\varepsilon = 0.5$ and $t=500$ (linear schedule). At this step $\sqrt{\bar\alpha_t} \approx 0.280$, $\sqrt{1-\bar\alpha_t} \approx 0.960$.

<div class="text-[1.15rem]">

$$x_t = 0.280\cdot2.0 + 0.960\cdot0.5 = 1.040$$

</div>

</div>
<div v-click class="card roomy !py-5">

<b>Step 2 · The network's prediction.</b> The network sees only $x_t=1.040$ and $t=500$, and predicts the added noise: $\hat\varepsilon$.

</div>
<div v-click class="card roomy !py-5">

<b>Step 3 · Recovering the clean pixel.</b> We invert the formula:

<div class="text-[1.18rem]">

$$\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\hat\varepsilon}{\sqrt{\bar\alpha_t}}$$

</div>

</div>
</div>
<div class="flex flex-col gap-5">
<div v-click class="card roomy !py-5" style="border-color: var(--c-data)">

<b>Case A · Perfect prediction.</b> If $\hat\varepsilon = 0.50$:

<div class="text-[1.18rem]">

$$\hat x_0 = \frac{1.040 - 0.960\cdot0.50}{0.280} = 2.000$$

</div>

</div>
<div v-click class="card roomy !py-5" style="border-color: var(--c-noise)">

<b>Case B · A small error of 0.05.</b> If $\hat\varepsilon = 0.45$, then $\hat x_0 = 2.171$. The tiny error grew by about <b>3.4 times</b> to 0.171.

</div>
<div v-click class="callout roomy !py-6 flex-1 flex flex-col justify-center">

<b>Why not clean up in a single step?</b> As the noise increases, this amplification exceeds 100 times. That is why at each step we correct a little and refresh the estimate.

</div>
</div>
</div>

---

<div class="eyebrow">02 · Training</div>

# Training: predicting the added noise

<div class="mt-4">
<FlowRow :items="[
  { label: 'x<sub>0</sub> ~ data', kind: 'data' },
  { label: 't ~ U{1…T}', sub: 'ε ~ N(0, I)', kind: 'noise' },
  { label: 'x<sub>t</sub> = √ᾱ x<sub>0</sub> + √(1−ᾱ) ε', sub: 'closed form, one step' },
  { label: 'ε<sub>θ</sub>(x<sub>t</sub>, t)', kind: 'net', sub: 'U-Net' },
  { label: '‖ε − ε̂‖²', sub: 'MSE, backpropagation' },
]" />
</div>

<div v-click class="mathbox roomy !py-8 mt-8 text-center text-[1.46rem]" style="background: var(--c-data-soft); border: 1.5px solid var(--c-data)">

$$\mathcal{L}_\text{simple} = \mathbb{E}_{x_0,\varepsilon,t}\,\big\|\varepsilon - \varepsilon_\theta\big(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\varepsilon,\ t\big)\big\|^2$$

</div>

<div class="grid grid-cols-3 gap-6 mt-9 text-[1.12rem] leading-relaxed">
<div v-click class="card roomy !py-8">

<b>One training step.</b> (1) Sample $x_0$ from the data. (2) Sample a random $t$ and $\varepsilon$. (3) Build $x_t$ with the closed form. (4) Get $\hat\varepsilon = \varepsilon_\theta(x_t,t)$ from the network. (5) Backpropagate the squared error.

</div>
<div v-click class="card roomy !py-8">

<b>Why is it stable?</b> There is no two-network game. Input $x_t$, target $\varepsilon$: plain regression. This simple loss is also derived from the ELBO.

</div>
<div v-click class="card roomy !py-8">

<b>The network: U-Net.</b> The input is an image and the output is a noise map of the same size; U-Net is made for exactly this. Time $t$ and text are given to the network separately (Section 3).

</div>
</div>

<Derivation title="From the ELBO to the simple MSE">

Upper bound on the negative log-likelihood: $\;-\log p_\theta(x_0) \le \mathbb{E}_q\Big[\underbrace{\mathrm{KL}(q(x_T|x_0)\|p(x_T))}_{\text{constant}} + \sum_{t>1}\mathrm{KL}\big(q(x_{t-1}|x_t,x_0)\,\|\,p_\theta(x_{t-1}|x_t)\big) - \log p_\theta(x_0|x_1)\Big]$

By Bayes the posterior is Gaussian: $\;q(x_{t-1}|x_t,x_0) = \mathcal{N}(\tilde\mu_t, \tilde\beta_t I)$, $\;\tilde\mu_t = \dfrac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0 + \dfrac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t$, $\;\tilde\beta_t = \dfrac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$

Substituting $x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\varepsilon)/\sqrt{\bar\alpha_t}$: $\;\tilde\mu_t = \dfrac{1}{\sqrt{\alpha_t}}\Big(x_t - \dfrac{\beta_t}{\sqrt{1-\bar\alpha_t}}\varepsilon\Big)$

The model is parameterised the same way ($\varepsilon\to\varepsilon_\theta$) and the variance $\sigma_t^2$ is fixed: $\;\mathrm{KL} = \dfrac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}\,\|\varepsilon - \varepsilon_\theta(x_t,t)\|^2 + C$

Ho et al. drop the weighting coefficient and arrive at $\mathcal{L}_\text{simple}$. The unweighted form is a reweighted version of the ELBO and gives better visual quality.

</Derivation>

---

<div class="eyebrow">02 · Sampling · demo</div>

# Sampling: walking back step by step from noise to data

<div class="grid grid-cols-[39.5rem_1fr] gap-6 mt-3 items-stretch">
<DdpmSampler />
<div class="flex flex-col justify-between gap-3 text-[0.94rem] leading-relaxed">
<div class="card !py-2.5 !px-4 text-[0.86rem] flex items-center justify-between mono">
  <span class="noise font-semibold">x<sub>T</sub> ~ N(0, I)</span><span>→</span><span class="font-semibold">ε<sub>θ</sub>(x<sub>t</sub>, t)</span><span>→</span><span>x<sub>t−1</sub> <span class="muted">(T steps)</span></span><span>→</span><span class="data font-semibold">x<sub>0</sub></span>
</div>
<div class="mathbox !py-3 !px-4">

<b>DDPM step.</b> Subtract part of the predicted noise and add a little fresh noise ($\sigma_t z$):

<div class="text-[1.02rem] mt-1">

$x_{t-1} = \dfrac{1}{\sqrt{\alpha_t}}\Big(x_t - \dfrac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon_\theta(x_t,t)\Big) + \sigma_t z$

</div>

</div>
<div v-click class="mathbox !py-3 !px-4">

<b>The network's "clean version" estimate</b> (blue squares in the demo): $\;\hat x_0 = \dfrac{x_t - \sqrt{1-\bar\alpha_t}\,\varepsilon_\theta}{\sqrt{\bar\alpha_t}}$

</div>
<div v-click class="card !py-3 !px-4">

<b>The price: speed.</b> DDPM needs 1000 network calls; quality drops as the steps decrease. In large models, 20–50 steps suffice with DDIM.

</div>
<div v-click class="card !py-3 !px-4">

<b>DDIM (Denoising Diffusion Implicit Model): no fresh noise.</b> $x_{t-1} = \sqrt{\bar\alpha_{t-1}}\,\hat x_0 + \sqrt{1-\bar\alpha_{t-1}}\,\varepsilon_\theta$. The same network, but now a fixed (deterministic) <b>ODE</b> (ordinary differential equation): the same noise always leads to the same result.

</div>
</div>
</div>

<Derivation title="Relation between ε, the score and x̂₀ (Tweedie)">

Conditional score: $\;\nabla_{x_t}\log q(x_t|x_0) = -\dfrac{x_t - \sqrt{\bar\alpha_t}x_0}{1-\bar\alpha_t} = -\dfrac{\varepsilon}{\sqrt{1-\bar\alpha_t}}$

Denoising score matching: the network that predicts $\varepsilon$ also predicts the marginal score: $\;s_\theta(x_t,t) \approx \nabla\log q_t(x_t) = -\dfrac{\varepsilon_\theta(x_t,t)}{\sqrt{1-\bar\alpha_t}}$

Tweedie's formula: $\;\mathbb{E}[x_0\,|\,x_t] = \dfrac{x_t + (1-\bar\alpha_t)\nabla\log q_t(x_t)}{\sqrt{\bar\alpha_t}}$. This expression is exactly the $\hat x_0$ formula.

Consequence: the $\varepsilon$ estimate, the score estimate and the $\mathbb{E}[x_0|x_t]$ estimate can be converted into one another linearly. The noise-free backward walk is an ODE (the probability flow ODE); Flow Matching uses this ODE view directly.

</Derivation>

---
routeAlias: ek-denoise
---

<div class="eyebrow">02 · Real model · demo</div>

# Denoising in a real model: overall structure first, then detail

<DenoiseStrip />

<div class="text-[0.95rem] mt-3 leading-relaxed">

<b>Setup.</b> Stable Diffusion 1.5, DDIM 50 steps, $w = 7.5$. On the left the noisy state at that step, on the right the network's "this is what the result will be" estimate. ~Step 5: sky and horizon · steps 15–20: the tower · last steps: seagulls and texture.

</div>

---
routeAlias: cfg
---

<div class="eyebrow">02 · Conditional generation</div>

# Classifier-free guidance (CFG): tuning the influence of the prompt

<div class="mathbox roomy !py-4 text-center text-[1.24rem] mt-2" style="background: var(--c-data-soft); border: 1.5px solid var(--c-data)">

$$\tilde\varepsilon = \underbrace{\varepsilon_\theta(x_t,\varnothing)}_{\text{unconditional estimate}} + w\,\big(\underbrace{\varepsilon_\theta(x_t,c) - \varepsilon_\theta(x_t,\varnothing)}_{\text{direction of the prompt}}\big)$$

</div>

<div class="grid grid-cols-2 gap-6 mt-5 text-[0.95rem] leading-relaxed">
<div class="flex flex-col gap-4">
<div class="card roomy">

<b>Why is it needed?</b> Even though the model $\varepsilon_\theta(x_t, c)$ receives the prompt, it often listens only half-heartedly. We need to "turn up the volume" of the prompt.

</div>
<div v-click="1" class="card roomy">

<b>How does it work?</b> Two estimates at every step: with the prompt ($c$) and without it ($\varnothing$). Their difference = the direction of the prompt. This difference is amplified by $w$ ($w=0$ no prompt, $w=1$ the normal model).

</div>
<div v-click="3" class="card roomy">

<b>One network is enough.</b> In training, ~10% of the prompts are left empty. The same network learns both tasks; no separate classifier is needed.

</div>
</div>
<div class="flex flex-col gap-4">
<div v-click="2" class="card roomy flex-1 flex flex-col justify-center">

<b>Numerical example.</b> Let $\varepsilon_\varnothing = 0.20$, $\varepsilon_c = 0.50$, $w = 7.5$:

$$\tilde\varepsilon = 0.20 + 7.5\cdot(0.50 - 0.20) = 2.45$$

The 0.30 difference created by the prompt was amplified 7.5 times.

</div>
<div v-click="4" class="card roomy flex-1 flex flex-col justify-center">

<b>The price.</b> As $w$ grows, adherence to the prompt increases and diversity decreases; at very large $w$ the colours burn out. The network runs twice at every step.

</div>
</div>
</div>

<Derivation title="Bayesian view of CFG">

Bayes: $\;\nabla\log p(x|c) = \nabla\log p(x) + \nabla\log p(c|x)$

If the classifier term is amplified by $w$: $\;\nabla\log p(x) + w\,\nabla\log p(c|x) = (1-w)\,\nabla\log p(x) + w\,\nabla\log p(x|c)$

As $t\to0$ this is the score of the distribution $\;\tilde p_w(x|c) \propto p(x)\,p(c|x)^w$: for $w>1$ the samples concentrate in the regions where the classifier is most confident. At noisy $t$ the relation is approximate (adding noise and exponentiation do not commute).

Using the conversion between score and ε ($s = -\varepsilon/\sqrt{1-\bar\alpha}$): $\;\tilde\varepsilon = (1-w)\,\varepsilon_\varnothing + w\,\varepsilon_c = \varepsilon_\varnothing + w(\varepsilon_c - \varepsilon_\varnothing)$.

</Derivation>

---

<div class="eyebrow">02 · Conditional generation · demo</div>

# Effect of the guidance scale: same noise, different w

<CfgGrid />

<div class="text-[0.94rem] mt-3 leading-relaxed mx-auto" style="max-width: 63rem">

<b>Setup.</b> Stable Diffusion 1.5. In each row the initial noise is the same and only $w$ changes. $w=0$: no prompt · $w=1$: weak adherence · $w=3$: the scene settles · $w=7.5$: matches the prompt · $w=15$: colours burn out, diversity drops.

</div>

---
routeAlias: ldm
---

<div class="eyebrow">03 · Latent diffusion · LDM: Latent Diffusion Model</div>

# Why Latent Diffusion? The cost of pixel space

<div class="grid grid-cols-2 gap-8 mt-10 text-center">
  <div class="card !py-14"><div class="text-[5rem] leading-none font-semibold" style="font-family: var(--f-display); color: var(--c-accent-dark)">786,432</div><div class="muted text-xl mt-5">dimensions: 512×512×3 pixel values</div></div>
  <div class="card !py-14"><div class="text-[5rem] leading-none font-semibold" style="font-family: var(--f-display)">× 1000</div><div class="muted text-xl mt-5">steps (DDPM); the U-Net processes this tensor at every step</div></div>
</div>

<div class="grid grid-cols-2 gap-8 mt-10 text-[1.12rem] leading-relaxed">
<div v-click class="card roomy !py-10">

<b>Observation.</b> Most of these numbers are fine pixel details the eye does not notice. In pixel space most of the computation is spent on them.

</div>
<div v-click class="card roomy !py-10" style="border-color: var(--c-data)">

<b>The solution: split the job in two.</b> (1) <b>Compress:</b> an autoencoder reduces the image to a small latent (like a zip file). (2) <b>Generate:</b> diffusion works only in this small latent.

</div>
</div>

---
routeAlias: xattn
---

<div class="eyebrow">03 · Latent diffusion</div>

# Latent Diffusion: data flow, loss and text conditioning

<div class="flex flex-col gap-3.5 mt-3 mb-6">
<div class="flex items-center gap-3"><span class="mono text-[0.82rem] font-semibold muted shrink-0" style="width: 4.8rem">TRAINING</span>
<FlowRow :items="[
  { label: 'x', kind: 'data', sub: '512×512×3' },
  { label: 'E (frozen)', kind: 'net', sub: 'VAE encoder' },
  { label: 'z<sub>0</sub> → z<sub>t</sub>', kind: 'noise', sub: '64×64×4, closed form' },
  { label: 'ε<sub>θ</sub>(z<sub>t</sub>, t, c)', kind: 'net', sub: 'U-Net' },
  { label: '‖ε − ε̂‖²', sub: 'MSE (D is not used)' },
]" />
</div>
<div v-click="1" class="flex items-center gap-3"><span class="mono text-[0.82rem] font-semibold muted shrink-0" style="width: 4.8rem">GENERATION</span>
<FlowRow :items="[
  { label: 'z<sub>T</sub> ~ N(0, I)', kind: 'noise', sub: '64×64×4' },
  { label: 'z<sub>T</sub> → … → z<sub>0</sub>', kind: 'net', sub: 'T denoising steps' },
  { label: 'D (frozen)', kind: 'net', sub: 'VAE decoder (once)' },
  { label: 'x̂', kind: 'data', sub: '512×512×3' },
]" />
</div>
</div>

<div v-click="2" class="grid grid-cols-2 gap-6 text-[1.0rem] leading-relaxed">
<div class="card roomy !py-5">

<b>Stage 1 · Why isn't it blurry?</b> This autoencoder does not generate, it only compresses; it is trained once and frozen. Instead of L2 it is trained with <b>L1 + a perceptual loss (LPIPS: Learned Perceptual Image Patch Similarity) + a small GAN loss</b>, so details are preserved.

</div>
<div class="mathbox roomy !py-5 flex flex-col justify-center">

<b>Stage 2 · Diffusion in the latent.</b> The same loss as DDPM; only $z = E(x)$ instead of $x$:

<div class="text-[1.16rem] mt-2 text-center">

$$\mathcal{L}_\text{LDM} = \mathbb{E}_{z_0,\,\varepsilon,\,t}\,\|\varepsilon - \varepsilon_\theta(z_t, t, \tau(y))\|^2$$

</div>

</div>
</div>

<div class="grid grid-cols-2 gap-6 mt-6 text-[1.0rem] leading-relaxed">
<div v-click="3" class="mathbox roomy !py-5 flex flex-col justify-center">

<b>How does the text get in? Cross-attention.</b> $Q$ comes from the image, $K$ and $V$ from the text ($\tau(y)$: the output of a CLIP or T5 text encoder):

<div class="text-[1.08rem] mt-1.5 leading-loose">

$Q = W_Q\,\varphi(z_t),\quad K = W_K\,\tau(y),\quad V = W_V\,\tau(y)$

$\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\!\big(QK^\top/\sqrt{d}\big)\,V$

</div>

</div>
<div v-click="4" class="card roomy !py-5">

<b>Dimension example.</b> 4096 latent positions × 77 text tokens = a $4096\times77$ attention table. This is how the word "tower" focuses on where the tower is in the image.

</div>
</div>

---

<div class="eyebrow">03 · Compression · demo</div>

# Latent compression: from 786,432 dimensions to 16,384

<VaeCompress />

<div class="grid grid-cols-2 gap-6 mt-5 text-[0.97rem] leading-relaxed">
<div v-click class="card roomy">

<b>In numbers.</b> $786{,}432 \to 64\cdot64\cdot4 = 16{,}384$: <b>48 times</b> smaller. The latent is still processed like a 2D map. Newer models (SD3 = Stable Diffusion 3, FLUX, Lumina) use 16 channels (12 times); on the same photo the PSNR (Peak Signal-to-Noise Ratio) rises from 22.1 dB to 30.9 dB.

</div>
<div v-click class="callout roomy flex flex-col gap-2 justify-center">
<b class="tracking-widest text-sm">NEXT STEP</b>
<span>The cost went down. But the backbone is still a <b>U-Net</b>: it is unclear what we gain by scaling it up. With Transformers, quality improves steadily as compute grows.</span>
</div>
</div>

---
routeAlias: dit
---

<div class="eyebrow">04 · Diffusion Transformer · demo</div>

# DiT: splitting the latent into patches and processing it with a Transformer

<PatchifyDemo />

<div class="grid grid-cols-3 gap-4 mt-3 text-[0.93rem] leading-relaxed">
<div class="card">

<b>1 · Split (patchify).</b> The latent ($32\times32\times4$) is cut into $p\times p$ pieces, like a jigsaw. Each piece becomes a token and position information is added. The number of tokens is $N = (32/p)^2$.

</div>
<div v-click="1" class="card">

<b>2 · DiT blocks.</b> The tokens pass through $L$ Transformer blocks. Time $t$ and the condition are fed into every block with adaLN-Zero (next slide).

</div>
<div v-click="1" class="card">

<b>3 · Merge (unpatchify).</b> The tokens are turned back into pieces, and a noise estimate $\hat\varepsilon$ with the latent's shape comes out.

</div>
</div>

<div v-click="2" class="mathbox !py-2.5 !px-4 mt-3 text-[0.9rem] leading-snug">

<b>FID</b> (Fréchet Inception Distance, a quality measure): how closely do the generated images resemble real ones? The distance between the feature distributions of the two sets: $\|\mu_r-\mu_g\|^2 + \mathrm{Tr}\big(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2}\big)$. <b>Lower is better.</b>

</div>

<Derivation title="Patch size and compute cost">

For an $I\times I$ latent and patch size $p$, the number of tokens is $\;N = (I/p)^2$. Example $I=32$: $p=8\to16$, $p=4\to64$, $p=2\to256$.

The self-attention cost in one block is $\;O(N^2 d)$ (the score matrix is $N\times N$); the cost of the MLP and projections is $\;O(N d^2)$.

If $p$ is halved, $N$ grows four times: attention grows 16 times, the linear parts 4 times. The parameter count hardly changes (only the input/output projection does).

Hence $p$ is a knob that adjusts compute (Gflops) without enlarging the model.

</Derivation>

---

<div class="eyebrow">04 · DiT block · adaLN: adaptive Layer Normalization</div>

# adaLN-Zero: injecting time and condition into the block

<div class="grid grid-cols-[30.5rem_1fr] gap-6 mt-2 items-center text-[0.94rem] leading-relaxed">
<DitBlockDiagram />
<div class="flex flex-col gap-3.5">
<div v-click class="mathbox roomy">

<b>Block equations.</b> Time and class $c = \mathrm{emb}(t) + \mathrm{emb}(y)$ pass through a small MLP (Multilayer Perceptron) and produce 6 "control knobs": $(\gamma_1,\beta_1,\alpha_1,\gamma_2,\beta_2,\alpha_2)$. $\gamma$ scales, $\beta$ shifts, $\alpha$ is a gate.

<div class="text-[1.03rem] mt-1.5 leading-loose">

$h \leftarrow h + \alpha_1 \odot \mathrm{Attn}\big((1+\gamma_1) \odot \mathrm{LN}(h) + \beta_1\big)$

$h \leftarrow h + \alpha_2 \odot \mathrm{MLP}\big((1+\gamma_2) \odot \mathrm{LN}(h) + \beta_2\big)$

</div>

</div>
<div v-click class="card">

<b>"Zero": the knobs start at zero.</b> Let $h = 2.0$, $\mathrm{LN}(h) = 1.0$ and $\mathrm{Attn}(1.0) = 0.8$:
- <b>At the start</b> ($\gamma=\beta=\alpha=0$): $h_\text{out} = 2.0 + 0\cdot 0.8 = 2.0$ → the block passes the input through unchanged; a deep network trains without trouble.
- <b>In training</b> ($\gamma=0.5,\ \beta=0.1,\ \alpha=0.2$): the input becomes $1.5\cdot1.0+0.1=1.6$; $0.2\cdot\mathrm{Attn}(1.6)$ is added to the output. The block comes into play.

</div>
<div v-click class="card text-[0.91rem]">

<b>Why this method?</b> Making the condition a separate token: FID 35.2. Cross-attention: FID 26.1 (+16% compute). adaLN-Zero: FID 19.5, with almost no extra compute. With text conditioning (SD3, FLUX), text and image tokens enter self-attention together (<b>MMDiT</b>: Multimodal Diffusion Transformer).

</div>
</div>
</div>

<Derivation title="Why doesn't zero initialisation prevent learning?">

Since $\alpha_1=\alpha_2=0$ at the start, $h_\text{out} = h_\text{in}$: a network with $L$ blocks is the identity function at initialisation.

But the derivative with respect to $\alpha$ is not zero: $\;\partial h_\text{out}/\partial\alpha_1 = \mathrm{Attn}(\cdot) \ne 0$. So $\alpha$ is updated from the very first step and the blocks gradually come into play during training.

</Derivation>

---

<div class="eyebrow">04 · Scaling</div>

# The key gain of DiT: predictable scaling

<div class="grid grid-cols-2 gap-7 mt-7 text-[1.05rem] leading-relaxed">
<div class="card roomy !py-6 flex flex-col justify-between gap-4">

<div><b>Same model, smaller patches.</b> DiT-XL (675M parameters, 400K steps, no guidance):</div>

<div class="summary-wrap">
  <table class="summary-table">
    <thead>
      <tr>
        <th>Configuration</th>
        <th style="text-align:right">Tokens N</th>
        <th style="text-align:right">Gflops</th>
        <th style="text-align:right">FID-50K</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="col-method">XL/8</td>
        <td style="text-align:right" class="mono">16</td>
        <td style="text-align:right" class="mono">7.39</td>
        <td style="text-align:right" class="mono">106</td>
      </tr>
      <tr>
        <td class="col-method">XL/4</td>
        <td style="text-align:right" class="mono">64</td>
        <td style="text-align:right" class="mono">29.05</td>
        <td style="text-align:right" class="mono">43.0</td>
      </tr>
      <tr class="row-highlight">
        <td class="col-method">XL/2</td>
        <td style="text-align:right" class="mono">256</td>
        <td style="text-align:right" class="mono">118.64</td>
        <td style="text-align:right" class="mono col-gain"><b>19.5</b></td>
      </tr>
    </tbody>
  </table>
</div>

<div class="text-[0.92rem] muted">The parameter count is fixed; only the number of tokens and the compute increase.</div>

</div>
<div class="flex flex-col gap-6">
<div v-click class="card roomy !py-6 flex-1 flex flex-col justify-center">

<b>What determines quality: compute.</b> S/2 (6.06 Gflops, FID 68.4) and B/4 (5.56 Gflops, FID 68.38): different sizes, similar compute, almost the same quality. The Gflops–FID correlation is $-0.93$.

</div>
<div v-click class="card roomy !py-6 flex-1 flex flex-col justify-center">

<b>Large scale.</b> The 28-block DiT-XL/2 ($d=1152$, 16 heads, 675M parameters), with long training and CFG, reaches an FID of <b>2.27</b> on ImageNet 256×256.

</div>
</div>
</div>

<div v-click class="callout roomy !py-6 mt-8 flex gap-6 items-center text-[1.08rem] leading-relaxed">
<b class="tracking-widest shrink-0">NEXT STEP</b>
<span>The latent space and a well-scaling architecture are ready. But generation still takes dozens of steps and the path is curved. Can we fix the path itself?</span>
</div>

---
routeAlias: flow
---

<div class="eyebrow">05 · Flow matching</div>

# The geometry of the path: the curved diffusion path and the straight path

<div class="mathbox roomy !py-6 mb-9 mt-7 text-[1.12rem] flex items-center justify-between" style="background: #FBEEE3; border: 1.5px solid var(--c-noise)">
  <span><b class="noise">Change of notation:</b> In Diffusion, <span class="mono">x<sub>0</sub> = data, x<sub>T</sub> = noise</span>.</span>
  <span>In Flow Matching, <span class="mono font-semibold">x<sub>0</sub> = noise (t=0) → x<sub>1</sub> = data (t=1)</span>.</span>
</div>

<div class="grid grid-cols-2 gap-8 text-[1.12rem] leading-relaxed">
<div v-click="1" class="card roomy !py-9">

<b>Diffusion path: curved.</b> $x_t = a_t\,x_\text{data} + b_t\,\varepsilon$, $a_t = \sqrt{\bar\alpha_t}$, $b_t = \sqrt{1-\bar\alpha_t}$. Because $a_t^2 + b_t^2 = 1$ the path is a <b>circular arc</b>; the velocity changes continuously.

</div>
<div v-click="2" class="card roomy !py-9" style="border-color: var(--c-data)">

<b>Flow Matching path: straight.</b> A straight line from noise to image: $x_t = (1-t)\,x_0 + t\,x_1$. The velocity $dx_t/dt = x_1 - x_0$ is <b>constant</b>. A constant-velocity path is easy to follow in few steps.

</div>
</div>

<div class="grid grid-cols-3 gap-6 mt-9 text-[1.08rem] leading-relaxed">
<div v-click="3" class="card roomy !py-9">

<b>The ODE view.</b> With DDIM we solved an ODE. Flow Matching learns the velocity of this ODE directly: $dx/dt = v_\theta(x,t)$.

</div>
<div v-click="3" class="card roomy !py-9">

<b>The Euler step.</b> $x_{t+\Delta t} = x_t + \Delta t\cdot v_\theta(x_t, t)$: take a step in the direction of the velocity. If the velocity is constant even a large step is exact; if it changes, many steps are needed.

</div>
<div v-click="4" class="card roomy !py-9">

<b>Caution.</b> It is the path of a <b>single pair</b> that is straight. The paths of the whole distribution can still curve; we will see this two slides later.

</div>
</div>

---

<div class="eyebrow">05 · Flow matching</div>

# Flow Matching: training, generation and a numerical example

<div class="flex flex-col gap-5 mt-6 mb-9">
<div class="flex items-center gap-3"><span class="mono text-[0.84rem] font-semibold muted shrink-0" style="width: 4.6rem">TRAINING</span>
<FlowRow compact :items="[
  { label: 'x<sub>0</sub> ~ N(0, I)', kind: 'noise' },
  { label: 'x<sub>1</sub> ~ data', kind: 'data' },
  { label: 't ~ U[0, 1]' },
  { label: 'x<sub>t</sub> = (1−t)x<sub>0</sub> + t·x<sub>1</sub>', sub: 'straight path, one step' },
  { label: 'v<sub>θ</sub>(x<sub>t</sub>, t)', kind: 'net', sub: 'U-Net / DiT' },
  { label: '‖v<sub>θ</sub> − (x<sub>1</sub> − x<sub>0</sub>)‖²', sub: 'MSE' },
]" />
</div>
<div v-click="1" class="flex items-center gap-3"><span class="mono text-[0.84rem] font-semibold muted shrink-0" style="width: 4.6rem">GENERATION</span>
<FlowRow compact :items="[
  { label: 'x<sub>0</sub> ~ N(0, I)', kind: 'noise' },
  { label: 'x ← x + Δt · v<sub>θ</sub>(x, t)', kind: 'net', sub: 'K Euler steps, t: 0 → 1' },
  { label: 'x<sub>1</sub>', kind: 'data', sub: 'generated sample' },
]" />
</div>
</div>

<div class="grid grid-cols-3 gap-6 text-[1.12rem] leading-relaxed">
<div v-click="1" class="mathbox roomy !py-9 min-h-[21rem] flex flex-col justify-between">

<b>Loss (Conditional Flow Matching).</b>

<div class="text-[0.98rem] my-2">

$$\mathcal{L}_\text{CFM} = \mathbb{E}_{t,x_0,x_1}\,\big\|v_\theta(x_t,t) - (x_1 - x_0)\big\|^2$$

</div>

The network predicts the velocity at the point $x_t$. No simulation; the loss is again a plain MSE.

</div>
<div v-click="2" class="card roomy !py-9 min-h-[21rem] flex flex-col justify-center">

<b>Numerical example (1D).</b> Noise $x_0=-1$, data $x_1=3$, velocity $v = 4$. 4 Euler steps: $-1 \to 0 \to 1 \to 2 \to 3$, error 0. On the curved (diffusion) path the same 4 steps stay at $3.34$.

</div>
<div v-click="3" class="card roomy !py-9 min-h-[21rem] flex flex-col justify-center">

<b>Why does it work?</b> Training on individual pairs teaches the whole distribution (Lipman et al., 2023). The network learns the average velocity of all straight paths passing through a point: $v^*(x,t) = \mathbb{E}[x_1 - x_0 \mid x_t = x]$.

</div>
</div>

<Derivation title="Conditional → marginal: why does it give the same gradient?">

Marginal path: $\;p_t(x) = \int p_t(x|x_1)\,q(x_1)\,dx_1$; marginal velocity: $\;u_t(x) = \int u_t(x|x_1)\,\dfrac{p_t(x|x_1)\,q(x_1)}{p_t(x)}\,dx_1$

What we actually want is $\mathcal{L}_\text{FM} = \mathbb{E}_{t,\,x\sim p_t}\|v_\theta(x,t) - u_t(x)\|^2$, but $u_t$ cannot be computed.

Expanding the squares: the $\|v\|^2$ terms are identical; the cross term satisfies $\;\mathbb{E}_{p_t(x)}\langle v_\theta, u_t(x)\rangle = \mathbb{E}_{q(x_1)\,p_t(x|x_1)}\langle v_\theta, u_t(x|x_1)\rangle$; the $\|u\|^2$ terms do not depend on $\theta$.

Hence $\;\nabla_\theta \mathcal{L}_\text{FM} = \nabla_\theta \mathcal{L}_\text{CFM}$: training with a single-pair target teaches the marginal flow.

Optimum: $\;v^*(x,t) = \mathbb{E}[\,x_1 - x_0 \mid x_t = x\,]$, i.e. the average velocity of all straight lines passing through that point.

</Derivation>

---

<div class="eyebrow">05 · Trajectories · demo</div>

# DDIM and Flow Matching: same noise, different paths

<div class="text-[0.89rem] -mt-1.5 mb-2">

Same noise, two methods. Left: diffusion's <b>DDIM</b>. Right: flow matching with <b>Euler</b>. Both networks have the same size (64×3 MLP).

</div>

<FmCompare />

<div v-click class="text-[0.88rem] mt-2 leading-snug">

<b>Measurement (5 datasets, 5000 samples, "on-data" ratio; FM = Flow Matching).</b> 50 steps: both 89–97%. 8 steps: FM 83–95%, DDIM 46–80%. 4 steps: FM 52–83%, DDIM 19–47%. At 50 steps both take the same noise to almost the same place; the difference appears with few steps.

</div>

---

<div class="eyebrow">05 · Reflow</div>

# Why are the paths still curved? Crossing pairs and Reflow

<div class="grid grid-cols-2 gap-7 mt-6 text-[1.06rem] leading-relaxed">
<div class="card roomy !py-7">

<b>The problem: pairs cross.</b> Noise and data are paired <b>randomly</b>. Example: the paths $-2\to+2$ ($v=+4$) and $+2\to-2$ ($v=-4$) cross at $x=0$ at $t=0.5$. The network learns the average of the two velocities: $v_\theta(0, 0.5) = 0$. Since paths cannot cross, they <b>bend</b>.

</div>
<div v-click class="card roomy !py-7" style="border-color: var(--c-data)">

<b>Reflow (rectified flow).</b> (1) With a trained model, find where each noise goes: $\Phi(x_0)$. (2) Retrain the model on the new pairs $(x_0, \Phi(x_0))$. The new pairs cross less, the paths straighten, and 1–4 steps suffice.

</div>
</div>

<div v-click class="grid grid-cols-3 gap-6 mt-7 text-[1.03rem] leading-relaxed">
<div class="card roomy !py-6"><b>1D experiment measurement.</b> With independent pairing about 48% of the pairs cross; the 1-step Euler error is about 2.0. After reflow the crossing drops to 0% and the 1-step error to about 0.1.</div>
<div class="card roomy !py-6"><b>In practice.</b> Models with 1–4 steps such as rectified flow, InstaFlow and FLUX.1-schnell use reflow or distillation.</div>
<div class="card roomy !py-6"><b>The price.</b> An extra training stage is needed; the errors of the first model partly carry over to the new one.</div>
</div>

<div v-click class="callout roomy !py-5 mt-7 flex gap-6 items-center text-[1.06rem] leading-relaxed">
<b class="tracking-widest shrink-0">NEXT STEP</b>
<span>All the pieces are ready: <b>VAE latent + DiT + Flow Matching + CFG</b>. Now let us look at how they come together in real image and video generation pipelines.</span>
</div>

<Derivation title="Diffusion is also an interpolation path">

General interpolant (data $x_1$, noise $\varepsilon$): $\;x_t = a_t\,x_1 + b_t\,\varepsilon$

Diffusion (VP), converted to FM time ($t=0$ noise, $t=1$ data): $a_t = \sqrt{\bar\alpha_{\tau}}$, $b_t = \sqrt{1-\bar\alpha_{\tau}}$, $\tau = T(1-t)$ (the coefficients lie on a circle: $a^2+b^2=1$). Flow matching / rectified flow: $a_t = t$, $b_t = 1-t$ (a straight line).

Velocity: $\;v = \dot a_t\,x_1 + \dot b_t\,\varepsilon$. From an $\varepsilon$ prediction to velocity: $\hat x_1 = (x_t - b_t\hat\varepsilon)/a_t$, $\;\hat v = \dot a_t\hat x_1 + \dot b_t\hat\varepsilon$

So diffusion and flow matching are members of the same family; the difference lies in the choice of path ($a_t, b_t$) and prediction target ($\varepsilon$ or $v$). SD3 and FLUX use the straight path and $v$ prediction.

</Derivation>

---
routeAlias: goruntu
---

<div class="eyebrow">06 · Image generation · demo</div>

# The modern text-to-image pipeline: putting the components together

<div class="mt-4">
<PipelineNav />
</div>

<div class="text-[1.02rem] mt-6 leading-relaxed">

The text passes through the encoder. In latent space we start from noise. The DiT predicts the flow-matching velocity with CFG. At the very end the VAE decoder runs once and draws the image. Below: <b>Lumina-Image-2.0</b> (2.6B DiT, flow matching, 16-channel VAE); the same noise, different step counts.

</div>

<div v-click class="mt-6">
<FlowSteps />
</div>

---

<div class="eyebrow">06 · Video generation</div>

# Video generation: the spatio-temporal latent and the growth in tokens

<div class="mt-7 mb-9">
<FlowRow compact :items="[
  { label: 'Prompt', sub: 'text' },
  { label: 'Text Enc', kind: 'net' },
  { label: '3D Noise', kind: 'noise', sub: 'T×H×W×C' },
  { label: '3D Patchify', sub: '1×2×2' },
  { label: 'DiT (3D Attn)', kind: 'net', sub: 'flow ODE + CFG' },
  { label: '3D VAE Dec', kind: 'net', sub: 'time ×4, space ×8' },
  { label: 'Video', kind: 'data', sub: 'F frames' },
]" />
</div>

<div v-click class="grid grid-cols-3 gap-6 text-[1.12rem] leading-relaxed">
<div class="card roomy !py-9">

<b>3D VAE.</b> Frames are compressed together: 4 times in time, 8×8 times in space, 16 channels. The first frame is encoded separately; the number of latent frames is $1 + (F-1)/4$.

</div>
<div class="card roomy !py-9">

<b>Spatio-temporal attention.</b> The latent is split into $1\times2\times2$ patches. In newer models such as Wan, every token attends to all the tokens in all the frames.

</div>
<div class="card roomy !py-9">

<b>Consistency across frames.</b> All frames are denoised <b>together</b> from the same block of noise. Generating frames one by one causes flicker and changing objects.

</div>
</div>

<div class="grid grid-cols-2 gap-7 mt-9 text-[1.12rem] leading-relaxed">
<div v-click class="card roomy !py-9">

<b>Numerical example: 121 frames, 720p.</b> 334.5M pixels → 7.1M latent values (47×) → <b>111,600 tokens</b>. This is 27 times the size of a 1024² image (4096 tokens); the attention compute grows about <b>742 times</b>.

</div>
<div v-click class="card roomy !py-9">

<b>A real model: Wan 2.1 T2V 1.3B.</b> 81 frames, 832×480 (5 s at 16 fps), 40 steps. Latent $16\times21\times60\times104$, i.e. <b>32,760 tokens</b>. Denoising takes 418 s on an RTX 3090 (a Lumina 1024² image takes 33 s).

</div>
</div>

---
routeAlias: ek-video
---

<div class="eyebrow">06 · Video · demo</div>

# Video token calculation and the Wan 2.1 example

<VideoTokens />

---

<div class="eyebrow">Summary</div>

# Overall summary: the transitions between approaches

<div class="summary-wrap mt-6">
  <table class="summary-table">
    <thead>
      <tr>
        <th style="width: 14%">Approach</th>
        <th style="width: 24%">From noise to data</th>
        <th style="width: 16%">Steps</th>
        <th style="width: 20%">Gain</th>
        <th style="width: 26%">Limit / remaining problem</th>
      </tr>
    </thead>
    <tbody>
      <tr v-click>
        <td class="col-method">GAN</td>
        <td>one step, <span class="mono">G(z)</span></td>
        <td class="col-steps"><span class="step-pill">1</span></td>
        <td class="col-gain">sharp, fast</td>
        <td class="col-limit">unstable training, mode collapse</td>
      </tr>
      <tr v-click>
        <td class="col-method">VAE</td>
        <td>one step, <span class="mono">D(z)</span></td>
        <td class="col-steps"><span class="step-pill">1</span></td>
        <td class="col-gain">stable training, regular latent</td>
        <td class="col-limit">blurry samples</td>
      </tr>
      <tr v-click>
        <td class="col-method">DDPM</td>
        <td><span class="mono">ε</span> prediction, gradual</td>
        <td class="col-steps"><span class="step-pill">~1000 · DDIM 20–50</span></td>
        <td class="col-gain">high quality and diversity</td>
        <td class="col-limit">expensive and slow in pixel space</td>
      </tr>
      <tr v-click>
        <td class="col-method">Latent Diffusion</td>
        <td>same process, in latent space</td>
        <td class="col-steps"><span class="step-pill">20–50</span></td>
        <td class="col-gain">48× smaller representation</td>
        <td class="col-limit">U-Net scaling unclear</td>
      </tr>
      <tr v-click>
        <td class="col-method">DiT</td>
        <td>Transformer backbone</td>
        <td class="col-steps"><span class="step-pill">20–50</span></td>
        <td class="col-gain">predictable scaling</td>
        <td class="col-limit">many steps, curved path</td>
      </tr>
      <tr v-click class="row-highlight">
        <td class="col-method">Flow Matching</td>
        <td>straight conditional path, velocity prediction</td>
        <td class="col-steps"><span class="step-pill">4–30 · reflow 1–2</span></td>
        <td class="col-gain">simple loss, few steps</td>
        <td class="col-limit"><span class="mono">N²</span> compute at video scale</td>
      </tr>
    </tbody>
  </table>
</div>

<div v-click class="callout roomy !py-5 mt-7 text-[1.03rem] leading-relaxed">
<b>The big picture.</b> <b>Diffusion</b> solved the stability and quality limits of one-step models (GAN/VAE); <b>Latent Diffusion</b> (VAE compression) lowered the high pixel cost; <b>DiT</b> provided architectural scaling; <b>Flow Matching</b> reduced the number of steps and the complexity of the path. The token and attention cost at video scale is still a fundamental bottleneck under active research today.
</div>

---

<div class="eyebrow">References</div>

# References

<div class="grid grid-cols-2 gap-6 mt-4 text-[0.88rem] leading-relaxed">
<div class="card roomy flex flex-col gap-2">
<div class="eyebrow !mb-1">CORE METHOD PAPERS</div>
<div>Goodfellow et al. <i>Generative Adversarial Nets</i>. NeurIPS 2014.</div>
<div>Kingma, Welling. <i>Auto-Encoding Variational Bayes</i>. ICLR 2014.</div>
<div>Ho, Jain, Abbeel. <i>Denoising Diffusion Probabilistic Models</i>. NeurIPS 2020.</div>
<div>Song, Meng, Ermon. <i>Denoising Diffusion Implicit Models</i>. ICLR 2021.</div>
<div>Rombach et al. <i>High-Resolution Image Synthesis with Latent Diffusion Models</i>. CVPR 2022.</div>
<div>Peebles, Xie. <i>Scalable Diffusion Models with Transformers</i>. ICCV 2023.</div>
<div>Lipman et al. <i>Flow Matching for Generative Modeling</i>. ICLR 2023.</div>
<div>Liu, Gong, Liu. <i>Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow</i>. ICLR 2023.</div>
<div>Esser et al. <i>Scaling Rectified Flow Transformers for High-Resolution Image Synthesis</i> (SD3). ICML 2024.</div>
<div>Wan Team. <i>Wan: Open and Advanced Large-Scale Video Generative Models</i>. arXiv:2503.20314, 2025.</div>
</div>
<div class="card roomy flex flex-col gap-2.5">
<div class="eyebrow !mb-1">FURTHER READING AND SURVEY PAPERS</div>
<div>Kingma, Welling. An introduction to variational autoencoders. <i>Found. Trends Mach. Learn.</i> 12(4), 2019.</div>
<div>Croitoru et al. Diffusion models in vision: A survey. <i>IEEE TPAMI</i> 45(9), 2023.</div>
<div>Yang et al. Diffusion models: A comprehensive survey of methods and applications. <i>ACM Computing Surveys</i> 56(4), 2023.</div>
<div>Tong et al. Improving and generalizing flow-based generative models with minibatch optimal transport. <i>TMLR</i>, 2024.</div>
<div>Xing et al. A survey on video diffusion models. <i>ACM Computing Surveys</i> 57(2), 2024.</div>
</div>
</div>

<div class="mathbox mt-5 text-[0.84rem] muted leading-relaxed">
<b>Open models and images.</b> Open-weight models used: Stable Diffusion 1.5, Lumina-Image-2.0, Wan 2.1 T2V 1.3B. The toy demos and measurements were produced for this talk. Photo of Galata: Afurkanakin, Wikimedia Commons, CC0.
</div>

---
layout: center
class: dark-slide
routeAlias: kapanis
---

<div class="text-5xl font-semibold leading-relaxed text-center" style="max-width: 58rem; font-family: var(--f-display)">
Thank you for listening.
</div>

<div class="text-center text-2xl mt-6 muted">I am happy to take questions.</div>

<div class="text-center text-base mt-16 muted"><SlideLink to="ek" class="!text-inherit px-5 py-2 rounded-full border border-white/20 !no-underline hover:border-white/50 transition">Appendix: interactive demos →</SlideLink></div>

---
routeAlias: ek
---

<div class="eyebrow">Appendix</div>

# Appendix: interactive demos for Q&A

<div class="text-base muted mb-6">This section is not part of the talk's running time; it is prepared to show the relevant topic interactively when a question comes up.</div>

<div class="grid grid-cols-3 gap-5 text-base">
  <SlideLink v-for="(s, i) in [
    ['01 · VAE · D3', 'Reparameterisation', 'Gradient flow and the KL computation with z = μ + σε', 'ek-reparam'],
    ['02 · Diffusion · D5', 'Single-pixel calculation', 'How the noise error grows into the x̂₀ error', 'ek-pixel'],
    ['02 · Guidance · D8', '2D classifier-free guidance', 'Three Gaussian classes, fidelity/diversity with w', 'ek-cfg'],
    ['03 · LDM · D10', 'LDM data flow and cross-attention', 'Training/generation paths, real attention maps', 'ek-ldm'],
    ['04 · DiT · D12', 'adaLN-Zero', 'γ, β, α modulation and identity initialisation', 'ek-adaln'],
    ['04 · DiT · D13', 'DiT scaling chart', 'Gflops vs. FID for 12 models', 'ek-scaling'],
    ['05 · Flow Matching · D16', 'Euler on a single pair', 'Straight path vs. circular arc', 'ek-pair'],
    ['05 · Reflow · D15', '1D Reflow live training', 'Crossing pairs straighten out (48% → 0%)', 'ek-reflow'],
  ]" :key="i" :to="s[3]" class="card roomy !no-underline !text-inherit hover:border-[var(--c-data)] transition">
    <div class="mono noise text-[0.8rem] font-semibold">{{ s[0] }}</div>
    <div class="font-semibold text-lg leading-snug mt-1" style="font-family: var(--f-display); color: var(--c-ink)">{{ s[1] }}</div>
    <div class="text-[0.9rem] muted mt-1.5 leading-snug">{{ s[2] }}</div>
  </SlideLink>
</div>

<div class="mathbox mt-6 text-[0.9rem] muted leading-relaxed">
<b>Usage.</b> From any Appendix demo you can return here with the <b>↩ Back to Appendix index</b> button at the top right, and from here to the Q&A slide with <b>↩ Back to closing</b>. For the mathematical derivations, use the <span class="mono">∑</span> buttons on the main slides.
</div>

---
routeAlias: ek-reparam
---

<div class="eyebrow">Appendix · D3 · VAE</div>

# Reparameterisation: moving the randomness into the variable ε

<div class="grid grid-cols-[1fr_24rem] gap-7 mt-4 items-start">
<ReparamDemo />
<div class="text-[1.02rem] leading-relaxed flex flex-col gap-4">
<div class="card roomy !py-6">

$z = \mu + \sigma\,\varepsilon$, $\varepsilon\sim\mathcal{N}(0,1)$. No gradient passes through direct sampling; with this formulation the randomness is moved into $\varepsilon$ and $\partial z/\partial\mu = 1$, $\partial z/\partial\sigma = \varepsilon$. This lets the gradient flow back to the encoder.

</div>
</div>
</div>

---
routeAlias: ek-pixel
---

<div class="eyebrow">Appendix · D5 · Diffusion</div>

# Single-pixel calculation: how the noise-prediction error grows

<PixelCalc />

<div class="card roomy !py-5 text-[1.02rem] mt-6 leading-relaxed">

The default values are the same as in the numerical example in the main flow ($t=500$, $x_0=2$, $\varepsilon=0.5$). The $\delta$ slider adds an error to the noise prediction; the curve on the right shows how the error amplification factor grows with $t$.

</div>

---
routeAlias: ek-cfg
---

<div class="eyebrow">Appendix · D8 · Guidance</div>

# 2D classifier-free guidance: fidelity and diversity

<CfgDemo />

---
routeAlias: ek-ldm
---

<div class="eyebrow">Appendix · D10 · Latent Diffusion</div>

# Latent Diffusion data flow and cross-attention maps

<LdmArch />

---
routeAlias: ek-adaln
---

<div class="eyebrow">Appendix · D12 · DiT</div>

# adaLN-Zero: the effect of the modulation parameters

<AdaLNDemo />

---
routeAlias: ek-scaling
---

<div class="eyebrow">Appendix · D13 · DiT</div>

# DiT scaling chart: the relation between Gflops and FID

<DitScaling />

---
routeAlias: ek-pair
---

<div class="eyebrow">Appendix · D16 · Flow matching</div>

# Euler on a single pair: straight path and circular arc

<div class="grid grid-cols-[1fr_24rem] gap-7 mt-4 items-start">
<PairEuler />
<div class="card roomy !py-6 text-[1.02rem] leading-relaxed">

$x_0=-1$, $x_1=3$, $v=4$. On the straight path 4 (even 1) Euler steps land exactly. On the circular-arc (VP) path the velocity changes as $4.71 \to 4.95 \to 4.44 \to 3.25$; with 4 steps the arrival is 3.34 (error 0.34), with 1 step 3.71.

</div>
</div>

---
routeAlias: ek-reflow
---

<div class="eyebrow">Appendix · D15 · Reflow</div>

# Reflow: straightening of the paths in a 1D toy problem

<FlowReflow />

<div class="card roomy !py-4 text-[0.96rem] mt-5 leading-relaxed">

<b>Setup.</b> Noise $\mathcal{N}(0,1)$ (left), data with two peaks at $\pm2$ (right). Grey lines are pairs matched independently (~48% crossing). <b>Step 1:</b> $v_\theta$ is trained; the paths do not cross but are curved, and with 1 Euler step the samples pile up at the mean. <b>Step 2:</b> with reflow the pairs $(x_0, \Phi(x_0))$ are built; the crossing drops to 0% and the 1-step error from ~2 to ~0.1.

</div>
