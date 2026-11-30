# Machine learning in the browser

All numerical code is in `slides/lib/`. It has no dependencies and does not import Vue, so it also runs in Web Workers.

## Random numbers: `rng.ts`

`mulberry32(seed)` is a 32-bit generator that returns uniform numbers in $[0,1)$. `gaussian` turns two uniforms into one
standard normal sample with the Box–Muller transform,

$$
z=\sqrt{-2\ln u_1}\,\cos(2\pi u_2).
$$

The second normal sample that Box–Muller could give is discarded, which keeps the function stateless.

## Training network: `nn.ts`

`MLP` is a fully connected network with manual backpropagation. A batch is one row-major `Float64Array` of $n\times d$
numbers, and a weight matrix is stored *input × output*.

- **Initialisation**: normal with standard deviation $\sqrt{2/d_\text{in}}$, halved in the last layer.
- **`forward`** keeps pre-activations $z_l$ and activations $h_l$ when `cache` is true.
- **`backward`** receives the gradient of the loss with respect to the output. It *accumulates* parameter gradients and
  returns the gradient with respect to the input. The GAN needs that return value: the generator is trained with the
  gradient that comes out of the discriminator's input.
- **`Adam`** applies bias-corrected updates and then clears the gradients.

Inner loops skip zero inputs and avoid allocating per sample. This is why the code is longer than a textbook version.

## Inference network: `Net` in `ddpm.ts`

Pretrained networks use a second, inference-only class. It stores weights *output × input* (the transpose), which makes
each output a sequential scan over memory. It embeds time exactly as Python does:

$$
\big[x,\;y,\;\sin(f_k t_n),\;\cos(f_k t_n)\big],\qquad f_k=\exp\!\Big(\tfrac{k}{7}\ln 200\Big),\quad k=0,\dots,7,\quad t_n=t/1000 .
$$

For guidance three more inputs hold a one-hot class label; the null label is the zero vector.

## Diffusion sampling: `sample` in `ddpm.ts`

`timesteps(S)` chooses $S+1$ integers between 0 and 1000. Each step from $t$ to $s<t$ first estimates the clean sample,

$$
\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\varepsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}},
$$

and then takes one of two updates:

| Mode | Update |
|---|---|
| DDIM, $\eta=0$ | $x_s=\sqrt{\bar\alpha_s}\,\hat x_0+\sqrt{1-\bar\alpha_s}\,\varepsilon_\theta$ |
| DDPM | a sample of $q(x_s\mid x_t,\hat x_0)$ with $\beta=1-\bar\alpha_t/\bar\alpha_s$ |

Guidance replaces $\varepsilon_\theta$ by $\varepsilon_\varnothing+w(\varepsilon_c-\varepsilon_\varnothing)$ before the
update. The derivations are in [DDPM](../guide/10-ddpm.md), [score and DDIM](../guide/11-score-sde.md) and
[guidance](../guide/12-guidance.md).

## Worker pool

Sampling 1000 steps on the main thread would freeze the page. `DdpmPool` splits the particles into $K$ slices and sends
each to its own worker; particles are independent, so no communication is needed. $K$ is the number of logical
processors minus one, limited to the range 1–4. The pool merges slices and exposes `ready`, the number of complete
frames, so that playback can start before sampling ends. Cancelling means terminating the workers and starting new ones.

::: warning Seeds depend on the number of workers
Each slice uses the seed `seed * 131 + c`, where `c` is the slice index. A machine with fewer than four workers therefore draws
different noise from a machine with four. The distribution is the same; the individual particles are not.
:::

## Flow matching: `fm.ts`

The convention is $t=0$ noise and $t=1$ data, the opposite of diffusion. `fmSample` is the Euler method,
$x\leftarrow x+\tfrac1K v_\theta(x,i/K)$. `FmTrainer` draws a data point, a noise point and a uniform time, and regresses
on $x_1-x_0$. It keeps an exponential moving average of the weights. The averaging rate is 0.2 for the first 200
iterations and 0.02 afterwards, so that early frames are not dominated by the random initial weights. `fm.worker.ts`
trains in 250 ms slices and posts the averaged weights after each.

## GAN: `gan.ts`

One `step()` is `dSteps` discriminator updates and one generator update. With discriminator logit $a$ and $s=\sigma(a)$,
the gradients with respect to the logit are:

| Term | Gradient |
|---|---|
| real samples in the discriminator loss | $s-1$ |
| generated samples in the discriminator loss | $s$ |
| generator, non-saturating | $s-1$ |
| generator, saturating | $-s$ |

The generator step backpropagates through the discriminator and then discards the discriminator's own gradients.
`gauss8Coverage` counts a sample as high quality if it is within 0.5 of a centre, and a mode as covered if it receives
at least 2 % of the samples.

## Quality metric: `precisionMeter`

"On data" percentages come from this function. Let $\delta$ be the 95th percentile of the nearest-neighbour distance from
held-out real samples to a reference set. The score is the fraction of generated samples within $\delta$ of the
reference set. Real data scores about 95 % by construction. It measures fidelity only: a model that produces a single
correct mode also scores high. It is a simplification of the precision of
[Chapter 7](../guide/07-families.md#precision-and-recall).

## VAE decoder: `vaeDecoder.ts`

`decoder.bin` is one float32 array in the order $W_0,b_0,W_1,b_1,W_2,b_2$. The layers are $2\to256\to512\to784$ with ReLU
and a final sigmoid. `vae_mnist.py` prints reference pixels at $z=(0,0)$ so that the two implementations can be compared.
