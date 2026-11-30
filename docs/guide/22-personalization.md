# 22. Personalization and Adaptation

Foundation diffusion models know generic categories ("a golden retriever", "a ceramic mug"), but they do not know *your* dog or *your* product, nor a specific illustrator's custom style. Retraining or full fine-tuning of a multi-billion-parameter generator on 3–10 images is both prohibitively expensive and prone to catastrophic forgetting. This chapter examines the three core mechanisms for fast, modular personalisation: **Textual Inversion**, **DreamBooth**, and **LoRA**.

## Parameter budgets: what should we update?

Given a handful of reference images $\{x^{(i)}\}_{i=1}^m$ ($m \approx 3\text{--}10$), personalisation methods differ primarily in *which* parameters they update:

| Method | Trainable parameters | Typical checkpoint size | Expressiveness |
|---|---|---|---|
| **Textual Inversion** [[gal2023ti]](../references.md#gal2023ti) | One new token embedding $v^* \in \mathbb{R}^d$ | $\sim 3\text{--}50\text{ KB}$ | Low–moderate (limited to base model's semantic span) |
| **LoRA** [[hu2022lora]](../references.md#hu2022lora) | Low-rank adapters $(A, B)$ on attention/MLP weights | $\sim 5\text{--}150\text{ MB}$ | High (subjects, styles, concepts; composable) |
| **DreamBooth** [[ruiz2023dreambooth]](../references.md#ruiz2023dreambooth) | Full backbone (or LoRA) + prior preservation | $\sim 2\text{--}10\text{ GB}$ (or LoRA size) | Very high subject fidelity |

## Textual Inversion

**Textual Inversion** [[gal2023ti]](../references.md#gal2023ti) freezes the entire diffusion backbone and text encoder, introducing only a single new pseudo-word $S_*$ with a learnable embedding vector $v_* \in \mathbb{R}^{d_{\text{text}}}$. Optimisation minimises the standard diffusion loss over the $m$ user images with templated prompts ("a photo of $S_*$"):

$$v_* = \arg\min_v \; \mathbb{E}_{z, c(v), \varepsilon, t}\big\|\varepsilon - \varepsilon_\theta(z_t, t, c_\tau(v))\big\|^2.$$

Because the generator weights never change, the base model cannot forget anything — yet fidelity is bounded by what the frozen generator can already express through text conditioning alone.

## DreamBooth and prior preservation

**DreamBooth** [[ruiz2023dreambooth]](../references.md#ruiz2023dreambooth) fine-tunes the diffusion backbone itself to bind a rare identifier token (e.g. `sks`) paired with the subject's class noun ("a photo of a `[V]` dog") to the 3–5 user images.

Naive fine-tuning on 5 images triggers **language drift** and **overfitting**: the model forgets what generic dogs look like and starts generating the user's dog in the same pose for every "dog" prompt. DreamBooth prevents this with a **class-specific prior preservation loss**:

1. Before fine-tuning, generate $200\text{--}1000$ generic images $x_{\text{pr}}$ from the frozen base model using the class prompt $c_{\text{pr}}$ ("a photo of a dog").
2. During fine-tuning, minimise the combined objective:

$$\mathcal{L}_{\text{DB}}(\theta) = \mathbb{E}\big\|\varepsilon - \varepsilon_\theta(z_t, t, c)\big\|^2 + \lambda_{\text{pr}}\,\mathbb{E}\big\|\varepsilon' - \varepsilon_\theta(z_t^{\text{pr}}, t', c_{\text{pr}})\big\|^2,$$

typically with $\lambda_{\text{pr}} = 1$. The second term anchors the model's prior knowledge of the class while letting the rare identifier `[V]` carve out the specific subject.

## Low-Rank Adaptation (LoRA)

Originally proposed for LLMs by Hu et al. [[hu2022lora]](../references.md#hu2022lora), **LoRA** became the universal distribution format for adapted diffusion and flow models. For any frozen linear weight matrix $W_0 \in \mathbb{R}^{d \times k}$ (typically attention projections $W_Q, W_K, W_V, W_O$ and optionally MLP projections), LoRA adds a trainable low-rank update:

$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r}\,B A, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d, k).$$

- **Initialisation:** $A$ is initialised randomly (e.g. Gaussian) and **$B = 0$**, so $\Delta W = 0$ at step $0$ — preserving the base model identically at initialisation.
- **Zero inference overhead:** at deployment, $\frac{\alpha}{r}BA$ can be merged directly into $W_0$, adding zero latency.
- **Composability:** multiple LoRAs (e.g. a subject LoRA + a watercolour style LoRA) can be linearly blended at inference via $W_0 + w_1 \Delta W_1 + w_2 \Delta W_2$.

**Worked example.** In Lumina-Image-2.0 ($d = k = 2304$), a single full projection matrix has $2304^2 = 5{,}308{,}416$ parameters. A rank-$r = 16$ LoRA requires only $(2304 + 2304) \times 16 = 73{,}728$ parameters — just **$1.39\%$** of the full matrix! Combining DreamBooth's prior-preservation objective with LoRA adapters (DreamBooth-LoRA) delivers high subject fidelity in a few megabytes and trains in minutes on a single consumer GPU.

## Summary

- **Textual Inversion** optimises only a new text embedding vector (tiny storage, zero forgetting, modest fidelity).
- **DreamBooth** fine-tunes the generator with a rare token plus a **prior-preservation loss** on self-generated class images to prevent language drift.
- **LoRA** freezes $W_0$ and learns low-rank matrices $W_0 + \frac{\alpha}{r}BA$ with $B = 0$ at initialisation, cutting trainable parameters by $\sim 50\text{--}100\times$ with zero inference overhead and easy composition.

## Exercises

**Exercise 22.1.** Compute the parameter reduction factor of a rank-$r = 8$ LoRA applied to all four attention projections ($W_Q, W_K, W_V, W_O$) of a $L = 28, d = 1152$ DiT-XL model. What is the checkpoint size in megabytes in FP16 (2 bytes per parameter)?

<details>
<summary>Solution</summary>

Each $d \times d$ matrix has $1152^2 = 1{,}327{,}104$ weights; a rank-$8$ LoRA has $2 \cdot 1152 \cdot 8 = 18{,}432$ weights — a **$72\times$ reduction** ($1.39\%$). Across $4$ projections and $28$ blocks: $28 \cdot 4 \cdot 18{,}432 = 2{,}064{,}384$ parameters $\approx 2.06\text{M}$, which is **$4.13\text{ MB}$** in FP16.

</details>

**Exercise 22.2.** Why does LoRA initialise $A$ randomly and $B = 0$, rather than initialising *both* $A = 0$ and $B = 0$?

<details>
<summary>Solution</summary>

For $y = B(Ax)$, $\partial y/\partial A = B^\top (\dots)$ and $\partial y/\partial B = (\dots)(Ax)^\top$. If both $A = 0$ and $B = 0$, both gradients vanish identically and learning is stuck at a saddle point. Setting $B = 0$ with nonzero $A$ ensures $\Delta W = BA = 0$ at step $0$ while $\partial y/\partial B \ne 0$, unlocking learning immediately.

</details>

**Exercise 22.3.** Suppose you train a DreamBooth model on 4 photos of your cat *without* prior preservation ($\lambda_{\text{pr}} = 0$). Describe two failure modes you will observe at inference.

<details>
<summary>Solution</summary>

1. **Language drift:** prompting "a cat" (without the rare token `[V]`) will increasingly produce your specific cat rather than diverse cats.
2. **Pose/context overfitting:** the model memorises the backgrounds and camera angles of the 4 training photos, failing to place the cat in novel scenes ("on Mars", "wearing sunglasses").

</details>
