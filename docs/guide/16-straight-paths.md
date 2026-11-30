# 16. Straight Paths and Few-Step Generation

In [Chapter 15](15-flow-matching.md) we saw that flow matching's *conditional* training paths are straight lines, yet its learned *marginal* ODE trajectories still bend — causing 1-step Euler sampling to collapse onto the dataset mean. This chapter explains why curvature arises from crossing pairs, how **mini-batch optimal transport** and **reflow** straighten trajectories, how **logit-normal sampling** and **resolution-dependent time shifting** allocate steps where they matter most, and how **distillation** methods (consistency models, adversarial distillation, DMD, Shortcut Models, MeanFlow) compress generation down to 1–4 steps.

## Where does curvature come from?

In independent-coupling CFM, each noise point $x_0$ is paired randomly with a data point $x_1$. In 1D, two random pairs cross whenever $(x_0 - x'_0)(x_1 - x'_1) < 0$, which happens with probability **exact $50\%$**. At any crossing point $(x_t, t)$, the network sees conflicting velocity targets and must predict their average $u_t(x) = \mathbb{E}[x_1 - x_0 \mid x_t = x]$. Because ODE paths cannot cross (Picard–Lindelöf), trajectories must swerve around one another. This causes both few-step Euler error and a nonzero irreducible training loss floor.

Liu et al. [[liu2023rectified]](../references.md#liu2023rectified) quantify **straightness** by

$$S(v) = \int_0^1 \mathbb{E}\big\|(x(1) - x(0)) - v(x(t), t)\big\|^2\,\mathrm{d}t.$$

When $S(v) = 0$, every trajectory moves at constant velocity along a straight line and a **single Euler step is exact**.

## Changing the coupling: OT-CFM and Reflow

Crucially, the proof of the Conditional Flow Matching theorem never assumed $x_0$ and $x_1$ are independent! Any valid coupling $\pi(x_0, x_1)$ with marginals $\mathcal{N}(0, \mathbf{I})$ and $p_{\text{data}}$ yields a valid flow transporting noise to data.

### Mini-batch optimal transport (OT-CFM)

Pairing $(x_0, x_1)$ to minimise expected squared distance $\mathbb{E}[\|x_1 - x_0\|^2]$ guarantees that **no two paths ever occupy the same point at the same time $t \in (0, 1)$**: if $(1 - t)a + tb = (1 - t)c + td$, then $(1 - t)(a - c) = -t(b - d)$, so swapping partners strictly lowers squared cost:

$$\|a - d\|^2 + \|c - b\|^2 - \|a - b\|^2 - \|c - d\|^2 = 2\langle a - c,\, b - d\rangle = -\frac{2t}{1 - t}\|b - d\|^2 < 0.$$

Solving full-dataset OT is intractable, so **OT-CFM** [[tong2024otcfm]](../references.md#tong2024otcfm), [[pooladian2023]](../references.md#pooladian2023) solves a small linear-assignment problem inside each mini-batch of size $B$. While approximate at high dimension and small $B$, it dramatically reduces crossings in low- and medium-dimensional settings.

### Reflow (Rectified Flow)

Liu, Gong, and Liu [[liu2023rectified]](../references.md#liu2023rectified) proposed straightening a flow using its *own* ODE trajectories:

1. Train a 1-rectified flow $v^{(1)}$ with independent coupling.
2. Draw many $x_0 \sim \mathcal{N}(0, \mathbf{I})$ and integrate the ODE accurately to obtain synthetic pairs $(x_0, x_1) = (x_0, \Phi^{(1)}(x_0))$.
3. Train a new flow $v^{(2)}$ (2-rectified flow) on those pairs.

Because $\Phi^{(1)}$ preserves the marginals, $v^{(2)}$ still maps $\mathcal{N}(0, \mathbf{I})$ to $p_{\text{data}}$, never increases convex transport cost, and dramatically straightens paths. Repeating once or twice suffices in practice; the trade-off is extra training cost and gradual error accumulation from the teacher's imperfections.

### Two-moons comparison

| Coupling | $K=1$ | $K=2$ | $K=4$ | $K=8$ | Straightness $S$ (0 = straight) |
|---|---|---|---|---|---|
| Independent (I-CFM) | $0.00$ | $0.16$ | $0.76$ | $0.92$ | $1.01$ |
| Mini-batch OT | $0.81$ | $0.90$ | $0.91$ | $0.93$ | $0.004$ |
| Reflow (2-rectified) | $0.91$ | $0.92$ | $0.92$ | $0.92$ | $< 10^{-3}$ |

With reflow, a **single Euler step** matches 8-step quality ($0.91$ vs. $0.92$).

![ODE trajectories and step-count quality on two-moons for independent coupling, mini-batch OT, and 2-rectified reflow](../figures/16-coupling-comparison.svg)

<Demo name="FlowReflow" title="Crossing pairs and reflow in 1D (live browser training)" :slide="43">
Train a 1D flow-matching network on crossing pairs in the browser, observe ~48% crossings and large 1-step error, then click Reflow to straighten paths to 0% crossings.
</Demo>

## Time sampling and resolution-dependent shifting

Where we place training effort and sampling steps along $t \in [0, 1]$ matters enormously:

- **Logit-normal time sampling** (SD3 [[esser2024sd3]](../references.md#esser2024sd3)): instead of $t \sim \mathcal{U}[0, 1]$, draw $t = \sigma(\xi)$ with $\xi \sim \mathcal{N}(m, s^2)$, concentrating training on intermediate noise levels where the hardest semantic decisions occur.
- **Resolution-dependent time shift:** at high resolution, neighbouring pixels are strongly correlated, so a given noise level corrupts global structure *less* than at low resolution. Shifting the noise schedule $\sigma = 1 - t$ via

  $$\sigma' = \frac{s\,\sigma}{1 + (s - 1)\,\sigma}, \qquad s > 1,$$

  concentrates sampling steps near the noisy end ($t \approx 0$) where global layout is decided. For example, Lumina-Image-2.0 uses $s = 6$ at $1024^2$, placing 18 of 30 steps in $t < 0.2$. (Note: shifting with $s > 1$ is specifically for high-resolution correlated data; on 2D toy distributions it hurts.)

![Effect of resolution-dependent time shift s=1, 3, 6 on a 30-step sampling grid](../figures/16-time-shift.svg)

## Distillation: 1–4 step generation

When even straight paths require 10–30 steps at megapixel resolution, **distillation** trains a student network to jump across many teacher ODE steps at once:

- **Progressive distillation** [[salimans2022prog]](../references.md#salimans2022prog): iteratively trains a student to match two teacher steps in one, halving step count each round down to 4 steps.
- **Consistency models (CM)** [[song2023cm]](../references.md#song2023cm): learn a direct endpoint map $f_\theta(x_t, t) \approx x_1$ satisfying the boundary condition $f_\theta(x, 1) = x$ and **self-consistency** along ODE trajectories:

  $$\mathcal{L}_{\text{CD}} = \mathbb{E}\,d\big(f_\theta(x_{t_n}, t_n),\; f_{\theta^-}(\hat{x}_{t_{n+1}}, t_{n+1})\big),$$

  where $\theta^-$ is an EMA copy of $\theta$. **Latent Consistency Models (LCM)** [[luo2023lcm]](../references.md#luo2023lcm) apply this inside latent diffusion with CFG baked in for 2–4 step synthesis.
- **Adversarial Diffusion Distillation (ADD / LADD)** [[sauer2024add]](../references.md#sauer2024add), [[sauer2024ladd]](../references.md#sauer2024ladd): pairs a score-distillation objective with a GAN discriminator (SDXL-Turbo, SD3-Turbo), curing few-step blurriness with adversarial sharpness — bringing the story full circle back to [Chapter 8](08-gan.md).
- **Distribution Matching Distillation (DMD)** [[yin2024dmd]](../references.md#yin2024dmd): trains a 1-step generator by minimising the KL divergence between noisy generated and real distributions via the difference of a frozen real score network and a continuously updated fake score network.
- **Shortcut Models** [[frans2025shortcut]](../references.md#frans2025shortcut): condition the velocity network on step size $h$, enforcing that one $2h$-step matches two consecutive $h$-steps, yielding one unified model usable at any step budget.
- **MeanFlow** [[geng2025meanflow]](../references.md#geng2025meanflow): learns the **average velocity** $u(x_t, t, r) = \frac{1}{r - t}\int_t^r v(x_s, s)\,\mathrm{d}s$ via its exact differential identity $u = v(x_t, t) + (r - t)\frac{\mathrm{d}}{\mathrm{d}t}u$, enabling principled single-step sampling $x_1 = x_0 + u(x_0, 0, 1)$.

## Summary

- Crossing random $(x_0, x_1)$ pairs force marginal ODE trajectories to curve; reducing crossings via mini-batch OT or reflow straightens trajectories so 1–2 Euler steps approach multi-step quality.
- Logit-normal training schedules and resolution-dependent time shifting ($s > 1$) focus compute on the critical noise regime.
- Distillation (progressive, consistency, adversarial, DMD, Shortcut Models, MeanFlow) compresses multi-step flows into 1–4 steps.

## Exercises

**Exercise 16.1.** (a) Using the triangle inequality, prove that if two segments $[a, b]$ and $[c, d]$ intersect at a point $o$, swapping endpoints strictly reduces total Euclidean distance $\|a - b\| + \|c - d\|$ (unless collinear). (b) Verify the algebra showing that same-time intersection $(1 - t)a + tb = (1 - t)c + td$ ($0 < t < 1$) guarantees swapping reduces squared cost $\|a - b\|^2 + \|c - d\|^2$.

<details>
<summary>Solution</summary>

(a) Since $o$ lies on both segments, $\|a - b\| = \|a - o\| + \|o - b\|$ and $\|c - d\| = \|c - o\| + \|o - d\|$. By the triangle inequality, $\|a - d\| \le \|a - o\| + \|o - d\|$ and $\|c - b\| \le \|c - o\| + \|o - b\|$; adding gives $\|a - d\| + \|c - b\| \le \|a - b\| + \|c - d\|$ (strict unless collinear).

(b) Expanding $\|a - d\|^2 + \|c - b\|^2 - \|a - b\|^2 - \|c - d\|^2$ cancels all squared norms and leaves $2\langle a, b\rangle + 2\langle c, d\rangle - 2\langle a, d\rangle - 2\langle c, b\rangle = 2\langle a - c,\, b - d\rangle$. Substituting $a - c = -\frac{t}{1 - t}(b - d)$ gives $-\frac{2t}{1 - t}\|b - d\|^2 < 0$.

</details>

**Exercise 16.2.** In 1D with $p_0 = p_1 = \mathcal{N}(0, 1)$, what is the non-crossing (monotone) coupling, and what velocity field does reflow learn?

<details>
<summary>Solution</summary>

The monotone coupling is $x_1 = x_0$. Even under independent coupling, the marginal ODE maps every point back to itself (Exercise 15.3), so reflow pairs are $(x_0, x_0)$ and the 2-rectified velocity field is identically $v(x, t) \equiv 0$, completely eliminating the inward–outward detour.

</details>

**Exercise 16.3.** For time shift $\sigma' = \frac{s\sigma}{1 + (s - 1)\sigma}$ with $s = 6$, compute $\sigma'$ at $\sigma = 0.5$ and $\sigma = 0.1$. How many of 30 uniform steps ($\sigma_k = 1 - k/30$, $k = 0, \dots, 29$) land in $\sigma' > 0.8$?

<details>
<summary>Solution</summary>

- $\sigma = 0.5 \implies \sigma' = 3 / 3.5 \approx 0.857$.
- $\sigma = 0.1 \implies \sigma' = 0.6 / 1.5 = 0.400$.
- $\sigma' > 0.8 \iff 6\sigma > 0.8 + 4\sigma \iff \sigma > 0.4 \iff 1 - k/30 > 0.4 \iff k < 18$: **18 out of 30 steps** sit in the top $20\%$ noise band.

</details>
