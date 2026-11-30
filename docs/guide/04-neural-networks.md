# 4. Neural Networks and Optimisation

Every generative model in this guide delegates the heavy lifting to one or more neural networks — a GAN's generator and discriminator, a VAE's encoder and decoder, a diffusion noise predictor, or a flow-matching velocity field. This chapter reviews how neural networks are parameterised, how backpropagation computes all gradients efficiently, and which optimisation and architectural stabilisers (Adam, EMA, normalisation, residual connections) make deep training work in practice [[goodfellow2016]](../references.md#goodfellow2016), [[prince2023]](../references.md#prince2023).

## Empirical risk minimisation

Given pairs $\{(x^{(i)}, y^{(i)})\}_{i=1}^n$ and a parametric family $f_\theta$, **learning** minimises the **empirical risk**:

$$\mathcal{L}(\theta) = \frac{1}{n}\sum_{i=1}^n \ell\big(f_\theta(x^{(i)}),\, y^{(i)}\big),$$

where $\ell$ is a loss function (such as MSE or cross-entropy). Although generative models begin with unlabelled data $\{x^{(i)}\}$, both diffusion and flow matching ingeniously convert density modelling into supervised regression of this exact form: the input is a corrupted sample, and the target is the added noise or instantaneous velocity.

## Gradient descent, SGD, momentum and Adam

Because $\nabla_\theta \mathcal{L}(\theta)$ points in the direction of steepest ascent, **gradient descent (GD)** steps in the opposite direction with learning rate $\eta > 0$:

$$\theta_{k+1} = \theta_k - \eta\,\nabla_\theta \mathcal{L}(\theta_k).$$

**Worked example.** Consider $\mathcal{L}(\theta) = (\theta - 3)^2$ starting at $\theta_0 = 0$. Since $\mathcal{L}'(\theta) = 2(\theta - 3)$, we get $\theta_{k+1} - 3 = (1 - 2\eta)(\theta_k - 3)$:

- $\eta = 0.1$: error contracts by $0.8$ per step ($\theta = 0, 0.6, 1.08, 1.464, \dots$; after 20 steps $\theta \approx 2.97$).
- $\eta = 0.5$: $1 - 2\eta = 0$, exact solution in one step.
- $\eta = 1.0$: $1 - 2\eta = -1$, oscillating endlessly between $0$ and $6$.
- $\eta > 1.0$: diverges.

The stability threshold depends on curvature: $\eta < 2/\mathcal{L}''$. In high dimensions, ill-conditioned valleys (steep along one direction, flat along another) force a tiny $\eta$ for stability in the steep direction, making progress along the flat direction agonisingly slow.

### Stochastic gradient descent (SGD)

Evaluating the full dataset gradient at every step is prohibitive. Instead, **SGD** samples a random **mini-batch** $B$ (e.g., 256 examples) and computes an unbiased Monte Carlo gradient estimate $\frac{1}{|B|}\sum_{i \in B} \nabla_\theta \ell(f_\theta(x^{(i)}), y^{(i)})$. One full pass over the training set is an **epoch**.

### Momentum and Adam

**Momentum** accumulates a decaying velocity $v_{k+1} = \beta v_k + \nabla\mathcal{L}(\theta_k)$, $\theta_{k+1} = \theta_k - \eta v_{k+1}$, cancelling zigzags across steep valley walls while accelerating along the valley floor.

![Gradient descent vs momentum on an ill-conditioned quadratic valley](../figures/04-optimizer.svg)

**Adam** combines momentum with per-parameter adaptive step scaling using the moving average of squared gradients $g_k^2$:

$$\begin{aligned}
m_k &= \beta_1 m_{k-1} + (1 - \beta_1)\,g_k, & v_k &= \beta_2 v_{k-1} + (1 - \beta_2)\,g_k^2, \\
\hat{m}_k &= \frac{m_k}{1 - \beta_1^k}, & \hat{v}_k &= \frac{v_k}{1 - \beta_2^k}, \\
\theta_k &= \theta_{k-1} - \eta\,\frac{\hat{m}_k}{\sqrt{\hat{v}_k} + \epsilon},
\end{aligned}$$

with typical defaults $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$. The denominators $1 - \beta^k$ correct the zero-initialisation bias of $m_0 = v_0 = 0$. Because every parameter moves by roughly $\eta$, layers with vastly different gradient magnitudes train smoothly together.

### Learning-rate schedules and EMA

Large models typically warm up $\eta$ linearly over the first few hundred steps [[goyal2017]](../references.md#goyal2017) and then decay it along a cosine curve. Generative models add one more crucial ingredient: an **exponential moving average (EMA)** of the parameters maintained alongside training,

$$\theta_{\mathrm{EMA}} \leftarrow \lambda\,\theta_{\mathrm{EMA}} + (1 - \lambda)\,\theta, \qquad \lambda \approx 0.999 \text{ to } 0.9999.$$

At sampling time, $\theta_{\mathrm{EMA}}$ replaces the raw weights $\theta$, smoothing away SGD noise and substantially improving diffusion and flow sample quality. Notice that the precomputed 2D DDPM and flow-matching weights in this repository (`precompute/ddpm_2d.py` and `precompute/fm_2d.py`) export EMA weights with $\lambda = 0.999$.

## Multilayer perceptrons and activations

Composing linear maps yields only another linear map: $W_2(W_1 x + b_1) + b_2 = (W_2 W_1)x + (W_2 b_1 + b_2)$. Inserting a nonlinear **activation function** $\phi$ between layers creates a **multilayer perceptron (MLP)**:

$$h_1 = \phi(W_1 x + b_1), \quad h_2 = \phi(W_2 h_1 + b_2), \quad \dots, \quad f_\theta(x) = W_L h_{L-1} + b_L.$$

Common activations:

- **ReLU** $\max(0, x)$: simple and fast, zero gradient on the negative half-line.
- **SiLU** (Swish) $x\,\sigma(x)$: smooth variant of ReLU; standard in diffusion U-Nets and used in this repository's browser MLPs (`slides/lib/nn.ts`).
- **GELU** $x\,\Phi(x)$: closely resembles SiLU; standard in Transformers.
- **tanh** and **sigmoid** $\sigma(x) = 1/(1 + e^{-x})$: used when bounded outputs (probabilities or $[-1, 1]$ pixels) are required.

![Common neural network activation functions: ReLU, SiLU, GELU, tanh, sigmoid](../figures/04-activations.svg)

By the **universal approximation theorems**, even a single sufficiently wide hidden layer can approximate any continuous function on a compact set to arbitrary accuracy [[cybenko1989]](../references.md#cybenko1989), [[hornik1991]](../references.md#hornik1991). In practice, deeper networks represent complex functions with exponentially fewer parameters than shallow ones.

## Backpropagation by hand

**Backpropagation** (reverse-mode automatic differentiation) applies the chain rule backwards through the computation graph, obtaining *every* parameter gradient in roughly twice the cost of a single forward pass.

### Worked example

Consider a tiny ReLU network with two inputs, two hidden units, one output, and no biases:

$$z = W_1 x, \quad h = \mathrm{ReLU}(z), \quad \hat{y} = w_2^\top h, \quad \mathcal{L} = \tfrac{1}{2}(\hat{y} - y)^2,$$

with $x = (1, 2)^\top$, $W_1 = \begin{pmatrix} 0.5 & -0.3 \\ 0.2 & 0.4 \end{pmatrix}$, $w_2 = (1, -1)^\top$, and target $y = 0.5$.

**Forward pass:**

$$z = \begin{pmatrix} 0.5 - 0.6 \\ 0.2 + 0.8 \end{pmatrix} = \begin{pmatrix} -0.1 \\ 1.0 \end{pmatrix}, \quad h = \begin{pmatrix} 0 \\ 1.0 \end{pmatrix}, \quad \hat{y} = 1\cdot 0 + (-1)\cdot 1 = -1, \quad \mathcal{L} = \tfrac{1}{2}(-1 - 0.5)^2 = 1.125.$$

**Backward pass** (propagating $\partial\mathcal{L}/\partial(\cdot)$ from right to left):

$$\begin{aligned}
\frac{\partial\mathcal{L}}{\partial\hat{y}} &= \hat{y} - y = -1.5, \\
\frac{\partial\mathcal{L}}{\partial w_2} &= \frac{\partial\mathcal{L}}{\partial\hat{y}}\,h = \begin{pmatrix} 0 \\ -1.5 \end{pmatrix}, & \frac{\partial\mathcal{L}}{\partial h} &= \frac{\partial\mathcal{L}}{\partial\hat{y}}\,w_2 = \begin{pmatrix} -1.5 \\ 1.5 \end{pmatrix}, \\
\frac{\partial\mathcal{L}}{\partial z} &= \frac{\partial\mathcal{L}}{\partial h} \odot \mathbb{1}[z > 0] = \begin{pmatrix} 0 \\ 1.5 \end{pmatrix}, & \frac{\partial\mathcal{L}}{\partial W_1} &= \frac{\partial\mathcal{L}}{\partial z}\,x^\top = \begin{pmatrix} 0 & 0 \\ 1.5 & 3.0 \end{pmatrix}.
\end{aligned}$$

Because the first hidden unit was negative ($z_1 = -0.1$), ReLU zeroed its gradient — row 1 of $W_1$ receives no learning signal on this example. Smooth activations like SiLU avoid permanently "dead" units. Each backward step multiplies an upstream gradient vector by a local Jacobian (**vector–Jacobian product**), never materialising full Jacobian matrices.

## Making deep networks trainable

Three architectural mechanisms allow hundred-layer networks to train without vanishing or exploding signals:

1. **Variance-preserving initialisation (He initialisation).** For $z = Wh$ with zero-mean weights of variance $s^2$, ReLU zeroes half the variance, so maintaining $\mathrm{Var}[z_j] = \mathrm{Var}[z_{\text{prev}}]$ requires $s^2 = 2 / n_{\text{in}}$.
2. **Normalisation.** **LayerNorm** rescales each activation vector $h \in \mathbb{R}^d$ to zero mean and unit variance before applying learnable scale $\gamma$ and shift $\beta$:

   $$\mathrm{LN}(h) = \gamma \odot \frac{h - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta, \qquad \mu = \frac{1}{d}\sum_{j=1}^d h_j,\quad \sigma^2 = \frac{1}{d}\sum_{j=1}^d (h_j - \mu)^2.$$

   Transformers use LayerNorm (or RMSNorm); diffusion U-Nets use **GroupNorm** (normalising subsets of channels per image, independent of batch size). In [Chapter 14](14-dit.md), DiT's **adaLN-Zero** turns $\gamma$ and $\beta$ into functions of the timestep and class conditioning.
3. **Residual connections.** Writing $h_{\ell+1} = h_\ell + F_\ell(h_\ell)$ gives gradients an unobstructed highway $\partial h_{\ell+1}/\partial h_\ell = \mathbf{I} + \partial F_\ell / \partial h_\ell$, preventing gradient decay and allowing unneeded blocks to learn $F_\ell \approx 0$.

## Minimal PyTorch training loop

Every training script in `precompute/` is an elaboration of this five-line loop:

```python
import torch, torch.nn as nn

net = nn.Sequential(
    nn.Linear(2, 64), nn.SiLU(),
    nn.Linear(64, 64), nn.SiLU(),
    nn.Linear(64, 1),
)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)

for step in range(2000):
    x, y = sample_batch(256)
    logits = net(x).squeeze(-1)
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
    opt.zero_grad()
    loss.backward()
    opt.step()
```

Notice the use of `binary_cross_entropy_with_logits`, which fuses sigmoid and logarithm into a single numerically stable log-sum-exp operation. The in-browser ML engine `slides/lib/nn.ts` implements this same MLP + manual backprop + Adam loop in dependency-free TypeScript (see [Machine learning in the browser](../repository/browser-ml.md)).

## Summary

- Training minimises empirical risk via mini-batch SGD, stabilised by momentum, Adam's adaptive scaling, warmup/cosine schedules, and EMA weights.
- Nonlinear activations give MLPs universal approximation power; backpropagation computes all gradients via reverse-mode vector–Jacobian products.
- Proper initialisation, normalisation (LayerNorm/GroupNorm), and residual connections keep signals and gradients healthy across deep stacks.

## Exercises

**Exercise 4.1.** Find the convergent learning-rate interval for gradient descent on $\mathcal{L}(\theta) = \frac{1}{2}a\theta^2$. For $\mathcal{L}(\theta_1, \theta_2) = \frac{1}{2}(\theta_1^2 + 25\theta_2^2)$, what is the largest stable $\eta$, and by what factor does $\theta_1$ shrink per step at that $\eta$?

<details>
<summary>Solution</summary>

$\theta_{k+1} = (1 - \eta a)\theta_k$ converges iff $|1 - \eta a| < 1 \iff 0 < \eta < 2/a$. In 2D both coordinates must converge: $\eta < 2$ and $\eta < 2/25 = 0.08$, so $\eta < 0.08$. Just below that limit, $\theta_1$ shrinks by only $1 - 0.08 = 0.92$ per step — the steep direction ($a = 25$) throttles progress along the flat direction ($a = 1$).

</details>

**Exercise 4.2.** Recompute $\partial\mathcal{L}/\partial W_1$ in the hand-backpropagation example if ReLU is replaced by the identity activation $h = z$.

<details>
<summary>Solution</summary>

$h = z = (-0.1, 1.0)^\top$, $\hat{y} = -0.1 - 1.0 = -1.1$, $\partial\mathcal{L}/\partial\hat{y} = -1.6$, $\partial\mathcal{L}/\partial z = -1.6\,w_2 = (-1.6, 1.6)^\top$, so

$$\frac{\partial\mathcal{L}}{\partial W_1} = \begin{pmatrix} -1.6 \\ 1.6 \end{pmatrix}\begin{pmatrix} 1 & 2 \end{pmatrix} = \begin{pmatrix} -1.6 & -3.2 \\ 1.6 & 3.2 \end{pmatrix}.$$

Both rows now receive gradients, but the network collapses to a linear model.

</details>

**Exercise 4.3.** Prove $\sigma'(x) = \sigma(x)(1 - \sigma(x))$ for the sigmoid function and find its maximum. In a 10-layer sigmoid network (ignoring weights), by at least what factor does a gradient shrink on its way to layer 1?

<details>
<summary>Solution</summary>

$\sigma'(x) = e^{-x}(1 + e^{-x})^{-2} = \sigma(x)(1 - \sigma(x))$, maximised at $\sigma = 1/2$ ($x = 0$) with value $1/4$. Across 10 layers the gradient shrinks by at least $4^{-10} \approx 9.5 \times 10^{-7}$ — the classic vanishing-gradient problem.

</details>

**Exercise 4.4.** Show that on Adam's very first step ($k = 1$), bias correction makes the update magnitude approximately $\eta$ regardless of the scale of $g_1$. What would happen without bias correction?

<details>
<summary>Solution</summary>

At $k = 1$, $m_1 = (1 - \beta_1)g_1 \implies \hat{m}_1 = g_1$ and $v_1 = (1 - \beta_2)g_1^2 \implies \hat{v}_1 = g_1^2$, so the update is $\eta\,g_1/(|g_1| + \epsilon) \approx \eta\,\mathrm{sign}(g_1)$. Without bias correction, $m_1/\sqrt{v_1} = \frac{1-\beta_1}{\sqrt{1-\beta_2}}\mathrm{sign}(g_1) = \frac{0.1}{\sqrt{0.001}}\mathrm{sign}(g_1) \approx 3.16\,\mathrm{sign}(g_1)$ — over three times larger than intended.

</details>

**Exercise 4.5.** Verify that LayerNorm with $\gamma = 1, \beta = 0$ produces output with mean $0$ and variance $\approx 1$. Why is $\epsilon > 0$ necessary?

<details>
<summary>Solution</summary>

With $\hat{h}_j = (h_j - \mu)/\sqrt{\sigma^2 + \epsilon}$, $\frac{1}{d}\sum_j \hat{h}_j = 0$ and $\frac{1}{d}\sum_j \hat{h}_j^2 = \sigma^2 / (\sigma^2 + \epsilon) \approx 1$. If every entry of $h$ is identical, $\sigma^2 = 0$; $\epsilon$ prevents division by zero and yields the zero vector.

</details>
