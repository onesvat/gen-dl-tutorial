# 6. Differential Equations: ODEs and SDEs

In diffusion and flow-matching models, generation is a continuous-time trajectory: starting from pure Gaussian noise, we integrate forward (or backward) in small steps until we arrive at data. This chapter builds the four mathematical tools behind that trajectory: **ordinary differential equations (ODEs)** and their numerical solvers, the **continuity equation** describing how a velocity field transports a probability density, **Brownian motion** and **stochastic differential equations (SDEs)**, and finally the **probability flow ODE** — a deterministic ODE sharing the exact marginal distributions of an SDE [[song2021sde]](../references.md#song2021sde), [[lipman2024guide]](../references.md#lipman2024guide). That final result is the bridge uniting diffusion models and flow matching.

## Ordinary differential equations

A **vector field** $f : \mathbb{R}^d \times [0, T] \to \mathbb{R}^d$ assigns a velocity to every point in space and time. It defines an **ordinary differential equation (ODE)**:

$$\frac{\mathrm{d}x(t)}{\mathrm{d}t} = f\big(x(t), t\big), \qquad x(0) = x_0.$$

A solution $x(t)$ is a trajectory starting at $x_0$ and moving at every instant along the local velocity — like a leaf carried by a flowing river.

**Theorem (Picard–Lindelöf).** *If $f(x, t)$ is continuous in $t$ and Lipschitz continuous in $x$ ($\|f(x, t) - f(y, t)\| \le L\|x - y\|$), then the initial-value problem above has a unique solution for every initial point $x_0$.*

Two consequences of this theorem recur throughout generative modelling:

1. **Trajectories never cross.** If two trajectories met at the same point at the same time $t$, uniqueness would force them to coincide for all past and future times. In [Chapter 16](16-straight-paths.md), this explains why flow-matching trajectories must bend around crossing noise–data pairs.
2. **The flow map is invertible.** Defining $\phi_t(x_0) = x(t)$, running the ODE backward in time recovers $x_0 = \phi_t^{-1}(x(t))$. If a generative ODE maps noise to an image, reversing it maps the image back to its corresponding noise vector (used for image editing and inversion in [Chapter 21](21-editing-control.md)).

## Numerical integration

Closed-form solutions almost never exist when $f$ is a neural network [[chen2018node]](../references.md#chen2018node), so we approximate $x(t)$ in discrete steps of size $h$.

### Euler's method

The simplest scheme holds the velocity constant over each step:

$$x_{k+1} = x_k + h\,f(x_k, t_k), \qquad t_{k+1} = t_k + h.$$

By Taylor's theorem, $x(t + h) = x(t) + h\,x'(t) + \frac{h^2}{2}x''(t) + O(h^3)$, so each step commits a local error of $O(h^2)$. Accumulating over $T / h$ steps produces a global error of $O(h)$: Euler's method is **first-order**.

### Heun's method

**Heun's method** takes a trial Euler step and then averages the velocities at the two endpoints:

$$\tilde{x} = x_k + h\,f(x_k, t_k), \qquad x_{k+1} = x_k + \frac{h}{2}\big(f(x_k, t_k) + f(\tilde{x}, t_{k+1})\big).$$

Heun's method is **second-order** (global error $O(h^2)$), at the price of two evaluations of $f$ per step. Higher-order Runge–Kutta solvers follow the same principle.

**Worked example.** Solve $\mathrm{d}x/\mathrm{d}t = -x$ with $x(0) = 1$. The exact value at $t = 1$ is $x(1) = e^{-1} \approx 0.3679$. Each Euler step multiplies by $(1 - h)$:

| Step size $h$ | $0.5$ | $0.25$ | $0.1$ | $0.05$ |
|---|---|---|---|---|
| Euler $x(1)$ | $0.2500$ | $0.3164$ | $0.3487$ | $0.3585$ |
| Euler error | $0.1179$ | $0.0515$ | $0.0192$ | $0.0094$ |
| Heun error | $0.0228$ | $0.0047$ | $0.00066$ | $0.00016$ |

Halving $h$ roughly halves the Euler error and quarters the Heun error.

![Euler and Heun numerical integration of dx/dt = -x compared with the exact exponential decay](../figures/06-euler-heun.svg)

> **Key intuition:** Euler's truncation error comes entirely from trajectory curvature ($x''$). If a trajectory is a **straight line** (constant velocity along the path), then $x'' = 0$ and Euler is **exact even in a single step**. The entire goal of flow matching ([Chapter 15](15-flow-matching.md)) and reflow ([Chapter 16](16-straight-paths.md)) is to make generative trajectories as straight as possible so that only a handful of Euler steps are needed.

In generative models, each evaluation of $f$ is one forward pass of a large neural network and dominates runtime. Samplers are therefore compared by their **number of function evaluations (NFE)**.

## Continuity equation: how a vector field transports a density

Now suppose the starting point is random: $x_0 \sim p_0$. As every particle moves according to $\dot{x} = v(x, t)$, how does the probability density $p_t(x)$ evolve?

In one dimension, the probability mass inside $[a, b]$ is $\int_a^b p_t(x)\,\mathrm{d}x$. Its rate of change equals the flux entering at $a$ minus the flux leaving at $b$, where flux is density times velocity $p_t v$:

$$\frac{\mathrm{d}}{\mathrm{d}t}\int_a^b p_t(x)\,\mathrm{d}x = p_t(a)v(a, t) - p_t(b)v(b, t) = -\int_a^b \frac{\partial}{\partial x}\big(p_t(x)\,v(x, t)\big)\,\mathrm{d}x.$$

Because this holds for every interval $[a, b]$, the integrands must be equal. In $d$ dimensions, the derivative becomes the divergence $\nabla \cdot$, yielding the **continuity equation**:

$$\frac{\partial p_t(x)}{\partial t} + \nabla \cdot \big(p_t(x)\,v(x, t)\big) = 0.$$

Probability mass is neither created nor destroyed; it only flows. This is the continuous-time counterpart of the change-of-variables formula from [Chapter 2](02-probability.md). Given $p_0$ and a velocity field $v$, the continuity equation determines the entire probability path $\{p_t\}_{t \in [0, 1]}$.

**Worked example.** Let $v(x) = -x$ and $p_0 = \mathcal{N}(0, 1)$. Every particle contracts toward the origin as $x(t) = x_0 e^{-t}$, so $p_t = \mathcal{N}(0, e^{-2t})$. Exercise 6.3 verifies directly that this $p_t$ satisfies the continuity equation.

Flow matching ([Chapter 15](15-flow-matching.md)) poses the inverse problem: given noise $p_0$ and data $p_1$, find a velocity field $v$ that transports $p_0$ to $p_1$.

## Brownian motion

To introduce randomness continuously in time, we define **Brownian motion** (the **Wiener process**) $W_t$ by four axioms:

1. $W_0 = 0$;
2. **Independent increments:** changes over disjoint time intervals are independent;
3. **Gaussian increments:** $W_t - W_s \sim \mathcal{N}\big(0,\,(t - s)\mathbf{I}\big)$ for $t > s$;
4. **Continuous paths:** $t \mapsto W_t$ is continuous almost surely.

Over an infinitesimal step $h$, a Brownian increment has standard deviation $\sqrt{h}$, not $h$. Because $\Delta W / \Delta t \sim 1/\sqrt{\Delta t} \to \infty$, Brownian paths are nowhere differentiable. For practical work, the single rule to remember is that $\mathrm{d}W_t$ behaves as a zero-mean Gaussian with variance $\mathrm{d}t\,\mathbf{I}$.

![Six Brownian motion sample paths with dashed +/- 2 sqrt(t) standard deviation envelopes](../figures/06-brownian.svg)

## Stochastic differential equations

Adding Brownian noise to an ODE gives a **stochastic differential equation (SDE)**:

$$\mathrm{d}x = f(x, t)\,\mathrm{d}t + g(t)\,\mathrm{d}W_t,$$

where $f$ is the **drift** and $g$ is the **diffusion coefficient**. The stochastic analogue of Euler's method is the **Euler–Maruyama** scheme:

$$x_{k+1} = x_k + h\,f(x_k, t_k) + g(t_k)\sqrt{h}\,\xi_k, \qquad \xi_k \sim \mathcal{N}(0, \mathbf{I}).$$

Notice the factor $\sqrt{h}$ multiplying the noise.

### The Ornstein–Uhlenbeck process

The most important SDE in generative modelling is the **Ornstein–Uhlenbeck (OU) process**:

$$\mathrm{d}x = -\frac{1}{2}\beta\,x\,\mathrm{d}t + \sqrt{\beta}\,\mathrm{d}W_t.$$

The drift pulls points toward the origin while the diffusion spreads them out. Setting $\beta = 1$ for simplicity, one Euler–Maruyama step gives $x_{k+1} = (1 - \frac{h}{2})x_k + \sqrt{h}\,\xi_k$, whose variance satisfies

$$v_{k+1} = \left(1 - \frac{h}{2}\right)^2 v_k + h = (1 - h)v_k + h + O(h^2).$$

Taking $h \to 0$ yields $\mathrm{d}v / \mathrm{d}t = 1 - v$, with exact solution

$$v(t) = 1 + (v_0 - 1)\,e^{-t}.$$

Regardless of the initial distribution, the mean decays as $m_0 e^{-t/2} \to 0$, the variance converges to $1$, and the distribution approaches $\mathcal{N}(0, 1)$. Running *any* data distribution forward under this SDE turns it into standard Gaussian noise — this is the continuous-time limit of the DDPM forward process ([Chapter 10](10-ddpm.md)).

## Fokker–Planck equation and the probability flow ODE

The density $p_t(x)$ of an SDE satisfies the **Fokker–Planck equation** [[feller1949]](../references.md#feller1949):

$$\frac{\partial p_t}{\partial t} = -\nabla \cdot (f\,p_t) + \frac{g(t)^2}{2}\,\Delta p_t,$$

where $\Delta = \nabla \cdot \nabla$ is the Laplacian. The first term is drift transport (as in the continuity equation); the second is isotropic diffusion smoothing out peaks and filling valleys.

Now comes the central identity of continuous-time diffusion. Rewrite the diffusion term as a divergence using $\nabla p_t = p_t \nabla \log p_t$:

$$\frac{g^2}{2}\Delta p_t = \nabla \cdot \left(\frac{g^2}{2}\nabla p_t\right) = \nabla \cdot \left(p_t\,\frac{g^2}{2}\nabla \log p_t\right).$$

Substituting into the Fokker–Planck equation yields

$$\frac{\partial p_t}{\partial t} = -\nabla \cdot \left(p_t\,\left[f - \frac{g(t)^2}{2}\nabla_x \log p_t\right]\right).$$

This is a **continuity equation** with velocity field $v(x, t) = f(x, t) - \frac{g(t)^2}{2}\nabla_x \log p_t(x)$!

**Theorem (Probability flow ODE [[song2021sde]](../references.md#song2021sde)).** *If $\{p_t\}$ are the marginal densities of the SDE $\mathrm{d}x = f(x, t)\,\mathrm{d}t + g(t)\,\mathrm{d}W_t$ starting from $x(0) \sim p_0$, then the deterministic ODE*

$$\frac{\mathrm{d}x}{\mathrm{d}t} = f(x, t) - \frac{g(t)^2}{2}\,\nabla_x \log p_t(x)$$

*starting from $x(0) \sim p_0$ produces the **exact same marginal densities** $p_t$ at every time $t$.*

Individual trajectories look completely different — SDE paths are jagged and random, whereas ODE paths are smooth, deterministic, and non-crossing — yet their cross-sectional distributions match identically at every instant. The term $\nabla_x \log p_t(x)$ is the **score function**; in [Chapter 11](11-score-sde.md) we will pair this theorem with Anderson's reverse-time SDE [[anderson1982]](../references.md#anderson1982) to derive both stochastic diffusion samplers and deterministic ODE samplers such as DDIM.

![Ornstein-Uhlenbeck process from a bimodal distribution: stochastic SDE paths (left) vs deterministic non-crossing probability flow ODE paths (right)](../figures/06-ou-sde-vs-ode.svg)

## Summary

- A Lipschitz vector field defines a unique ODE flow whose trajectories never cross and are invertible in time.
- Euler's method is first-order ($O(h)$) and Heun's method is second-order ($O(h^2)$); along straight trajectories, Euler is exact in a single step.
- The continuity equation $\partial_t p_t + \nabla \cdot (p_t v) = 0$ governs how a velocity field transports probability mass.
- Brownian increments scale as $\sqrt{\mathrm{d}t}$; the Ornstein–Uhlenbeck SDE drives any initial distribution toward $\mathcal{N}(0, \mathbf{I})$.
- Every SDE has a deterministic probability flow ODE with velocity $f - \frac{g^2}{2}\nabla_x \log p_t$ that shares the exact same marginal distributions $p_t$.

## Exercises

**Exercise 6.1.** Suppose the velocity depends only on time: $f(x, t) = c(t)$. Show that the Euler approximation error equals the error of the left-endpoint Riemann sum for $\int_0^T c(t)\,\mathrm{d}t$. What happens if $c$ is constant?

<details>
<summary>Solution</summary>

Iterating $x_{k+1} = x_k + h\,c(t_k)$ gives $x_K = x_0 + h\sum_{k=0}^{K-1} c(t_k)$, which is the left-endpoint Riemann sum of $\int_0^T c(t)\,\mathrm{d}t$, whereas the exact solution is $x(T) = x_0 + \int_0^T c(t)\,\mathrm{d}t$. When $c$ is constant, the sum equals the integral identically and Euler is exact for any step size $h$.

</details>

**Exercise 6.2.** For $\mathrm{d}x / \mathrm{d}t = -x$, show that one Heun step gives $x_{k+1} = (1 - h + \frac{h^2}{2}) x_k$, and compare with the Taylor series of $e^{-h}$.

<details>
<summary>Solution</summary>

With $f(x) = -x$: $k_1 = -x_k$, $\tilde{x} = (1 - h)x_k$, $k_2 = -(1 - h)x_k$, so

$$x_{k+1} = x_k + \frac{h}{2}\big(-x_k - (1 - h)x_k\big) = \left(1 - h + \frac{h^2}{2}\right) x_k.$$

Since $e^{-h} = 1 - h + \frac{h^2}{2} - \frac{h^3}{6} + \dots$, each step matches through $h^2$ (local error $O(h^3)$, global error $O(h^2)$).

</details>

**Exercise 6.3.** Verify by direct differentiation that $p_t(x) = \mathcal{N}(x; 0, e^{-2t})$ satisfies the continuity equation for $v(x) = -x$.

<details>
<summary>Solution</summary>

Set $s = e^{-t}$, so $\log p_t(x) = -\frac{1}{2}\log(2\pi) - \log s - \frac{x^2}{2s^2}$. Since $\frac{\mathrm{d}}{\mathrm{d}t}\log s = -1$ and $\frac{\mathrm{d}}{\mathrm{d}t}(s^{-2}) = 2s^{-2}$,

$$\frac{\partial p_t}{\partial t} = p_t \frac{\partial \log p_t}{\partial t} = p_t\left(1 - \frac{x^2}{s^2}\right).$$

On the right-hand side,

$$-\frac{\partial}{\partial x}\big(p_t \cdot (-x)\big) = p_t + x\,\frac{\partial p_t}{\partial x} = p_t - \frac{x^2}{s^2}\,p_t.$$

Both sides are identical.

</details>

**Exercise 6.4.** For the general Ornstein–Uhlenbeck SDE $\mathrm{d}x = -\frac{1}{2}\beta x\,\mathrm{d}t + \sqrt{\beta}\,\mathrm{d}W_t$, show that the variance evolves as $v(t) = 1 + (v_0 - 1)e^{-\beta t}$.

<details>
<summary>Solution</summary>

One Euler–Maruyama step gives $x_{k+1} = (1 - \frac{\beta h}{2})x_k + \sqrt{\beta h}\,\xi_k$, so

$$v_{k+1} = \left(1 - \frac{\beta h}{2}\right)^2 v_k + \beta h = v_k - \beta h\,v_k + \beta h + O(h^2).$$

Taking $h \to 0$ yields $\dot{v} = \beta(1 - v)$, whose solution with initial condition $v(0) = v_0$ is $v(t) = 1 + (v_0 - 1)e^{-\beta t}$.

</details>

**Exercise 6.5.** In the OU process ($\beta = 1$) with $p_0 = \mathcal{N}(0, s_0^2)$, find $p_t$, write the score $\nabla_x \log p_t(x)$, and show that the probability flow ODE velocity is linear in $x$. What happens when $s_0 = 1$?

<details>
<summary>Solution</summary>

The mean stays $0$ and $p_t = \mathcal{N}(0, s_t^2)$ with $s_t^2 = 1 + (s_0^2 - 1)e^{-t}$. The score is $-x / s_t^2$, so the probability flow ODE velocity is

$$v(x, t) = -\frac{x}{2} - \frac{1}{2}\left(-\frac{x}{s_t^2}\right) = \frac{x}{2}\left(\frac{1}{s_t^2} - 1\right),$$

which is linear in $x$ (uniform radial scaling). When $s_0 = 1$, we have $s_t = 1$ and $v(x, t) \equiv 0$: the distribution is already stationary, so under the ODE *no particle moves at all*, whereas under the SDE every particle diffuses continuously while keeping the distribution invariant.

</details>
