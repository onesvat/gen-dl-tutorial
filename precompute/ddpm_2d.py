"""Train the 2D DDPM ε-networks and export them for the browser demos.

DdpmSampler: one unconditional ε_θ(x_t, t) per toy dataset.
CfgDemo:     a class-conditional ε_θ(x_t, t, c) on three overlapping Gaussian classes;
             15% of labels are dropped to ∅ during training, so the same network is
             both conditional and unconditional (classifier-free guidance).

Network input: [x, y, emb(t)] (+ class one-hot for CFG, ∅ = zero vector).
emb(t): t_n = t/T, f_k = exp(linspace(0, ln 200, 8)), [sin(f t_n), cos(f t_n)].
The browser side (slides/lib/ddpm.ts) reproduces this definition exactly.

Outputs: slides/public/assets/ddpm/{<dataset>.json, cfg.json}  (MLP.fromJSON format)
         precompute/ddpm_2d_report.json  (sliced Wasserstein-1 per sampler/step count)
Usage:   uv run python ddpm_2d.py
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "slides" / "public" / "assets" / "ddpm"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T = 1000
HIDDEN, LAYERS = 64, 3
NFREQ = 8

# --- noise schedule (same as 'linear' in slides/lib/schedules.ts) ---
betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
ab = torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1 - betas, 0)])  # ab[t], t=0..T


def temb(t):
    """t: (n,) integers 1..T → (n, 2·NFREQ)"""
    f = torch.exp(torch.linspace(0, math.log(200), NFREQ, device=t.device))
    a = (t.float() / T)[:, None] * f[None]
    return torch.cat([torch.sin(a), torch.cos(a)], 1)


# --- datasets (same distributions as slides/lib/datasets.ts) ---
def sample(name, n, rng):
    g = lambda *s: rng.standard_normal(s)
    u = lambda *s: rng.random(s)
    if name == "gauss8":
        a = 2 * np.pi * rng.integers(0, 8, n) / 8
        return np.stack([2 * np.cos(a) + 0.12 * g(n), 2 * np.sin(a) + 0.12 * g(n)], 1)
    if name == "moons":
        a = np.pi * u(n)
        up = u(n) < 0.5
        x = np.where(up, np.cos(a), 1 - np.cos(a))
        y = np.where(up, np.sin(a), 0.5 - np.sin(a))
        return np.stack([1.6 * (x - 0.5) + 0.08 * g(n), 1.6 * (y - 0.25) + 0.08 * g(n)], 1)
    if name == "spiral":
        r = np.sqrt(u(n))
        a = r * 3.2 * np.pi + np.where(u(n) < 0.5, 0, np.pi)
        return np.stack([2.4 * r * np.cos(a) + 0.07 * g(n), 2.4 * r * np.sin(a) + 0.07 * g(n)], 1)
    if name == "smiley":
        k = u(n)
        a = np.pi * (1.15 + 0.7 * u(n))
        mouth = np.stack([1.5 * np.cos(a) + 0.07 * g(n), 1.5 * np.sin(a) + 0.2 + 0.07 * g(n)], 1)
        eye = np.stack([np.where(k < 0.75, -0.8, 0.8) + 0.18 * g(n), 0.9 + 0.18 * g(n)], 1)
        return np.where((k < 0.5)[:, None], mouth, eye)
    if name == "checker":
        i = rng.integers(0, 4, n)
        j = rng.integers(0, 4, n)
        jj = (j * 2 + i % 2) % 4
        return np.stack([-2 + i + u(n), -2 + jj + u(n)], 1)
    raise ValueError(name)


# --- three overlapping Gaussian classes for CFG (same as CFG_CLASSES in slides/lib/ddpm.ts) ---
CFG_R, CFG_STD = 1.3, 0.65
CFG_MU = np.array([[CFG_R * math.cos(a), CFG_R * math.sin(a)] for a in np.deg2rad([90, 210, 330])])


def sample_cfg(n, rng):
    c = rng.integers(0, 3, n)
    return CFG_MU[c] + CFG_STD * rng.standard_normal((n, 2)), c


def mlp(din):
    layers, d = [], din
    for _ in range(LAYERS):
        layers += [nn.Linear(d, HIDDEN), nn.SiLU()]
        d = HIDDEN
    layers.append(nn.Linear(d, 2))
    return nn.Sequential(*layers)


def train(net, draw, ncls=0, iters=40000, bs=4096, p_null=0.15):
    net = net.to(DEV)
    ema = mlp(net[0].in_features).to(DEV)
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=iters, pct_start=0.05)
    abf = ab.float().to(DEV)
    for it in range(iters):
        x0, c = draw(bs)
        t = torch.randint(1, T + 1, (bs,), device=DEV)
        eps = torch.randn_like(x0)
        a = abf[t][:, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        inp = [xt, temb(t)]
        if ncls:
            oh = nn.functional.one_hot(c, ncls).float()
            oh = oh * (torch.rand(bs, 1, device=DEV) > p_null)  # ∅ = zero vector
            inp.append(oh)
        loss = ((net(torch.cat(inp, 1)) - eps) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1e-3)
        if it % 10000 == 0 or it == iters - 1:
            print(f"  it {it:6d}  loss {loss.item():.4f}")
    return ema.eval()


@torch.no_grad()
def ddpm_sample(net, n, steps=T, ddim=False, cond=None, w=1.0, seed=0):
    """Respaced DDPM (σ² = β̃) or DDIM (η=0). cond: class index, w: CFG scale."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    taus = np.unique(np.round(np.linspace(0, T, steps + 1)).astype(int))  # 0 = τ_0 < … < τ_S = T
    abd = ab.to(DEV)
    x = torch.randn(n, 2, device=DEV, generator=gen, dtype=torch.float64)

    def eps_at(x, t):
        tt = torch.full((n,), t, device=DEV)
        base = [x.float(), temb(tt)]
        if cond is None:
            return net(torch.cat(base, 1)).double()
        oh = torch.zeros(n, 3, device=DEV)
        eu = net(torch.cat(base + [oh], 1)).double()
        oh[:, cond] = 1
        ec = net(torch.cat(base + [oh], 1)).double()
        return eu + w * (ec - eu)

    for i in range(len(taus) - 1, 0, -1):
        t, s = taus[i], taus[i - 1]
        at, as_ = abd[t], abd[s]
        e = eps_at(x, t)
        x0 = (x - (1 - at).sqrt() * e) / at.sqrt()
        if ddim:
            x = as_.sqrt() * x0 + (1 - as_).sqrt() * e
        else:
            beta = 1 - at / as_
            mean = (as_.sqrt() * beta / (1 - at)) * x0 + ((at / as_).sqrt() * (1 - as_) / (1 - at)) * x
            var = beta * (1 - as_) / (1 - at)
            x = mean + (var.sqrt() * torch.randn(n, 2, device=DEV, generator=gen, dtype=torch.float64) if s > 0 else 0)
    return x.cpu().numpy()


def sliced_w1(a, b, k=64, seed=0):
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, np.pi, k)
    d = np.stack([np.cos(th), np.sin(th)], 1)
    m = min(len(a), len(b))
    pa, pb = np.sort(a[:m] @ d.T, 0), np.sort(b[:m] @ d.T, 0)
    return float(np.abs(pa - pb).mean())


def export(net, path, meta):
    lin = [m for m in net if isinstance(m, nn.Linear)]
    o = {
        "sizes": [lin[0].in_features] + [m.out_features for m in lin],
        "activation": "silu",
        "W": [np.round(m.weight.detach().cpu().numpy().T.ravel().astype(np.float64), 6).tolist() for m in lin],
        "b": [np.round(m.bias.detach().cpu().numpy().astype(np.float64), 6).tolist() for m in lin],
        **meta,
    }
    path.write_text(json.dumps(o, separators=(",", ":")))
    return path.stat().st_size // 1024


def main():
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    report = {}
    for name in ["gauss8", "moons", "spiral", "smiley", "checker"]:
        print(name)
        draw = lambda bs: (torch.tensor(sample(name, bs, rng), dtype=torch.float32, device=DEV), None)
        net = train(mlp(2 + 2 * NFREQ), draw)
        ref, ref2 = sample(name, 5000, rng), sample(name, 5000, rng)
        r = {"floor": sliced_w1(ref, ref2)}
        for steps, ddim in [(1000, False), (100, False), (20, False), (10, False), (5, False), (10, True)]:
            r[f"{'ddim' if ddim else 'ddpm'}{steps}"] = sliced_w1(ddpm_sample(net, 5000, steps, ddim), ref)
        report[name] = {k: round(v, 4) for k, v in r.items()}
        print("  SW1:", report[name])
        kb = export(net, OUT / f"{name}.json", {"T": T, "nfreq": NFREQ, "sw1": report[name]})
        print(f"  {kb} KB")

    print("cfg (3 classes)")
    def draw_cfg(bs):
        x, c = sample_cfg(bs, rng)
        return torch.tensor(x, dtype=torch.float32, device=DEV), torch.tensor(c, device=DEV)
    net = train(mlp(2 + 2 * NFREQ + 3), draw_cfg, ncls=3)
    # Sanity check: as w grows, samples move to class 0's most confident region and spread shrinks
    for w in [0, 1, 3, 7.5]:
        x = ddpm_sample(net, 4000, 50, ddim=True, cond=0, w=w)
        d2 = ((x[:, None, :] - CFG_MU[None]) ** 2).sum(-1)
        post = np.exp(-d2 / (2 * CFG_STD**2))
        post = post[:, 0] / post.sum(1)
        print(f"  w={w:4}: mean {x.mean(0).round(2)}, std {x.std(0).mean():.3f}, mean p(c=0|x) {post.mean():.3f}")
    kb = export(net, OUT / "cfg.json", {"T": T, "nfreq": NFREQ, "classes": 3, "mu": CFG_MU.round(6).tolist(), "std": CFG_STD})
    print(f"  {kb} KB")
    (ROOT / "ddpm_2d_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
