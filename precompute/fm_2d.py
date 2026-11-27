"""Train 2D flow matching velocity networks v_θ(x_t, t) and compare them with diffusion (FmCompare demo).

Path: x_t = (1−t)·x0 + t·x1,  x0 ~ N(0, I) (noise, t=0),  x1 ~ data (t=1);  target v = x1 − x0.
Same network as ddpm_2d.py: [x, y, emb(t)] → 64×3 SiLU → 2; emb uses t_n = t (∈[0,1]).
In the browser, Net.eps(x, n, t·1000, -1) produces the same inputs.

Report: from the same initial noise,
  • diffusion: DDIM (η=0, a discretisation of the probability-flow ODE), k steps
  • flow matching: Euler, k steps
precision (fraction of samples on the data) and path straightness (|end − start| / path length).

Requires: run ddpm_2d.py first (the DDIM baseline loads its ε-networks).
Outputs:  slides/public/assets/fm/<dataset>.json, precompute/fm_2d_report.json
Usage:    uv run python fm_2d.py
"""

import json
import math
from pathlib import Path

import numpy as np
import torch

from ddpm_2d import DEV, NFREQ, OUT as DDPM_OUT, T, ab, export, mlp, sample

ROOT = DDPM_OUT.parent
OUT = ROOT / "fm"
NAMES = ["gauss8", "moons", "spiral", "smiley", "checker"]
STEPS = [1, 2, 4, 8, 16, 50]


def temb01(t):
    f = torch.exp(torch.linspace(0, math.log(200), NFREQ, device=t.device))
    a = t[:, None] * f[None]
    return torch.cat([torch.sin(a), torch.cos(a)], 1)


def train_fm(draw, iters=40000, bs=4096):
    net = mlp(2 + 2 * NFREQ).to(DEV)
    ema = mlp(2 + 2 * NFREQ).to(DEV)
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=iters, pct_start=0.05)
    for it in range(iters):
        x1 = draw(bs)
        x0 = torch.randn_like(x1)
        t = torch.rand(bs, device=DEV)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        loss = ((net(torch.cat([xt, temb01(t)], 1)) - (x1 - x0)) ** 2).mean()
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
def fm_traj(net, x0, steps):
    x, path = x0.clone(), [x0.clone()]
    for i in range(steps):
        t = torch.full((len(x),), i / steps, device=DEV)
        x = x + net(torch.cat([x, temb01(t)], 1)) / steps
        path.append(x.clone())
    return torch.stack(path)


@torch.no_grad()
def ddim_traj(net, xT, steps):
    taus = np.unique(np.round(np.linspace(0, T, steps + 1)).astype(int))
    abf = ab.float().to(DEV)
    x, path = xT.clone(), [xT.clone()]
    for i in range(len(taus) - 1, 0, -1):
        t, s = taus[i], taus[i - 1]
        tt = torch.full((len(x),), t, device=DEV)
        f = torch.exp(torch.linspace(0, math.log(200), NFREQ, device=DEV))
        a = (tt.float() / T)[:, None] * f[None]
        e = net(torch.cat([x, torch.sin(a), torch.cos(a)], 1))
        x0 = (x - (1 - abf[t]).sqrt() * e) / abf[t].sqrt()
        x = abf[s].sqrt() * x0 + (1 - abf[s]).sqrt() * e
        path.append(x.clone())
    return torch.stack(path)


def precision_fn(ref, cal):
    from scipy.spatial import cKDTree
    tree = cKDTree(ref)
    delta = np.quantile(tree.query(cal)[0], 0.95)
    return lambda x: float((tree.query(x)[0] <= delta).mean())


def straightness(path):
    p = path.cpu().numpy()
    seg = np.linalg.norm(np.diff(p, axis=0), axis=-1).sum(0)
    return float((np.linalg.norm(p[-1] - p[0], axis=-1) / np.maximum(seg, 1e-9)).mean())


def load_ddpm(name):
    o = json.loads((DDPM_OUT / f"{name}.json").read_text())
    net = mlp(o["sizes"][0])
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    for m, W, b in zip(lin, o["W"], o["b"]):
        m.weight.data = torch.tensor(W, dtype=torch.float32).view(m.in_features, m.out_features).T.contiguous()
        m.bias.data = torch.tensor(b, dtype=torch.float32)
    return net.to(DEV).eval()


def main():
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    report = {}
    for name in NAMES:
        print(name)
        fm = train_fm(lambda bs: torch.tensor(sample(name, bs, rng), dtype=torch.float32, device=DEV))
        dd = load_ddpm(name)
        prec = precision_fn(sample(name, 20000, rng), sample(name, 5000, rng))
        z = torch.randn(5000, 2, device=DEV, generator=torch.Generator(device=DEV).manual_seed(3))
        r = {"fm": {}, "ddim": {}}
        for k in STEPS:
            r["fm"][k] = round(prec(fm_traj(fm, z, k)[-1].cpu().numpy()), 3)
            r["ddim"][k] = round(prec(ddim_traj(dd, z, k)[-1].cpu().numpy()), 3)
        r["straight_fm"] = round(straightness(fm_traj(fm, z, 200)), 3)
        r["straight_ddim"] = round(straightness(ddim_traj(dd, z, 200)), 3)
        # same noise → same endpoint? (both ODEs are deterministic transports)
        a, b = fm_traj(fm, z, 200)[-1], ddim_traj(dd, z, 200)[-1]
        r["same_end_dist"] = round(float((a - b).norm(dim=1).median()), 3)
        report[name] = r
        print("  ", r)
        export(fm, OUT / f"{name}.json", {"nfreq": NFREQ, "tscale": T, "report": r})
    (Path(__file__).resolve().parent / "fm_2d_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
