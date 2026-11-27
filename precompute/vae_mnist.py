"""Train an MNIST VAE with a 2D latent and export it for the browser (VaeLatentDemo).

Outputs (slides/public/assets/vae/):
  decoder.bin   decoder weights, float32, in order W0,b0,W1,b1,W2,b2 (W: in×out)
  decoder.json  layer sizes and activations
  latents.json  latent mean (μ) and label of 3000 test images

MNIST is downloaded to precompute/data/ on first run.
Usage: uv run python vae_mnist.py
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "slides" / "public" / "assets" / "vae"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)


class VAE(nn.Module):
    def __init__(self, zdim: int = 2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU())
        self.mu = nn.Linear(256, zdim)
        self.logvar = nn.Linear(256, zdim)
        self.dec = nn.Sequential(
            nn.Linear(zdim, 256), nn.ReLU(), nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 784)
        )

    def forward(self, x):
        h = self.enc(x)
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)  # reparameterisation
        return self.dec(z), mu, logvar


def loss_fn(logits, x, mu, logvar):
    rec = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / x.shape[0]
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.shape[0]
    return rec, kl


def main():
    tf = transforms.ToTensor()
    train = datasets.MNIST(ROOT / "data", train=True, download=True, transform=tf)
    test = datasets.MNIST(ROOT / "data", train=False, download=True, transform=tf)
    xtr = train.data.float().div(255).view(-1, 784).to(DEV)
    xte = test.data.float().div(255).view(-1, 784).to(DEV)
    yte = test.targets.numpy()

    model = VAE().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    epochs, bs = 60, 256
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        perm = torch.randperm(xtr.shape[0], device=DEV)
        for i in range(0, xtr.shape[0], bs):
            x = xtr[perm[i:i + bs]]
            logits, mu, logvar = model(x)
            rec, kl = loss_fn(logits, x, mu, logvar)
            opt.zero_grad()
            (rec + kl).backward()
            opt.step()
        sched.step()
        if ep % 10 == 9 or ep == epochs - 1:
            with torch.no_grad():
                logits, mu, logvar = model(xte)
                rec, kl = loss_fn(logits, xte, mu, logvar)
            print(f"epoch {ep + 1:3d}  test rec {rec.item():.1f}  KL {kl.item():.2f}  -ELBO {rec.item() + kl.item():.1f}")

    OUT.mkdir(parents=True, exist_ok=True)
    layers = [m for m in model.dec if isinstance(m, nn.Linear)]
    blobs = []
    for m in layers:
        blobs.append(m.weight.detach().cpu().numpy().T.astype(np.float32).ravel())  # in×out
        blobs.append(m.bias.detach().cpu().numpy().astype(np.float32))
    np.concatenate(blobs).tofile(OUT / "decoder.bin")
    meta = {"sizes": [2, 256, 512, 784], "hidden": "relu", "out": "sigmoid", "image": [28, 28]}
    (OUT / "decoder.json").write_text(json.dumps(meta))

    with torch.no_grad():
        mu = model.mu(model.enc(xte[:3000])).cpu().numpy()
    pts = [[round(float(a), 3), round(float(b), 3), int(c)] for (a, b), c in zip(mu, yte[:3000])]
    (OUT / "latents.json").write_text(json.dumps(pts, separators=(",", ":")))

    # Reference for checking the JS side: pixels 300..304 at z=(0,0)
    with torch.no_grad():
        ref = torch.sigmoid(model.dec(torch.zeros(1, 2, device=DEV)))[0, 300:305].cpu().numpy()
    print("reference z=(0,0) pixels[300:305]:", np.round(ref, 4).tolist())
    print("latent range:", mu.min(0).round(2).tolist(), mu.max(0).round(2).tolist())
    print("size (KB):", (OUT / "decoder.bin").stat().st_size // 1024)


if __name__ == "__main__":
    main()
