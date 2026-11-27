"""Compare a freshly generated asset tree with the one committed in this repository.

    uv run python verify.py /path/to/other/slides/public/assets [subdir ...]

For every file in the committed tree (or only in the given subdirectories, e.g. `sd lumina`) it reports:
  identical     same bytes
  images        max absolute pixel difference (0–255) and PSNR in dB
  JSON          largest absolute difference over all numbers (non-numeric values must match)
  .bin          float32 arrays: largest absolute difference
  other         differs (bytes only, e.g. video containers)
and exits non-zero if a file is missing. Use it after running the scripts on your own machine to see how close
your results are; on other GPUs or drivers expect small numeric differences, not identical bytes.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent / "slides" / "public" / "assets"
IMG = {".png", ".webp", ".jpg", ".jpeg"}
INPUTS = {"foto.jpg", "photo-SOURCE.txt"}  # committed inputs, not produced by any script


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def json_diff(a, b):
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        if isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                return float("inf")
            return max((json_diff(a[k], b[k]) for k in a), default=0.0)
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                return float("inf")
            return max((json_diff(x, y) for x, y in zip(a, b)), default=0.0)
        return 0.0 if a == b else float("inf")
    return abs(float(a) - float(b))


def compare(ref, new):
    if sha(ref) == sha(new):
        return "identical"
    ext = ref.suffix.lower()
    if ext in IMG:
        a = np.asarray(Image.open(ref).convert("RGB"), dtype=np.float64)
        b = np.asarray(Image.open(new).convert("RGB"), dtype=np.float64)
        if a.shape != b.shape:
            return f"image shape {a.shape} vs {b.shape}"
        mse = ((a - b) ** 2).mean()
        psnr = float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)
        return f"image max|Δ| {np.abs(a - b).max():.0f}, PSNR {psnr:.1f} dB"
    if ext == ".json":
        d = json_diff(json.loads(ref.read_text()), json.loads(new.read_text()))
        return "json structure/text differs" if d == float("inf") else f"json max|Δ| {d:.3g}"
    if ext == ".bin":
        a, b = np.fromfile(ref, np.float32), np.fromfile(new, np.float32)
        return f"bin size {a.size} vs {b.size}" if a.size != b.size else f"bin max|Δ| {np.abs(a - b).max():.3g}"
    return "bytes differ"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    other = Path(sys.argv[1]).resolve()
    if not other.is_dir():
        sys.exit(f"not a directory: {other}")
    roots = [REPO / s for s in sys.argv[2:]] or [REPO]
    for root in roots:
        if not root.is_dir():
            sys.exit(f"no such folder in the committed assets: {root.relative_to(REPO)}")
    missing = 0
    counts = {}
    for root in roots:
        for ref in sorted(p for p in root.rglob("*") if p.is_file()):
            rel = ref.relative_to(REPO)
            if str(rel) in INPUTS:
                continue
            new = other / rel
            res = "MISSING" if not new.exists() else compare(ref, new)
            missing += res == "MISSING"
            kind = res.split(" ")[0] if res in ("identical", "MISSING") else "different"
            counts[kind] = counts.get(kind, 0) + 1
            print(f"{str(rel):55s} {res}")
    print("summary:", counts)
    if not counts:
        sys.exit("no files compared")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
