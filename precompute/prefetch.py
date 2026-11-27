"""Download the weights the real-model scripts use into the Hugging Face cache, without loading them.

    uv run python prefetch.py            # all three models
    uv run python prefetch.py sd wan     # a subset: sd, lumina, wan

Only the files diffusers needs for each pipeline are fetched (e.g. the fp16 variant for SD 1.5), so the sizes
printed here are what a run of the scripts actually downloads.
"""
import sys

from diffusers import DiffusionPipeline
from huggingface_hub import scan_cache_dir

MODELS = {
    "sd": ("stable-diffusion-v1-5/stable-diffusion-v1-5", {"variant": "fp16"}),
    "lumina": ("Alpha-VLLM/Lumina-Image-2.0", {}),
    "wan": ("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", {}),
}

if __name__ == "__main__":
    which = sys.argv[1:] or list(MODELS)
    unknown = [k for k in which if k not in MODELS]
    if unknown:
        sys.exit(f"unknown model(s) {unknown}; choose from {list(MODELS)}")
    for key in which:
        repo, kw = MODELS[key]
        print(f"{key}: {repo}", flush=True)
        DiffusionPipeline.download(repo, **kw)
    sizes = {r.repo_id: r.size_on_disk for r in scan_cache_dir().repos}
    for key in which:
        repo = MODELS[key][0]
        print(f"{repo}: {sizes.get(repo, 0) / 1e9:.1f} GB on disk")
