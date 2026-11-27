"""Run one precompute script and record what it cost: wall time, peak GPU memory, peak host RAM.

    uv run python measure.py sd_assets.py d7 d8      # same arguments the script itself takes

Writes measurements/<script>[_<args>].json. Model downloads are not part of the timing if the weights are
already in the Hugging Face cache (see `prefetch.py`).

GPU numbers:
  torch_peak_allocated_gb  peak memory held by PyTorch tensors (torch.cuda.max_memory_allocated)
  torch_peak_reserved_gb   peak memory held by PyTorch's caching allocator (what actually has to fit)
  device_peak_used_gb      peak device-wide usage sampled every 0.2 s via cudaMemGetInfo, minus the usage
                           before the script started (includes the CUDA context, ~0.3–0.5 GB)
Host RAM: peak resident set size of this process (ru_maxrss); ffmpeg, run as a child process, is not counted.
"""
import json
import platform
import resource
import runpy
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    script, args = sys.argv[1], sys.argv[2:]
    cuda = torch.cuda.is_available()
    peak_used = [0.0]
    stop = threading.Event()

    if cuda:
        torch.cuda.init()
        free, total = torch.cuda.mem_get_info()
        base_used = total - free

        def poll():
            while not stop.is_set():
                f, t = torch.cuda.mem_get_info()
                peak_used[0] = max(peak_used[0], t - f - base_used)
                time.sleep(0.2)

        threading.Thread(target=poll, daemon=True).start()

    sys.argv = [str(ROOT / script), *args]
    sys.path.insert(0, str(ROOT))
    t0 = time.perf_counter()
    runpy.run_path(str(ROOT / script), run_name="__main__")
    wall = time.perf_counter() - t0
    stop.set()

    gb = 2**30
    rec = {
        "script": script,
        "args": args,
        "wall_s": round(wall, 1),
        "host_peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / gb, 2),
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "date": time.strftime("%Y-%m-%d"),
    }
    if cuda:
        rec |= {
            "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / gb, 1),
            "torch_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / gb, 2),
            "torch_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / gb, 2),
            "device_peak_used_gb": round(peak_used[0] / gb, 2),
            "used_by_others_at_start_gb": round(base_used / gb, 2),
        }
        try:
            import subprocess
            rec["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                           capture_output=True, text=True).stdout.strip()
        except OSError:
            pass
    out = ROOT / "measurements"
    out.mkdir(exist_ok=True)
    name = Path(script).stem + ("_" + "_".join(args) if args else "") + ("" if cuda else "_cpu")
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
