"""Measure inference time for different batch sizes (inference only, no evaluation)."""
import time
from dataclasses import replace

import torch
import numpy as np

from assignment_2a_claude_poly import (Config, extract_if_needed, find_images,
                                  load_model, select_device)

BATCH_SIZES = (1, 4, 8)
REPEATS = 3

cfg = Config()
cfg = replace(cfg, device=select_device(cfg.device))
model = load_model(cfg.weights_path)
root = extract_if_needed(cfg.zip_path("bentham"), cfg.extract_dir("bentham"))
sources = [str(p) for p in find_images(root)]
print(f"{len(sources)} images, imgsz={cfg.imgsz}, device={cfg.device}\n")


def run(batch: int) -> float:
    t0 = time.perf_counter()
    for _ in model.predict(source=sources, imgsz=cfg.imgsz, conf=cfg.conf_eval,
                           max_det=cfg.max_det, batch=batch, device=cfg.device,
                           stream=True, verbose=False):
        pass
    if cfg.device.startswith("cuda"):
        torch.cuda.synchronize()   # make sure the GPU has really finished
    return time.perf_counter() - t0


run(1)  # warm-up: CUDA initialisation, not measured


for bs in BATCH_SIZES:
    if cfg.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    times = [run(bs) for _ in range(REPEATS)]
    best = min(times)
    mem = (f", peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB"
           if cfg.device.startswith("cuda") else "")
    print(f"batch={bs:2d}: best {best:5.2f} s  ({best / len(sources) * 1000:5.0f} ms/image){mem}")

"""
def profile(batch: int) -> None:
    speeds = [res.speed for res in model.predict(
        source=sources, imgsz=cfg.imgsz, conf=cfg.conf_eval, max_det=cfg.max_det,
        batch=batch, device=cfg.device, stream=True, verbose=False)]
    for step in ("preprocess", "inference", "postprocess"):
        print(f"batch={batch} {step:12s}: {np.mean([s[step] for s in speeds]):6.1f} ms/image")

profile(1)
profile(8)
"""