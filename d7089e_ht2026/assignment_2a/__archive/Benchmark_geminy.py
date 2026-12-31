"""Batch-size benchmark for Assignment 2a: GPU (if available) and CPU, inference only."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from assignment_2a import (
    AssignmentConfig,
    find_image_files,
    prepare_workspace,
)

BATCH_SIZES: tuple[int, ...] = (1, 4, 8)
MAX_DET = 100        # same as the evaluation (torchmetrics' largest max_detection_threshold)
GPU_REPEATS = 3
CPU_REPEATS = 3      # at least 2, so std becomes meaningful
STEPS = ("preprocess", "inference", "postprocess")


def _is_cuda(device: str) -> bool:
    return device != "cpu" and torch.cuda.is_available()


def _sync(device: str) -> None:
    if _is_cuda(device):
        torch.cuda.synchronize()


def benchmark_device_batches(
    cfg: AssignmentConfig,
    image_paths: list[Path],
    device: str,
    batch_sizes: tuple[int, ...] = BATCH_SIZES,
    repeats: int = 3,
) -> list[dict[str, object]]:
    model = YOLO(str(cfg.weights_path))
    source = [str(p) for p in image_paths]
    n_images = len(source)
    rows: list[dict[str, object]] = []

    # Same confidence as the mAP evaluation; fall back to 0.001 if the config has no eval_conf
    conf = getattr(cfg, "eval_conf", 0.001)
    kwargs = dict(imgsz=cfg.imgsz, conf=conf, max_det=MAX_DET,
                  device=device, stream=True, verbose=False)

    def run(batch: int) -> tuple[float, list[dict[str, float]]]:
        """One pass over all images; returns wall time and Ultralytics' per-step timings."""
        speeds: list[dict[str, float]] = []
        _sync(device)
        t0 = time.perf_counter()
        for res in model.predict(source=source, batch=batch, **kwargs):
            speeds.append(res.speed)
        _sync(device)
        return time.perf_counter() - t0, speeds

    run(1)  # warm-up over ALL images: CUDA init + disk cache (not measured)

    for batch_size in batch_sizes:
        run(batch_size)  # warm-up for this batch shape (not measured)
        if _is_cuda(device):
            torch.cuda.reset_peak_memory_stats()

        measurements = [run(batch_size) for _ in range(repeats)]
        durations_s = [t for t, _ in measurements]
        best_s, best_speeds = min(measurements, key=lambda m: m[0])
        mean_s = float(np.mean(durations_s))

        row: dict[str, object] = {
            "device": device,
            "batch_size": batch_size,
            "num_images": n_images,
            "repeats": repeats,
            "conf": conf,
            "max_det": MAX_DET,
            "best_total_s": round(best_s, 4),
            "mean_total_s": round(mean_s, 4),
            "std_total_s": round(float(np.std(durations_s)), 4),
            "ms_per_image": round(best_s / n_images * 1000.0, 2),
            "images_per_sec": round(n_images / best_s, 2),
        }
        # Per-step timings (ms/image) from the best run
        for step in STEPS:
            row[f"{step}_ms"] = round(float(np.mean([s[step] for s in best_speeds])), 2)
        row["outside_speed_ms"] = round(
            row["ms_per_image"] - sum(row[f"{s}_ms"] for s in STEPS), 2)
        if _is_cuda(device):
            row["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        rows.append(row)

    del model
    if _is_cuda(device):
        torch.cuda.empty_cache()
    return rows


def main() -> None:
    cfg = AssignmentConfig()
    bentham_dir, _ = prepare_workspace(cfg)
    image_paths = find_image_files(bentham_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found under {bentham_dir}")

    out_path = cfg.outputs_dir / "metrics" / "batch_benchmark.json"
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.insert(0, "0")
        print(f"GPU: {torch.cuda.get_device_name(0)} "
              f"(CUDA {torch.version.cuda}, torch {torch.__version__})")

    results: list[dict[str, object]] = []
    for dev in devices:
        reps = CPU_REPEATS if dev == "cpu" else GPU_REPEATS
        print(f"Benchmarking device={dev} on {len(image_paths)} Bentham images "
              f"({reps} repeats per batch size)...")
        results.extend(
            benchmark_device_batches(
                cfg=cfg,
                image_paths=image_paths,
                device=dev,
                batch_sizes=BATCH_SIZES,
                repeats=reps,
            )
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    header = ("device | batch | best_s | mean_s (±std)    | ms/img | img/s | "
              "pre | inf | post | other | VRAM")
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        vram = f"{r['peak_vram_gb']:.2f} GB" if "peak_vram_gb" in r else "-"
        print(
            f"{r['device']:<6} | {r['batch_size']:<5} | {r['best_total_s']:>6.2f} | "
            f"{r['mean_total_s']:>6.2f} (±{r['std_total_s']:.3f}) | "
            f"{r['ms_per_image']:>6.1f} | {r['images_per_sec']:>5.2f} | "
            f"{r['preprocess_ms']:>3.0f} | {r['inference_ms']:>3.0f} | "
            f"{r['postprocess_ms']:>4.0f} | {r['outside_speed_ms']:>5.0f} | {vram}"
        )
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()