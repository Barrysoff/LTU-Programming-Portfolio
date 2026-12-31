# %%
"""
Course D7089E Document Analysis and Recognition
Assignment 2 Option A Text line segmentation and domain shift with YOLO26n

- Data: "model_weights.pt" (YOLO26n pre-trained on Bentham, imgsz=1280),
        "bentham_test.zip" (33 images with YOLO polygon ground truth),
        "simancas_test.zip" (3 images for domain-shift evaluation).
- Tools: numpy, opencv (cv2), matplotlib, ultralytics, torch, torchmetrics
- Deliver: visualization of segmented text lines (Part 1), written performance
           evaluation with good/bad examples (Part 2), written domain-shift
           discussion on Simancas (Part 3)

Author: Mattias Westermark

Note: Gemini has been used as a programming partner, tutor, and a sounding board.


Libraries & References:
- NumPy
  - Repository: https://github.com/numpy/numpy
  - Paper: Harris, C. R., et al. (2020). Array programming with NumPy.
    Nature, 585(7825), 357-362. https://doi.org/10.1038/s41586-020-2649-2

- OpenCV (cv2)
  - Repository: https://github.com/opencv/opencv
  - Library reference: Bradski, G. (2000). The OpenCV Library.
    Dr. Dobb's Journal of Software Tools.

- Matplotlib
  - Repository: https://github.com/matplotlib/matplotlib
  - Paper: Hunter, J. D. (2007). Matplotlib: A 2D graphics environment.
    Computing in Science & Engineering, 9(3), 90-95.

- PyTorch & TorchMetrics (MeanAveragePrecision)
  - Repository (TorchMetrics): https://github.com/Lightning-AI/torchmetrics
  - Documentation: https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision
  - Paper (PyTorch): Paszke, A., et al. (2019). PyTorch: An imperative style,
    high-performance deep learning library. NeurIPS 32, 8024-8035.

- Ultralytics YOLO
  - Repository: https://github.com/ultralytics/ultralytics
  - Documentation: https://docs.ultralytics.com/modes/predict
"""

# %%
"""
Part 0) Setup and Configuration
    a) Import required libraries for inference, visualization, and evaluation.
    b) Define paths, model weights, extraction targets, visualization flags, and inference settings.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import zipfile

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchmetrics.detection import MeanAveragePrecision
from ultralytics import YOLO


@dataclass(frozen=True)
class AssignmentConfig:
    """Configuration paths, flags, and inference parameters for Assignment 2 (Option A)."""

    data_dir: Path = Path("data")
    extracted_dir: Path = Path("data/extracted")
    weights_path: Path = Path("data/model_weights.pt")
    bentham_zip: Path = Path("data/bentham_test.zip")
    simancas_zip: Path = Path("data/simancas_test.zip")
    bentham_extract_dir: Path = Path("data/extracted/bentham_test")
    simancas_extract_dir: Path = Path("data/extracted/simancas_test")
    outputs_dir: Path = Path("outputs")
    imgsz: int = 1280
    conf: float = 0.25
    batch_size: int = 1
    iou_thresholds: tuple[float, ...] = (0.5, 0.75)
    save_sample_vis: bool = True
    save_all_visualizations: bool = False
    vis_dpi: int = 200

# %%
"""
Part 1) Apply the Model - Helper Functions
    a) Extract dataset archives cleanly into dedicated subdirectories.
    b) Initialize YOLO26n and load provided weights.
    c) Discover images and run inference with bounded memory usage.
    d) Visualize bounding boxes and polygons on single pages or in controlled batches.
"""


def _has_image_files(directory: Path) -> bool:
    """Return True if at least one supported image exists under directory."""
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    return any(
        p.is_file() and p.suffix.lower() in extensions
        for p in directory.rglob("*")
    )


def extract_if_needed(archive_path: Path, target_dir: Path) -> Path:
    """Extract a zip archive if target_dir does not yet contain image files."""
    if archive_path.exists() and not _has_image_files(target_dir):
        target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target_dir)
    return target_dir


def resolve_images_dir(extracted_root: Path) -> Path:
    """Locate the actual images folder inside an extracted dataset archive."""
    candidates = [p for p in extracted_root.rglob("images") if p.is_dir()]
    if candidates:
        return sorted(candidates)[0]
    return extracted_root


def find_image_files(images_dir: Path) -> list[Path]:
    """Return sorted image file paths under images_dir."""
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    return sorted(
        p for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )


def prepare_workspace(cfg: AssignmentConfig) -> tuple[Path, Path]:
    """Create output folders, unpack archives, and resolve image directories."""
    (cfg.outputs_dir / "vis").mkdir(parents=True, exist_ok=True)
    (cfg.outputs_dir / "metrics").mkdir(parents=True, exist_ok=True)

    extract_if_needed(cfg.bentham_zip, cfg.bentham_extract_dir)
    extract_if_needed(cfg.simancas_zip, cfg.simancas_extract_dir)

    bentham_images_dir = resolve_images_dir(cfg.bentham_extract_dir)
    simancas_images_dir = resolve_images_dir(cfg.simancas_extract_dir)
    return bentham_images_dir, simancas_images_dir


def load_bentham_model(weights_path: Path) -> YOLO:
    """Initialize a fresh YOLO26n architecture and load the provided weights."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found at {weights_path}")

    _ = YOLO("yolo26n.yaml")
    return YOLO(str(weights_path))


def predict_dataset(model: YOLO, images_dir: Path, cfg: AssignmentConfig) -> list:
    """Run predictions on all images in images_dir using stream=True to limit RAM."""
    image_paths = find_image_files(images_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found under {images_dir}")

    results = []
    for res in model.predict(
        source=[str(p) for p in image_paths],
        imgsz=cfg.imgsz,
        conf=cfg.conf,
        batch=cfg.batch_size,
        stream=True,
        verbose=False,
    ):
        results.append(res)
    return results


def visualize_predictions(result, save_path: Path, show: bool = False, dpi: int = 200) -> None:
    """Overlay predicted bounding boxes and polygons on a document page."""
    img_rgb = cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(figsize=(12, 16))
    ax.imshow(img_rgb)

    if result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = box
            rect = patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=1.5,
                edgecolor="lime",
                facecolor="none",
            )
            ax.add_patch(rect)

    if result.masks is not None and result.masks.xy:
        for poly in result.masks.xy:
            if len(poly) >= 3:
                polygon_patch = patches.Polygon(
                    poly,
                    closed=True,
                    linewidth=1.0,
                    edgecolor="cyan",
                    facecolor="none",
                )
                ax.add_patch(polygon_patch)

    ax.set_title(f"Predictions: {Path(result.path).name}")
    ax.axis("off")
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)


def save_all_visualizations(
    results: list,
    vis_dir: Path,
    prefix: str,
    dpi: int = 200,
) -> list[Path]:
    """Save prediction overlays for every result in results and return written paths."""
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for idx, res in enumerate(results):
        stem = Path(res.path).stem if getattr(res, "path", None) else f"page_{idx:03d}"
        out_path = vis_dir / f"{prefix}_{idx:02d}_{stem}.png"
        visualize_predictions(res, out_path, show=False, dpi=dpi)
        saved_paths.append(out_path)
    return saved_paths

# %%
"""
Part 2a) Evaluation - Helper Functions
    a) Resolve YOLO label directories alongside image directories.
    b) Convert normalized YOLO polygon annotations to clipped pixel-space xyxy boxes.
    c) Convert Ultralytics results, compute TorchMetrics bbox mAP, and export JSON metrics.
"""


def resolve_labels_dir(images_dir: Path) -> Path:
    """Locate the YOLO labels directory corresponding to an images directory."""
    if images_dir.name == "images":
        candidate = images_dir.parent / "labels"
        if candidate.is_dir():
            return candidate
    candidates = [p for p in images_dir.parent.rglob("labels") if p.is_dir()]
    if candidates:
        return sorted(candidates)[0]
    raise FileNotFoundError(f"Could not locate labels directory for {images_dir}")


def load_yolo_polygons_as_xyxy(
    label_path: Path,
    img_w: int,
    img_h: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load normalized YOLO polygon labels, clip to image bounds, and return xyxy boxes."""
    if not label_path.exists():
        return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)

    boxes: list[list[float]] = []
    labels: list[int] = []

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        cls_id = int(float(parts[0]))
        coords = np.asarray([float(v) for v in parts[1:]], dtype=np.float32)
        if coords.size % 2 != 0:
            coords = coords[:-1]
        pts = coords.reshape(-1, 2)
        pts[:, 0] = np.clip(pts[:, 0] * img_w, 0.0, float(img_w))
        pts[:, 1] = np.clip(pts[:, 1] * img_h, 0.0, float(img_h))

        x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
            labels.append(cls_id)

    if not boxes:
        return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)
    return torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels, dtype=torch.int64)


def results_to_tm_preds(results: list) -> list[dict[str, torch.Tensor]]:
    """Convert Ultralytics Results into TorchMetrics bbox prediction dicts."""
    preds: list[dict[str, torch.Tensor]] = []
    for res in results:
        if res.boxes is not None and len(res.boxes) > 0:
            preds.append({
                "boxes": res.boxes.xyxy.detach().cpu().float(),
                "scores": res.boxes.conf.detach().cpu().float(),
                "labels": res.boxes.cls.detach().cpu().to(torch.int64),
            })
        else:
            preds.append({
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "scores": torch.zeros((0,), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
            })
    return preds


def evaluate_yolo_dataset(
    results: list,
    images_dir: Path,
    iou_thresholds: tuple[float, ...] = (0.5, 0.75),
) -> tuple[dict[str, float], list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]]]:
    """Match results to YOLO label files by stem and compute bbox mAP."""
    labels_dir = resolve_labels_dir(images_dir)
    matched_results = []
    targets: list[dict[str, torch.Tensor]] = []

    for res in results:
        stem = Path(res.path).stem
        img_h, img_w = res.orig_img.shape[:2]
        label_path = labels_dir / f"{stem}.txt"

        boxes, cls_ids = load_yolo_polygons_as_xyxy(label_path, img_w=img_w, img_h=img_h)
        targets.append({"boxes": boxes, "labels": cls_ids})
        matched_results.append(res)

    preds = results_to_tm_preds(matched_results)

    metric = MeanAveragePrecision(iou_type="bbox", iou_thresholds=list(iou_thresholds))
    metric.update(preds, targets)
    raw = metric.compute()

    summary = {
        "num_images": len(matched_results),
        "map": float(raw["map"].item()),
        "map_50": float(raw["map_50"].item()),
        "map_75": float(raw["map_75"].item()),
        "mar_100": float(raw["mar_100"].item()),
    }
    return summary, preds, targets


def run_dataset_evaluation(
    model: YOLO,
    images_dir: Path,
    dataset_name: str,
    cfg: AssignmentConfig,
) -> dict[str, float]:
    """Run inference, bbox mAP evaluation, JSON export, and optional visualizations once."""
    results = predict_dataset(model, images_dir, cfg)
    metrics, _, _ = evaluate_yolo_dataset(
        results,
        images_dir,
        iou_thresholds=cfg.iou_thresholds,
    )

    metrics_path = cfg.outputs_dir / "metrics" / f"{dataset_name}_bbox_map.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    vis_dir = cfg.outputs_dir / "vis"
    if cfg.save_all_visualizations:
        saved = save_all_visualizations(results, vis_dir, prefix=dataset_name, dpi=cfg.vis_dpi)
        print(f"Saved {len(saved)} {dataset_name} visualizations to {vis_dir}")
    elif cfg.save_sample_vis and results:
        sample_path = vis_dir / f"{dataset_name}_part1_sample.png"
        visualize_predictions(results[0], sample_path, show=False, dpi=cfg.vis_dpi)

    return metrics

# %%
"""
Part 2b & Part 3) Pipeline Entrypoint
    a) Run Bentham evaluation (Part 2b) and Simancas domain-shift evaluation (Part 3) once each.
    b) Delegate inference, mAP calculation, JSON export, and flagged visualizations to helpers.
"""


def main(cfg: AssignmentConfig | None = None) -> dict[str, dict[str, float]]:
    """Run the full Assignment 2 (Option A) pipeline and return metric summaries."""
    config = cfg or AssignmentConfig()
    bentham_images_dir, simancas_images_dir = prepare_workspace(config)
    model = load_bentham_model(config.weights_path)

    bentham_metrics = run_dataset_evaluation(
        model=model,
        images_dir=bentham_images_dir,
        dataset_name="bentham",
        cfg=config,
    )
    simancas_metrics = run_dataset_evaluation(
        model=model,
        images_dir=simancas_images_dir,
        dataset_name="simancas",
        cfg=config,
    )

    return {
        "bentham": bentham_metrics,
        "simancas": simancas_metrics,
    }

# %%
"""
Run Entrypoint
    a) Execute main() when running as script or final notebook cell.
"""

if __name__ == "__main__":
    # Override save_all_visualizations=True only when a full visual inspection export is needed
    summary = main()
    print(json.dumps(summary, indent=2))


