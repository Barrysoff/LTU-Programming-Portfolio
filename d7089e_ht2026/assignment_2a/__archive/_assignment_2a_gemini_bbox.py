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
# Part 0) Setup and Configuration
#    a) Import required libraries for inference, visualization, and evaluation.
#    b) Define paths, model weights, extraction targets, visualization flags, and inference settings.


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


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


@dataclass(frozen=True)
class AssignmentConfig:
    """Configuration paths, flags, and inference parameters for Assignment 2 (Option A)."""

    data_dir: Path = Path("data")
    outputs_dir: Path = Path("output_gemini_bbox")
    imgsz: int = 1280
    eval_conf: float = 0.001
    vis_conf: float = 0.25
    batch_size: int = 1
    device: str = "0" if torch.cuda.is_available() else "cpu"
    save_all_visualizations: bool = True
    vis_dpi: int = 300
    n_examples: int = 2                             # number of best / worst pages to visualise

    @property
    def extracted_dir(self) -> Path:
        return self.data_dir / "extracted"

    @property
    def weights_path(self) -> Path:
        return self.data_dir / "model_weights.pt"

    @property
    def bentham_zip(self) -> Path:
        return self.data_dir / "bentham_test.zip"

    @property
    def simancas_zip(self) -> Path:
        return self.data_dir / "simancas_test.zip"

    @property
    def bentham_extract_dir(self) -> Path:
        return self.extracted_dir / "bentham_test"

    @property
    def simancas_extract_dir(self) -> Path:
        return self.extracted_dir / "simancas_test"

# %%
"""
Part 1) Apply the Model - Helper Functions
    a) Extract dataset archives cleanly into dedicated subdirectories.
    b) Initialize YOLO26n and load provided weights.
    c) Discover images and run inference on the dataset.
    d) Visualize bounding boxes and polygons on single pages or in controlled batches.
"""


def _has_image_files(directory: Path) -> bool:
    """Return True if at least one supported image exists under directory."""
    return any(
        p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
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
    return sorted(
        p for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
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
    """Load the YOLO26n architecture and pre-trained Bentham weights from checkpoint."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found at {weights_path}")

    # YOLO(weights_path) builds the YOLO26n architecture stored in the checkpoint
    # and loads the trained single-class weights safely (covers Part 1a and 1b).
    return YOLO(str(weights_path))


def predict_dataset(model: YOLO, images_dir: Path, cfg: AssignmentConfig) -> list:
    """Run predictions on all images in images_dir using eval_conf for full PR-curve coverage."""
    image_paths = find_image_files(images_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found under {images_dir}")

    return list(
        model.predict(
            source=[str(p) for p in image_paths],
            imgsz=cfg.imgsz,
            conf=cfg.eval_conf,
            batch=cfg.batch_size,
            device=cfg.device,
            verbose=False,
        )
    )


def visualize_predictions(
    result,
    save_path: Path,
    vis_conf: float = 0.25,
    gt_boxes: torch.Tensor | None = None,
    image_map: float | None = None,
    show: bool = False,
    dpi: int = 200,
) -> None:
    """Overlay predicted boxes/polygons (filtered by vis_conf) and optional GT boxes."""
    img_rgb = cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(figsize=(12, 16))
    ax.imshow(img_rgb)

    legend_handles: list[patches.Patch] = []

    if gt_boxes is not None and len(gt_boxes) > 0:
        for box in gt_boxes.cpu().numpy():
            x1, y1, x2, y2 = box
            ax.add_patch(
                patches.Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    linewidth=1.5,
                    edgecolor="red",
                    linestyle="--",
                    facecolor="none",
                )
            )
        legend_handles.append(
            patches.Patch(
                edgecolor="red",
                facecolor="none",
                linestyle="--",
                linewidth=1.5,
                label="Ground truth (bbox)",
            )
        )

    has_pred_boxes = False
    has_pred_masks = False

    if result.boxes is not None and len(result.boxes) > 0:
        confs = result.boxes.conf.cpu().numpy()
        keep = confs >= vis_conf
        kept_boxes = result.boxes.xyxy.cpu().numpy()[keep]
        if len(kept_boxes) > 0:
            has_pred_boxes = True
            for box in kept_boxes:
                x1, y1, x2, y2 = box
                ax.add_patch(
                    patches.Rectangle(
                        (x1, y1),
                        x2 - x1,
                        y2 - y1,
                        linewidth=1.5,
                        edgecolor="lime",
                        facecolor="none",
                    )
                )

        if result.masks is not None and result.masks.xy:
            for poly, is_kept in zip(result.masks.xy, keep):
                if is_kept and len(poly) >= 3:
                    has_pred_masks = True
                    ax.add_patch(
                        patches.Polygon(
                            poly,
                            closed=True,
                            linewidth=1.0,
                            edgecolor="blue",
                            facecolor="none",
                        )
                    )

    if has_pred_boxes:
        legend_handles.append(
            patches.Patch(
                edgecolor="lime",
                facecolor="none",
                linewidth=1.5,
                label=f"Prediction bbox (conf >= {vis_conf})",
            )
        )
    if has_pred_masks:
        legend_handles.append(
            patches.Patch(
                edgecolor="blue",
                facecolor="none",
                linewidth=1.0,
                label="Prediction polygon",
            )
        )

    title = Path(result.path).name
    if image_map is not None:
        title = f"{title} - mAP@[.5:.95] = {image_map:.3f}"
    ax.set_title(title, pad=32)

    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=len(legend_handles),
            frameon=True,
            fontsize=11,
        )

    ax.axis("off")
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def select_best_worst_indices(
    per_image_map: list[float],
    n_examples: int,
) -> tuple[list[int], list[int]]:
    """Return indices for the top-n best and bottom-n worst images without overlap."""
    if n_examples <= 0 or not per_image_map:
        return [], []

    scores = np.nan_to_num(np.asarray(per_image_map, dtype=np.float64), nan=-1.0)
    order = np.argsort(scores)
    n = len(order)
    k = min(n_examples, n)

    worst_idx = [int(i) for i in order[:k]]
    best_idx = [int(i) for i in order[-k:][::-1]]

    # Undvik att samma bild sparas som både best och worst vid små dataset
    seen = set(worst_idx)
    best_idx = [i for i in best_idx if i not in seen]
    return best_idx, worst_idx

# %%
"""
Part 2a) Evaluation - Helper Functions
    a) Resolve YOLO label directories alongside image directories.
    b) Convert normalized YOLO polygon annotations to clipped pixel-space xyxy boxes.
    c) Convert Ultralytics results, compute TorchMetrics bbox mAP, and export JSON metrics.
"""


def resolve_labels_dir(images_dir: Path) -> Path | None:
    """Locate the YOLO labels directory corresponding to an images directory, or return None."""
    if images_dir.name == "images":
        candidate = images_dir.parent / "labels"
        if candidate.is_dir():
            return candidate
    candidates = [p for p in images_dir.parent.rglob("labels") if p.is_dir()]
    return sorted(candidates)[0] if candidates else None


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


def compute_detection_stats(results: list, vis_conf: float) -> dict[str, float]:
    """Compute label-free detection statistics at vis_conf (works even without ground truth)."""
    counts, confs, heights = [], [], []
    for res in results:
        if res.boxes is not None and len(res.boxes) > 0:
            c = res.boxes.conf.detach().cpu().numpy()
            keep = c >= vis_conf
            boxes = res.boxes.xyxy.detach().cpu().numpy()[keep]
            counts.append(int(keep.sum()))
            confs.extend(c[keep].tolist())
            heights.extend((boxes[:, 3] - boxes[:, 1]).tolist())
        else:
            counts.append(0)

    return {
        "num_images": len(results),
        "total_detections": int(sum(counts)),
        "mean_detections_per_image": float(np.mean(counts)) if counts else 0.0,
        "mean_confidence": float(np.mean(confs)) if confs else 0.0,
        "median_box_height_px": float(np.median(heights)) if heights else 0.0,
    }


def results_to_tm_preds(results: list) -> list[dict[str, torch.Tensor]]:
    """Convert Ultralytics Results into class-agnostic TorchMetrics bbox prediction dicts."""
    preds: list[dict[str, torch.Tensor]] = []
    for res in results:
        if res.boxes is not None and len(res.boxes) > 0:
            n = len(res.boxes)
            preds.append({
                "boxes": res.boxes.xyxy.detach().cpu().float(),
                "scores": res.boxes.conf.detach().cpu().float(),
                "labels": torch.zeros((n,), dtype=torch.int64),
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
) -> tuple[dict[str, float] | None, list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]], list[float]]:
    """Compute class-agnostic COCO bbox mAP@[0.50:0.95] and per-image mAP if labels exist."""
    labels_dir = resolve_labels_dir(images_dir)
    if labels_dir is None:
        return None, results_to_tm_preds(results), [], []

    targets: list[dict[str, torch.Tensor]] = []
    for res in results:
        stem = Path(res.path).stem
        img_h, img_w = res.orig_img.shape[:2]
        label_path = labels_dir / f"{stem}.txt"
        if not label_path.exists():
            print(f"Warning: Missing label file for {res.path} ({label_path})")
        boxes, _ = load_yolo_polygons_as_xyxy(label_path, img_w=img_w, img_h=img_h)
        targets.append({
            "boxes": boxes,
            "labels": torch.zeros((len(boxes),), dtype=torch.int64),
        })

    preds = results_to_tm_preds(results)

    # Default iou_thresholds=None computes COCO mAP@[0.50:0.95:0.05], map_50, and map_75
    metric = MeanAveragePrecision(iou_type="bbox")
    metric.update(preds, targets)
    raw = metric.compute()

    # Per-image mAP to identify best and worst examples for qualitative analysis
    per_image_map: list[float] = []
    for p, t in zip(preds, targets):
        img_metric = MeanAveragePrecision(iou_type="bbox")
        img_metric.update([p], [t])
        per_image_map.append(float(img_metric.compute()["map"].item()))

    summary = {
        "num_images": len(results),
        "map": float(raw["map"].item()),
        "map_50": float(raw["map_50"].item()),
        "map_75": float(raw["map_75"].item()),
        "mar_100": float(raw["mar_100"].item()),
    }
    return summary, preds, targets, per_image_map


def run_dataset_evaluation(
    model: YOLO,
    images_dir: Path,
    dataset_name: str,
    cfg: AssignmentConfig,
) -> dict[str, object]:
    """Run inference, evaluation, label-free stats, JSON export, and visualizations once."""
    results = predict_dataset(model, images_dir, cfg)
    stats = compute_detection_stats(results, vis_conf=cfg.vis_conf)
    metrics, _, targets, per_image_map = evaluate_yolo_dataset(results, images_dir)

    summary: dict[str, object] = {
        "detection_stats": stats,
        "bbox_map": metrics,
    }
    metrics_path = cfg.outputs_dir / "metrics" / f"{dataset_name}_summary.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    vis_dir = cfg.outputs_dir / "vis"
    if results:
        # Save a clean Part 1 visualization (predictions only) for Bentham
        if dataset_name == "bentham":
            visualize_predictions(
                results[0],
                vis_dir / f"bentham_part1_sample_{Path(results[0].path).stem}.png",
                vis_conf=cfg.vis_conf,
                gt_boxes=None,
                image_map=None,
                dpi=cfg.vis_dpi,
            )

        if cfg.save_all_visualizations:
            for idx, res in enumerate(results):
                stem = Path(res.path).stem
                gt = targets[idx]["boxes"] if targets else None
                visualize_predictions(
                    res,
                    vis_dir / f"{dataset_name}_{idx:02d}_{stem}.png",
                    vis_conf=cfg.vis_conf,
                    gt_boxes=gt,
                    image_map=per_image_map[idx] if per_image_map else None,
                    dpi=cfg.vis_dpi,
                )

        if per_image_map:
            best_indices, worst_indices = select_best_worst_indices(
                per_image_map=per_image_map,
                n_examples=cfg.n_examples,
            )
            for tag, indices in (("best", best_indices), ("worst", worst_indices)):
                for rank, idx in enumerate(indices, start=1):
                    stem = Path(results[idx].path).stem
                    visualize_predictions(
                        results[idx],
                        vis_dir / f"{dataset_name}_{tag}_{rank}_{stem}.png",
                        vis_conf=cfg.vis_conf,
                        gt_boxes=targets[idx]["boxes"],
                        image_map=per_image_map[idx],
                        dpi=cfg.vis_dpi,
                    )
        elif not cfg.save_all_visualizations:
            # Fallback if a dataset has no ground-truth labels
            stem = Path(results[0].path).stem
            visualize_predictions(
                results[0],
                vis_dir / f"{dataset_name}_sample_{stem}.png",
                vis_conf=cfg.vis_conf,
                gt_boxes=None,
                image_map=None,
                dpi=cfg.vis_dpi,
            )

    return summary

# %%
"""
Part 2b & Part 3) Pipeline Entrypoint
    a) Run Bentham evaluation (Part 2b) and Simancas domain-shift evaluation (Part 3) once each.
    b) Delegate inference, mAP calculation, JSON export, and flagged visualizations to helpers.
"""


def main(cfg: AssignmentConfig | None = None) -> dict[str, dict[str, object]]:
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