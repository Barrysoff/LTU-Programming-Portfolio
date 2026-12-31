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
  - Repository (PyTorch): https://github.com/pytorch/pytorch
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
    outputs_dir: Path = Path("output")
    imgsz: int = 1280
    eval_conf: float = 0.001
    vis_conf: float = 0.25
    batch_size: int = 1
    device: str = "0" if torch.cuda.is_available() else "cpu"
    save_all_visualizations: bool = True
    vis_dpi: int = 300
    n_examples: int = 2  # number of best / worst pages to visualise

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


def round_floats(obj: object, ndigits: int = 4) -> object:
    """Recursively round all float values inside dicts and lists."""
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(v, ndigits) for v in obj]
    return obj


# %%
# Part 1) Apply the Model - Helper Functions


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

    seen = set(worst_idx)
    best_idx = [i for i in best_idx if i not in seen]
    return best_idx, worst_idx


# %%
# Part 2a) Evaluation - Helper Functions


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


def compute_detection_stats(results: list, vis_conf: float) -> dict[str, float | int]:
    """Compute detection statistics at vis_conf as well as unfiltered eval_conf counts."""
    vis_counts, eval_counts, confs, heights, rel_heights = [], [], [], [], []
    for res in results:
        img_h = float(res.orig_img.shape[0])
        if res.boxes is not None and len(res.boxes) > 0:
            c = res.boxes.conf.detach().cpu().numpy()
            eval_counts.append(int(len(c)))
            keep = c >= vis_conf
            boxes = res.boxes.xyxy.detach().cpu().numpy()[keep]
            vis_counts.append(int(keep.sum()))
            confs.extend(c[keep].tolist())
            box_h = boxes[:, 3] - boxes[:, 1]
            heights.extend(box_h.tolist())
            if img_h > 0:
                rel_heights.extend((box_h / img_h).tolist())
        else:
            eval_counts.append(0)
            vis_counts.append(0)

    total_vis = int(sum(vis_counts))
    total_eval = int(sum(eval_counts))
    return {
        "num_images": len(results),
        "total_detections_vis_conf": total_vis,
        "mean_detections_per_image_vis_conf": float(np.mean(vis_counts)) if vis_counts else 0.0,
        "total_detections_eval_conf": total_eval,
        "mean_detections_per_image_eval_conf": float(np.mean(eval_counts)) if eval_counts else 0.0,
        "mean_confidence_vis_conf": float(np.mean(confs)) if confs else 0.0,
        "median_box_height_px": float(np.median(heights)) if heights else 0.0,
        "median_rel_line_height": float(np.median(rel_heights)) if rel_heights else 0.0,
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
    vis_conf: float,
) -> tuple[
    dict[str, float | int] | None,
    list[dict[str, torch.Tensor]],
    list[dict[str, torch.Tensor]],
    list[float],
    list[dict[str, float | int | str]],
]:
    """Compute COCO bbox metrics and diagnostic per-image proxies (corpus mAP is primary)."""
    labels_dir = resolve_labels_dir(images_dir)
    preds = results_to_tm_preds(results)
    if labels_dir is None:
        return None, preds, [], [], []

    targets: list[dict[str, torch.Tensor]] = []
    labelled_count = 0
    for res in results:
        stem = Path(res.path).stem
        img_h, img_w = res.orig_img.shape[:2]
        label_path = labels_dir / f"{stem}.txt"
        if label_path.exists():
            labelled_count += 1
        else:
            print(f"Warning: Missing label file for {res.path} ({label_path})")
        boxes, _ = load_yolo_polygons_as_xyxy(label_path, img_w=img_w, img_h=img_h)
        targets.append({
            "boxes": boxes,
            "labels": torch.zeros((len(boxes),), dtype=torch.int64),
        })

    metric = MeanAveragePrecision(iou_type="bbox", max_detection_thresholds=[1, 10, 100])
    metric.update(preds, targets)
    raw = metric.compute()

    # Per-image metrics are diagnostic proxies for ranking best/worst pages, not corpus mAP
    per_image_map: list[float] = []
    per_image_records: list[dict[str, float | int | str]] = []
    for res, p, t in zip(results, preds, targets):
        img_metric = MeanAveragePrecision(iou_type="bbox", max_detection_thresholds=[1, 10, 100])
        img_metric.update([p], [t])
        img_raw = img_metric.compute()
        img_map = float(img_raw["map"].item())
        img_map_50 = float(img_raw["map_50"].item())
        img_map_75 = float(img_raw["map_75"].item())

        gt_count = int(len(t["boxes"]))
        pred_eval_count = int(len(p["scores"]))
        pred_vis_count = int((p["scores"] >= vis_conf).sum().item()) if pred_eval_count else 0

        per_image_map.append(img_map)
        per_image_records.append({
            "image": Path(res.path).name,
            "gt_lines": gt_count,
            "pred_eval_conf": pred_eval_count,
            "pred_vis_conf": pred_vis_count,
            "pred_to_gt_ratio_vis": round(pred_vis_count / gt_count, 4) if gt_count > 0 else 0.0,
            "map": img_map,
            "map_50": img_map_50,
            "map_75": img_map_75,
        })

    per_image_records.sort(key=lambda rec: float(rec["map"]))

    total_gt = int(sum(len(t["boxes"]) for t in targets))
    summary = {
        "num_images": len(results),
        "num_labelled_images": labelled_count,
        "gt_total_lines": total_gt,
        "gt_lines_per_image_mean": total_gt / len(results) if results else 0.0,
        "map": float(raw["map"].item()),
        "map_50": float(raw["map_50"].item()),
        "map_75": float(raw["map_75"].item()),
        "mar_1": float(raw["mar_1"].item()),
        "mar_10": float(raw["mar_10"].item()),
        "mar_100": float(raw["mar_100"].item()),
    }
    return summary, preds, targets, per_image_map, per_image_records


def run_dataset_evaluation(
    model: YOLO,
    images_dir: Path,
    dataset_name: str,
    cfg: AssignmentConfig,
) -> dict[str, object]:
    """Run inference, evaluation, extended stats, JSON export, and visualizations once."""
    results = predict_dataset(model, images_dir, cfg)
    stats = compute_detection_stats(results, vis_conf=cfg.vis_conf)
    metrics, _, targets, per_image_map, per_image_records = evaluate_yolo_dataset(
        results,
        images_dir,
        vis_conf=cfg.vis_conf,
    )

    gt_total = float(metrics["gt_total_lines"]) if metrics else 0.0
    vis_total = float(stats["total_detections_vis_conf"])
    stats["pred_to_gt_ratio_vis_conf"] = (vis_total / gt_total) if gt_total > 0 else 0.0

    summary: dict[str, object] = round_floats(
        {
            "metadata": {
                "dataset": dataset_name,
                "device": cfg.device,
                "imgsz": cfg.imgsz,
                "eval_conf": cfg.eval_conf,
                "vis_conf": cfg.vis_conf,
            },
            "detection_stats": stats,
            "bbox_map": metrics,
            "per_image_metrics": per_image_records,
        },
        ndigits=4,
    )
    metrics_path = cfg.outputs_dir / "metrics" / f"{dataset_name}_summary.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    vis_dir = cfg.outputs_dir / "vis"
    if results:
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
# Part 2b & Part 3) Pipeline Entrypoint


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


if __name__ == "__main__":
    summary = main()
    print(json.dumps(summary, indent=2))