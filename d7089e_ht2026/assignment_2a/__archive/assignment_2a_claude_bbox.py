# %%
"""
Course D7089E Document Analysis and Recognition
Assignment 2 Option A - Text line segmentation and domain shift with YOLO26n

Author: Mattias Westermark
Note: Gemini has been used as a programming partner, tutor, and a sounding board.
(Library references: keep the list from the original header.)
"""
from __future__ import annotations

# %%
# Part 0) Setup and configuration
import json
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchmetrics.detection import MeanAveragePrecision
from ultralytics import YOLO

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


@dataclass(frozen=True)
class Config:
    data_dir: Path = Path("data")
    outputs_dir: Path = Path("output_claude_bbox")
    imgsz: int = 1280            # model was trained at 1280 px
    conf_eval: float = 0.001     # low threshold -> full precision/recall curve for mAP
    conf_vis: float = 0.25       # threshold only for drawing / counting lines
    max_det: int = 100           # matches torchmetrics' largest max_detection_threshold
    batch_size: int = 1
    device: str = "auto"         # "auto" = GPU if available, else CPU; or "cuda:0", "cpu"
    half: bool = False           # FP16 inference on GPU (faster, slightly different scores)
    class_agnostic: bool = True  # single class "text line"
    n_examples: int = 2          # number of best / worst pages to visualise
    save_all_vis: bool = True    # save an overlay for every page
    vis_dpi: int = 300

    @property
    def weights_path(self) -> Path:
        return self.data_dir / "model_weights.pt"

    def zip_path(self, name: str) -> Path:
        return self.data_dir / f"{name}_test.zip"

    def extract_dir(self, name: str) -> Path:
        return self.data_dir / "extracted" / f"{name}_test"


@dataclass
class Page:
    """Lightweight per-page record (no image kept in memory)."""
    path: Path
    height: int
    width: int
    pred_boxes: torch.Tensor
    pred_scores: torch.Tensor
    pred_labels: torch.Tensor
    pred_polys: list[np.ndarray] = field(default_factory=list)
    gt_boxes: torch.Tensor | None = None
    gt_labels: torch.Tensor | None = None
    gt_polys: list[np.ndarray] = field(default_factory=list)


# %%
# Part 1) Apply the model

def select_device(preference: str = "auto") -> str:
    """Prefer CUDA GPU, then Apple MPS, then CPU. An explicit preference is respected."""
    if preference != "auto":
        if preference.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"Device '{preference}' requested, but CUDA is not available")
        return preference
    if torch.cuda.is_available():
        device = "cuda:0"
        print(f"Using GPU: {torch.cuda.get_device_name(0)} "
              f"(CUDA {torch.version.cuda}, torch {torch.__version__})")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
        print("Using Apple MPS")
    else:
        device = "cpu"
        print("CUDA not available - running on CPU")
    return device


def find_images(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)


def extract_if_needed(archive: Path, target: Path) -> Path:
    if not find_images(target):
        if not archive.exists():
            raise FileNotFoundError(f"Archive not found: {archive}")
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
    return target


def load_model(weights: Path) -> YOLO:
    """Part 1a+b.

    YOLO(<checkpoint.pt>) builds a fresh YOLO26n graph from the architecture yaml stored
    in the checkpoint and loads the trained weights into it. Building from 'yolo26n.yaml'
    and calling .load() instead would silently skip the detection head if the number of
    classes differs (80 in the yaml vs. 1 here).
    """
    if not weights.exists():
        raise FileNotFoundError(f"Model weights not found at {weights}")
    model = YOLO(str(weights))
    print(f"Loaded {weights.name}: task={model.task}, classes={model.names}")
    return model


def load_gt(label_path: Path, w: int, h: int):
    """YOLO polygons 'cls x1 y1 ... xn yn' (normalised) -> pixel polygons + xyxy boxes."""
    scale = np.array([w, h], dtype=np.float32)
    polys, boxes, labels = [], [], []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 7 or len(parts) % 2 == 0:   # class + >= 3 complete (x, y) pairs
            continue
        pts = np.asarray(parts[1:], dtype=np.float32).reshape(-1, 2) * scale
        pts = np.clip(pts, 0.0, scale)
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)                     # minimal axis-aligned bounding rectangle
        if x2 > x1 and y2 > y1:
            polys.append(pts)
            boxes.append([x1, y1, x2, y2])
            labels.append(int(float(parts[0])))
    return (polys,
            torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            torch.tensor(labels, dtype=torch.int64))


def run_inference(model: YOLO, images: list[Path], labels_by_stem: dict[str, Path],
                  cfg: Config) -> list[Page]:
    """Part 1d. Streams results and keeps only CPU tensors, so memory stays bounded."""
    pages: list[Page] = []
    for res in model.predict(source=[str(p) for p in images], imgsz=cfg.imgsz,
                             conf=cfg.conf_eval, max_det=cfg.max_det,
                             batch=cfg.batch_size, stream=True, verbose=False,
                             device=cfg.device,
                             half=cfg.half and cfg.device.startswith("cuda")):
        h, w = res.orig_shape
        b = res.boxes
        page = Page(
            path=Path(res.path), height=h, width=w,
            pred_boxes=b.xyxy.cpu().float(),
            pred_scores=b.conf.cpu().float(),
            pred_labels=b.cls.cpu().long(),
            pred_polys=[p.copy() for p in res.masks.xy] if res.masks is not None else [],
        )
        label_file = labels_by_stem.get(page.path.stem)
        if label_file is not None:
            page.gt_polys, page.gt_boxes, page.gt_labels = load_gt(label_file, w, h)
        pages.append(page)
    return pages


def visualize(page: Page, save_path: Path, cfg: Config, title: str = "") -> None:
    """Part 1e / Part 2: image + predictions (green) + ground truth (red, dashed)."""
    img = cv2.cvtColor(cv2.imread(str(page.path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(10, 10 * page.height / page.width))
    ax.imshow(img)

    if page.gt_boxes is not None:
        for x1, y1, x2, y2 in page.gt_boxes.tolist():
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.2,
                                           edgecolor="red", linestyle="--", facecolor="none"))
    keep = page.pred_scores >= cfg.conf_vis
    for x1, y1, x2, y2 in page.pred_boxes[keep].tolist():
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.2,
                                       edgecolor="lime", facecolor="none"))
    for poly, k in zip(page.pred_polys, keep.tolist()):
        if k and len(poly) >= 3:
            ax.add_patch(patches.Polygon(poly, closed=True, linewidth=0.8,
                                         edgecolor="cyan", facecolor="none"))

    handles = [patches.Patch(edgecolor="lime", facecolor="none",
                             label=f"Prediction (conf ≥ {cfg.conf_vis})")]
    if page.gt_boxes is not None:
        handles.append(patches.Patch(edgecolor="red", facecolor="none",
                                     linestyle="--", label="Ground truth"))
    ax.legend(handles=handles, loc="upper right")
    ax.set_title(title or page.path.name)
    ax.axis("off")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=cfg.vis_dpi)
    plt.close(fig)


# %%
# Part 2) Evaluate the model

def to_torchmetrics(page: Page, cfg: Config):
    pred_lbl = torch.zeros_like(page.pred_labels) if cfg.class_agnostic else page.pred_labels
    gt_lbl = torch.zeros_like(page.gt_labels) if cfg.class_agnostic else page.gt_labels
    return ({"boxes": page.pred_boxes, "scores": page.pred_scores, "labels": pred_lbl},
            {"boxes": page.gt_boxes, "labels": gt_lbl})


def compute_map(pages: list[Page], cfg: Config) -> dict[str, float]:
    # Default IoU thresholds = 0.50:0.05:0.95 -> 'map' is mAP@[.5:.95];
    # map_50 and map_75 are reported separately.
    metric = MeanAveragePrecision(iou_type="bbox")
    for p in pages:
        pred, tgt = to_torchmetrics(p, cfg)
        metric.update([pred], [tgt])
    r = metric.compute()
    keys = ("map", "map_50", "map_75", "mar_1", "mar_10", "mar_100")
    return {k: round(float(r[k]), 4) for k in keys}


def rank_pages(pages: list[Page], cfg: Config) -> list[tuple[float, Page]]:
    """Per-page mAP@[.5:.95], sorted worst -> best (for good/bad examples)."""
    scored = [(compute_map([p], cfg)["map"], p) for p in pages if p.gt_boxes.numel() > 0]
    return sorted(scored, key=lambda t: t[0])


def detection_stats(pages: list[Page], conf: float) -> dict[str, float]:
    """Label-free statistics, useful for domain shift even without ground truth."""
    keep = [p.pred_scores >= conf for p in pages]
    n_det = [int(k.sum()) for k in keep]
    scores = torch.cat([p.pred_scores[k] for p, k in zip(pages, keep)])
    rel_h = torch.cat([((p.pred_boxes[:, 3] - p.pred_boxes[:, 1]) / p.height)[k]
                       for p, k in zip(pages, keep)])
    stats = {
        "detections_per_page_mean": round(float(np.mean(n_det)), 2),
        "mean_confidence": round(float(scores.mean()), 4) if scores.numel() else 0.0,
        "median_rel_line_height": round(float(rel_h.median()), 4) if rel_h.numel() else 0.0,
    }
    gt_counts = [len(p.gt_boxes) for p in pages if p.gt_boxes is not None]
    if gt_counts:
        stats["gt_lines_per_page_mean"] = round(float(np.mean(gt_counts)), 2)
    return stats


def evaluate_dataset(model: YOLO, name: str, cfg: Config) -> dict:
    root = extract_if_needed(cfg.zip_path(name), cfg.extract_dir(name))
    images = find_images(root)
    if not images:
        raise FileNotFoundError(f"No images found under {root}")
    labels_by_stem = {p.stem: p for p in root.rglob("*.txt")}

    pages = run_inference(model, images, labels_by_stem, cfg)
    labelled = [p for p in pages if p.gt_boxes is not None]
    if len(labelled) < len(pages):
        print(f"[{name}] warning: {len(pages) - len(labelled)} image(s) without ground truth")

    summary: dict = {"num_images": len(pages), "num_labelled": len(labelled),
                     "device": cfg.device, **detection_stats(pages, cfg.conf_vis)}
    vis_dir = cfg.outputs_dir / "vis" / name

    # Per-page scores first, so they can be shown in every title
    ranked = rank_pages(labelled, cfg) if labelled else []
    page_map = {p.path: s for s, p in ranked}

    if cfg.save_all_vis:
        for idx, p in enumerate(pages):
            s = page_map.get(p.path)
            title = p.path.name if s is None else f"{p.path.name} - mAP@[.5:.95] = {s:.3f}"
            visualize(p, vis_dir / "all" / f"{name}_{idx:02d}_{p.path.stem}.png", cfg, title=title)
        print(f"[{name}] saved {len(pages)} visualizations to {vis_dir / 'all'}")
    else:
        visualize(pages[0], vis_dir / f"{name}_sample.png", cfg)

    if labelled:
        summary.update(compute_map(labelled, cfg))
        summary["per_page_map"] = {p.path.name: s for s, p in ranked}
        for tag, chunk in (("worst", ranked[:cfg.n_examples]),
                           ("best", ranked[-cfg.n_examples:])):
            for s, p in chunk:
                visualize(p, vis_dir / f"{name}_{tag}_{p.path.stem}.png", cfg,
                          title=f"{p.path.name} - mAP@[.5:.95] = {s:.3f}")

    out = cfg.outputs_dir / "metrics" / f"{name}_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# %%
# Part 2 + Part 3) Pipeline

def main(cfg: Config | None = None) -> dict[str, dict]:
    cfg = cfg or Config()
    cfg = replace(cfg, device=select_device(cfg.device))   # resolve "auto" once
    model = load_model(cfg.weights_path)
    return {name: evaluate_dataset(model, name, cfg) for name in ("bentham", "simancas")}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))