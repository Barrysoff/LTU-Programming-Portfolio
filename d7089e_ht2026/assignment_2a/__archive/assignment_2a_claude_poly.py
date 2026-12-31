# %%
"""
Course D7089E Document Analysis and Recognition
Assignment 2 Option A - Text line segmentation and domain shift with YOLO26n
Variant: evaluation on polygons (instance masks) instead of bounding boxes.

Author: Mattias Westermark
Note: Gemini and Claude have been used as programming partners, tutors, and sounding boards.
(Library references: keep the list from the original header.)
"""
from __future__ import annotations

# %%
# Part 0) Setup and configuration
import json
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchmetrics.detection import MeanAveragePrecision
from ultralytics import YOLO

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
METRIC_KEYS = ("map", "map_50", "map_75", "mar_1", "mar_10", "mar_100")


@dataclass(frozen=True)
class Config:
    data_dir: Path = Path("data")
    outputs_dir: Path = Path("output_claude_polygon")
    imgsz: int = 1280          # model was trained at 1280 px
    conf_eval: float = 0.001   # low threshold -> full precision/recall curve for mAP
    conf_vis: float = 0.25     # threshold only for drawing / counting lines
    max_det: int = 100         # matches torchmetrics' largest max_detection_threshold
    batch_size: int = 1
    device: str = "auto"       # "auto" = GPU if available, else CPU; or "cuda:0", "cpu"
    half: bool = False         # FP16 inference on GPU (faster, slightly different scores)   
    mask_scale: float = 0.5    # rasterisation scale for masks (1.0 = exact, more RAM)
    also_bbox: bool = True     # additionally report bbox mAP (boxes derived from polygons)
    n_examples: int = 2        # number of best / worst pages to visualise
    save_all_vis: bool = True  # save an overlay for every page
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
    """Per-page record with polygons only (no image or dense masks kept in memory).
    Single class ("text line"), so class labels are not stored."""
    path: Path
    height: int
    width: int
    pred_polys: list[np.ndarray]           # pixel coordinates, shape (k, 2)
    pred_scores: torch.Tensor              # one score per polygon
    gt_polys: list[np.ndarray] | None = None


# %%
# Part 1) Apply the model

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


def load_model(weights: Path) -> YOLO:
    """Part 1a+b.

    YOLO(<checkpoint.pt>) builds a fresh YOLO26n graph from the architecture yaml stored
    in the checkpoint and loads the trained weights into it.
    """
    if not weights.exists():
        raise FileNotFoundError(f"Model weights not found at {weights}")
    model = YOLO(str(weights))
    print(f"Loaded {weights.name}: task={model.task}, classes={model.names}")
    if model.task != "segment":
        raise ValueError(f"Polygon evaluation needs a segmentation model, got task='{model.task}'")
    return model


def load_gt_polygons(label_path: Path, w: int, h: int) -> list[np.ndarray]:
    """YOLO polygons 'cls x1 y1 ... xn yn' (normalised) -> pixel polygons."""
    scale = np.array([w, h], dtype=np.float32)
    polys: list[np.ndarray] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 7 or len(parts) % 2 == 0:   # class + >= 3 complete (x, y) pairs
            continue
        pts = np.asarray(parts[1:], dtype=np.float32).reshape(-1, 2) * scale
        pts = np.clip(pts, 0.0, scale)
        if cv2.contourArea(pts) > 0:                # skip degenerate polygons
            polys.append(pts)
    return polys


def run_inference(model: YOLO, images: list[Path], labels_by_stem: dict[str, Path],
                  cfg: Config) -> list[Page]:
    """Part 1d. Streams results and keeps only polygons + scores."""
    pages: list[Page] = []
    for res in model.predict(source=[str(p) for p in images], imgsz=cfg.imgsz,
                             conf=cfg.conf_eval, max_det=cfg.max_det,
                             batch=cfg.batch_size, stream=True, verbose=False):
        h, w = res.orig_shape
        polys, scores = [], []
        if res.masks is not None:
            # masks.xy: polygons in original-image pixel coordinates, aligned with boxes
            for poly, score in zip(res.masks.xy, res.boxes.conf.cpu().tolist()):
                if len(poly) >= 3:
                    polys.append(np.asarray(poly, dtype=np.float32).copy())
                    scores.append(score)
        page = Page(path=Path(res.path), height=h, width=w, pred_polys=polys,
                    pred_scores=torch.tensor(scores, dtype=torch.float32))
        label_file = labels_by_stem.get(page.path.stem)
        if label_file is not None:
            page.gt_polys = load_gt_polygons(label_file, w, h)
        pages.append(page)
    return pages


def visualize(page: Page, save_path: Path, cfg: Config, title: str = "") -> None:
    """Part 1e / Part 2: image + predicted polygons (green) + ground truth (red, dashed)."""
    img = cv2.cvtColor(cv2.imread(str(page.path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(10, 10 * page.height / page.width))
    ax.imshow(img)

    for poly in page.gt_polys or []:
        ax.add_patch(patches.Polygon(poly, closed=True, linewidth=1.2, edgecolor="red",
                                     linestyle="--", facecolor="none"))
    for poly, s in zip(page.pred_polys, page.pred_scores.tolist()):
        if s >= cfg.conf_vis:
            ax.add_patch(patches.Polygon(poly, closed=True, linewidth=1.0, edgecolor="lime",
                                         facecolor=(0.0, 1.0, 0.0, 0.12)))

    handles = [patches.Patch(edgecolor="lime", facecolor=(0.0, 1.0, 0.0, 0.12),
                             label=f"Prediction (conf ≥ {cfg.conf_vis})")]
    if page.gt_polys is not None:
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
# Part 2) Evaluate the model on polygons

def rasterize(polys: list[np.ndarray], h: int, w: int, scale: float) -> torch.Tensor:
    """Polygons -> boolean masks of shape (N, H*scale, W*scale)."""
    hs, ws = max(1, round(h * scale)), max(1, round(w * scale))
    masks = np.zeros((len(polys), hs, ws), dtype=np.uint8)
    for i, poly in enumerate(polys):
        cv2.fillPoly(masks[i], [np.round(poly * scale).astype(np.int32)], 1)
    return torch.from_numpy(masks.view(np.bool_))


def polys_to_boxes(polys: list[np.ndarray]) -> torch.Tensor:
    """Minimal axis-aligned bounding rectangle of each polygon (for the bbox comparison)."""
    if not polys:
        return torch.zeros((0, 4), dtype=torch.float32)
    return torch.tensor(np.array([np.concatenate([p.min(axis=0), p.max(axis=0)]) for p in polys]),
                        dtype=torch.float32)


def tm_mask_inputs(page: Page, cfg: Config):
    """TorchMetrics inputs for iou_type='segm' (class-agnostic)."""
    n_pred, n_gt = len(page.pred_polys), len(page.gt_polys)
    pred = {"masks": rasterize(page.pred_polys, page.height, page.width, cfg.mask_scale),
            "scores": page.pred_scores,
            "labels": torch.zeros(n_pred, dtype=torch.int64)}
    tgt = {"masks": rasterize(page.gt_polys, page.height, page.width, cfg.mask_scale),
           "labels": torch.zeros(n_gt, dtype=torch.int64)}
    return pred, tgt


def summarize(metric: MeanAveragePrecision, prefix: str) -> dict[str, float]:
    r = metric.compute()
    return {f"{prefix}_{k}": round(float(r[k]), 4) for k in METRIC_KEYS}


def evaluate_polygons(pages: list[Page], cfg: Config) -> tuple[dict, dict[Path, float]]:
    """Mask mAP over all pages plus per-page mask mAP@[.5:.95].

    Default IoU thresholds 0.50:0.05:0.95 -> 'map' is mAP@[.5:.95];
    map_50 and map_75 are reported separately. Each page is rasterised once, fed to the
    metrics (stored internally as RLE), then discarded, which keeps RAM bounded.
    """
    segm = MeanAveragePrecision(iou_type="segm")
    bbox = MeanAveragePrecision(iou_type="bbox") if cfg.also_bbox else None
    per_page: dict[Path, float] = {}

    for p in pages:
        pred, tgt = tm_mask_inputs(p, cfg)
        segm.update([pred], [tgt])
        if p.gt_polys:
            single = MeanAveragePrecision(iou_type="segm")
            single.update([pred], [tgt])
            per_page[p.path] = round(float(single.compute()["map"]), 4)
        if bbox is not None:
            bbox.update([{"boxes": polys_to_boxes(p.pred_polys), "scores": pred["scores"],
                          "labels": pred["labels"]}],
                        [{"boxes": polys_to_boxes(p.gt_polys), "labels": tgt["labels"]}])
        del pred, tgt

    summary = summarize(segm, "segm")
    if bbox is not None:
        summary.update(summarize(bbox, "bbox"))
    return summary, per_page


def detection_stats(pages: list[Page], conf: float) -> dict[str, float]:
    """Label-free statistics, useful for domain shift even without ground truth."""
    n_det, scores, rel_h = [], [], []
    for p in pages:
        keep = [i for i, s in enumerate(p.pred_scores.tolist()) if s >= conf]
        n_det.append(len(keep))
        scores += [float(p.pred_scores[i]) for i in keep]
        rel_h += [float(p.pred_polys[i][:, 1].max() - p.pred_polys[i][:, 1].min()) / p.height
                  for i in keep]
    stats = {
        "detections_per_page_mean": round(float(np.mean(n_det)), 2) if n_det else 0.0,
        "mean_confidence": round(float(np.mean(scores)), 4) if scores else 0.0,
        "median_rel_line_height": round(float(np.median(rel_h)), 4) if rel_h else 0.0,
    }
    gt_counts = [len(p.gt_polys) for p in pages if p.gt_polys is not None]
    if gt_counts:
        stats["gt_lines_per_page_mean"] = round(float(np.mean(gt_counts)), 2)
    return stats


def _title(page: Page, score: float | None) -> str:
    return page.path.name if score is None else f"{page.path.name} - mask mAP@[.5:.95] = {score:.3f}"


def evaluate_dataset(model: YOLO, name: str, cfg: Config) -> dict:
    root = extract_if_needed(cfg.zip_path(name), cfg.extract_dir(name))
    images = find_images(root)
    if not images:
        raise FileNotFoundError(f"No images found under {root}")
    labels_by_stem = {p.stem: p for p in root.rglob("*.txt")}

    pages = run_inference(model, images, labels_by_stem, cfg)
    labelled = [p for p in pages if p.gt_polys is not None]
    if len(labelled) < len(pages):
        print(f"[{name}] warning: {len(pages) - len(labelled)} image(s) without ground truth")

    summary: dict = {"num_images": len(pages), "num_labelled": len(labelled),
                     **detection_stats(pages, cfg.conf_vis)}

    page_map: dict[Path, float] = {}
    if labelled:
        metrics, page_map = evaluate_polygons(labelled, cfg)
        summary.update(metrics)
        ranked_items = sorted(page_map.items(), key=lambda kv: kv[1])
        summary["per_page_segm_map"] = {path.name: s for path, s in ranked_items}

    # Visualizations
    vis_dir = cfg.outputs_dir / "vis" / name
    if cfg.save_all_vis:
        for idx, p in enumerate(pages):
            visualize(p, vis_dir / "all" / f"{name}_{idx:02d}_{p.path.stem}.png", cfg,
                      title=_title(p, page_map.get(p.path)))
        print(f"[{name}] saved {len(pages)} visualizations to {vis_dir / 'all'}")
    else:
        visualize(pages[0], vis_dir / f"{name}_sample.png", cfg,
                  title=_title(pages[0], page_map.get(pages[0].path)))

    # Best / worst examples (worst -> best)
    by_path = {p.path: p for p in pages}
    ranked = sorted(page_map.items(), key=lambda kv: kv[1])
    for tag, chunk in (("worst", ranked[:cfg.n_examples]), ("best", ranked[-cfg.n_examples:])):
        for path, s in chunk:
            p = by_path[path]
            visualize(p, vis_dir / f"{name}_{tag}_{p.path.stem}.png", cfg, title=_title(p, s))

    out = cfg.outputs_dir / "metrics" / f"{name}_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# %%
# Part 2 + Part 3) Pipeline

def main(cfg: Config | None = None) -> dict[str, dict]:
    cfg = cfg or Config()
    cfg = replace(cfg, device=select_device(cfg.device))
    model = load_model(cfg.weights_path)
    return {name: evaluate_dataset(model, name, cfg) for name in ("bentham", "simancas")}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))