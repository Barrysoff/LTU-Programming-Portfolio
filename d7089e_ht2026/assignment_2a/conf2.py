# %%
"""
Course D7089E Document Analysis and Recognition
Assignment 2 Option A - Low-confidence debug visualization (conf=0.001)

- Purpose: Run YOLO26n inference at conf=0.001 without default text labels,
           overlay predicted bounding boxes (and optional segmentation masks)
           together with dashed red YOLO ground-truth bounding boxes, and
           draw a resolution-scaled "GT | Pred" count badge.
- Data: "model_weights.pt" (YOLO26n pre-trained on Bentham, imgsz=1280),
        selected Bentham test pages (best/worst) and Simancas domain-shift
        pages resolved relative to the project root.
- Tools: numpy, opencv (cv2), ultralytics
- Usage: python conf2.py [--weights ...] [--images ...] [--labels ...]
                         [--out-dir output] [--imgsz 1280] [--iou 0.7]
                         [--max-det 1000] [--masks]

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
- Ultralytics YOLO
  - Repository: https://github.com/ultralytics/ultralytics
  - Documentation: https://docs.ultralytics.com/modes/predict
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run inference at conf=0.001 without labels and draw GT bounding boxes "
            "from YOLO labels for one or more images."
        )
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("data/model_weights.pt"),
        help="Relative path to trained model weights (default: data/model_weights.pt).",
    )
    parser.add_argument(
        "--images",
        type=Path,
        nargs="+",
        default=[
            Path("data/extracted/bentham_test/bentham_test/images/115_111_004.jpg"),
            Path("data/extracted/bentham_test/bentham_test/images/097_186_001.jpg"),
            Path("data/extracted/simancas_test/simancas_test/images/AGS_CCA_CED_0298_0304.jpg"),
            Path("data/extracted/simancas_test/simancas_test/images/CCA_CED_0040_0011.jpg"),
        ],
        help="Relative paths to target images (e.g., Bentham and Simancas pages).",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        nargs="*",
        default=None,
        help="Optional explicit YOLO .txt label paths matching --images (defaults to ../labels/<stem>.txt).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output"),
        help="Directory where output visualizations are saved (relative to project root).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="Inference image size.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.7,
        help="NMS IoU threshold.",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=1000,
        help="Maximum detections per image passed to Ultralytics predict().",
    )
    parser.add_argument(
        "--masks",
        action="store_true",
        help="Draw segmentation masks as a semi-transparent overlay.",
    )
    return parser.parse_args()


def resolve_project_path(path: Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT if it is not already absolute."""
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_yolo_gt_boxes(label_path: Path, width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Load ground-truth bounding boxes from a YOLO label file (.txt).

    Supports both bounding-box and polygon-segmentation label rows.
    """
    boxes: list[tuple[int, int, int, int]] = []
    if not label_path.exists():
        return boxes

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue

        coords = np.array([float(v) for v in parts[1:]], dtype=np.float32)
        if len(parts) == 5:
            cx, cy, w, h = coords
            x1 = int(round((cx - w / 2.0) * width))
            y1 = int(round((cy - h / 2.0) * height))
            x2 = int(round((cx + w / 2.0) * width))
            y2 = int(round((cy + h / 2.0) * height))
        else:
            # Segmentation polygon: derive enclosing bounding box from (x, y) pairs
            xs = coords[0::2] * width
            ys = coords[1::2] * height
            x1 = int(np.floor(xs.min()))
            y1 = int(np.floor(ys.min()))
            x2 = int(np.ceil(xs.max()))
            y2 = int(np.ceil(ys.max()))

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width - 1, x2), min(height - 1, y2)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))

    return boxes


def draw_dashed_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 14,
    gap_len: int = 8,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2

    def draw_seg(a: tuple[int, int], b: tuple[int, int]) -> None:
        ax, ay = a
        bx, by = b
        dist = float(np.hypot(bx - ax, by - ay))
        if dist == 0:
            return
        dx, dy = (bx - ax) / dist, (by - ay) / dist
        pos = 0.0
        while pos < dist:
            start = pos
            end = min(pos + dash_len, dist)
            p_start = (int(round(ax + dx * start)), int(round(ay + dy * start)))
            p_end = (int(round(ax + dx * end)), int(round(ay + dy * end)))
            cv2.line(img, p_start, p_end, color, thickness)
            pos += dash_len + gap_len

    draw_seg((x1, y1), (x2, y1))
    draw_seg((x2, y1), (x2, y2))
    draw_seg((x2, y2), (x1, y2))
    draw_seg((x1, y2), (x1, y1))


def draw_count_banner(img: np.ndarray, gt_count: int, pred_count: int) -> None:
    """Draw a compact summary badge in the top-left corner with GT and prediction counts."""
    text = f"GT: {gt_count} | Pred: {pred_count}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    height, width = img.shape[:2]

    # Scale font relative to image resolution so it remains legible on high-res pages
    font_scale = max(0.9, min(width, height) / 1400.0)
    thickness = max(2, int(round(font_scale * 2.2)))
    pad_x = int(round(18 * font_scale))
    pad_y = int(round(12 * font_scale))
    margin = int(round(16 * font_scale))

    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    box_x1 = margin
    box_y1 = margin
    box_x2 = min(width - margin, box_x1 + text_w + 2 * pad_x)
    box_y2 = min(height - margin, box_y1 + text_h + baseline + 2 * pad_y)

    overlay = img.copy()
    cv2.rectangle(overlay, (box_x1, box_y1), (box_x2, box_y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.78, img, 0.22, 0, dst=img)
    cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), (240, 240, 240), 2)

    text_x = box_x1 + pad_x
    text_y = box_y1 + pad_y + text_h
    cv2.putText(img, text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def resolve_label_paths(images: list[Path], labels: list[Path] | None) -> list[Path]:
    """Resolve matching YOLO label paths for each input image."""
    if not labels:
        return [img.parent.parent / "labels" / f"{img.stem}.txt" for img in images]
    if len(labels) != len(images):
        raise ValueError(
            f"--labels count ({len(labels)}) must match --images count ({len(images)})."
        )
    return labels


def process_image(
    model: YOLO,
    image_path: Path,
    label_path: Path,
    out_dir: Path,
    imgsz: int,
    iou: float,
    max_det: int,
    draw_masks: bool,
) -> Path:
    """Run inference for one image and save clean predictions + GT boxes."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    height, width = img.shape[:2]

    result = model.predict(
        source=str(image_path),
        imgsz=imgsz,
        conf=0.001,
        iou=iou,
        max_det=max_det,
        save=False,
        verbose=False,
    )[0]

    # 1. Optional segmentation masks without text labels
    if draw_masks and result.masks is not None:
        overlay = img.copy()
        for poly in result.masks.xy:
            if len(poly) >= 3:
                pts = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(overlay, [pts], (255, 0, 0))
        img = cv2.addWeighted(overlay, 0.22, img, 0.78, 0)

    # 2. Predicted bounding boxes (solid blue)
    pred_count = 0
    if result.boxes is not None:
        pred_boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        pred_count = len(pred_boxes)
        for x1, y1, x2, y2 in pred_boxes:
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)

    # 3. Ground-truth bounding boxes (dashed red)
    gt_boxes = load_yolo_gt_boxes(label_path, width, height)
    for box in gt_boxes:
        draw_dashed_rect(img, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), thickness=2)

    # 4. Summary badge in top-left corner
    draw_count_banner(img, gt_count=len(gt_boxes), pred_count=pred_count)

    save_dir = out_dir / f"{image_path.stem}_conf_0001_gt"
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / f"{image_path.stem}_gt_pred.jpg"

    if not cv2.imwrite(str(out_path), img):
        raise RuntimeError(f"Failed to write output image: {out_path}")

    print(f"Saved {out_path} (GT boxes: {len(gt_boxes)}, Pred boxes: {pred_count})")
    return out_path


def main() -> None:
    args = parse_args()

    weights_path = resolve_project_path(args.weights)
    image_paths = [resolve_project_path(p) for p in args.images]
    out_dir = resolve_project_path(args.out_dir)
    explicit_labels = [resolve_project_path(p) for p in args.labels] if args.labels else None

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    label_paths = resolve_label_paths(image_paths, explicit_labels)
    model = YOLO(str(weights_path))

    for image_path, label_path in zip(image_paths, label_paths):
        process_image(
            model=model,
            image_path=image_path,
            label_path=label_path,
            out_dir=out_dir,
            imgsz=args.imgsz,
            iou=args.iou,
            max_det=args.max_det,
            draw_masks=args.masks,
        )


if __name__ == "__main__":
    main()