from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kör engångsprediktion med conf=0.001 på 115_111_004.jpg utan etiketter."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("C:\\Users\\matti\\Projects\\LTU-Programming-Portfolio\\d7089e_ht2026\\assignment_2a\\data\\model_weights.pt"),
        help="Sökväg till tränade vikter (t.ex. best.pt).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=Path("C:\\Users\\matti\\Projects\\LTU-Programming-Portfolio\\d7089e_ht2026\\assignment_2a\\data\\extracted\\bentham_test\\bentham_test\\images\\115_111_004.jpg"),
        help="Sökväg till målbilden.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output_debug_conf"),
        help="Katalog där debug-bilden sparas.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="Bildstorlek vid inferens.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.7,
        help="NMS IoU-tröskel.",
    )
    parser.add_argument(
        "--boxes-only",
        action="store_true",
        help="Dölj segmenteringsmasker vid ritning och visa bara bounding boxes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Hittar inte viktfil: {args.weights}")
    if not args.image.exists():
        raise FileNotFoundError(f"Hittar inte bildfil: {args.image}")

    save_dir = args.out_dir / f"{args.image.stem}_conf_0001"
    save_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(args.weights))
    results = model.predict(
        source=str(args.image),
        imgsz=args.imgsz,
        conf=0.001,
        iou=args.iou,
        save=False,
        verbose=False,
    )

    result = results[0]
    plotted = result.plot(
        boxes=True,
        masks=not args.boxes_only,
        labels=False,
    )

    out_path = save_dir / args.image.name
    if not cv2.imwrite(str(out_path), plotted):
        raise RuntimeError(f"Kunde inte spara bild till: {out_path}")

    det_count = len(result.boxes) if result.boxes is not None else 0
    print(f"Sparade {out_path} ({det_count} detektioner vid conf=0.001)")


if __name__ == "__main__":
    main()