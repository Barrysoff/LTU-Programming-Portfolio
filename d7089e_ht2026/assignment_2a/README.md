> **Note:** This README was drafted with the assistance of AI (Gemini) and reviewed by the author.

# D7089E – Assignment 2 (Option A): Text Line Segmentation & Domain Shift

**Author:** Mattias Westermark

**Course:** D7089E Document Analysis and Recognition (HT 2026)

**Model:** YOLO26n (`model_weights.pt`, pre-trained on Bentham at `imgsz=1280`)

## Overview

This repository contains the code and evaluation pipeline for historical text line segmentation using a pre-trained YOLO26n model:

* **Part 1:** Inference and visualization of predicted bounding boxes and polygons on the Bentham test set.

* **Part 2:** Quantitative evaluation (`mAP@0.50`, `mAP@0.75`, `mAP@[0.50:0.95]`) and qualitative best/worst-page analysis on Bentham (33 pages).

* **Part 3:** Domain-shift evaluation and discussion on the Simancas dataset (3 pages).

## Project Structure

```
assignment_2a/
├── assignment_2a.py          # Main evaluation & visualization pipeline
├── conf2.py                  # Low-confidence debug visualization (conf=0.001)
├── README.md                 # Project overview & run instructions
├── data/                     # Input data (not tracked in output)
│   ├── model_weights.pt
│   ├── bentham_test.zip
│   ├── simancas_test.zip
│   └── extracted/            # Auto-extracted archives
└── output/                   # Generated artifacts
    ├── metrics/              # JSON summaries (rounded to 4 decimals)
    │   ├── bentham_summary.json
    │   └── simancas_summary.json
    └── vis/                  # Visualizations (conf >= 0.25) and debug images

```

## Setup & Usage

### Prerequisites

Install the required Python packages:

```
pip install numpy opencv-python matplotlib torch torchmetrics ultralytics

```

### 1. Run the Main Pipeline

Extracts archives if needed, runs inference at `eval_conf=0.001`, computes TorchMetrics COCO bbox metrics, exports 4-decimal JSON summaries, and saves visualizations filtered at `vis_conf=0.25`:

```
python assignment_2a.py

```

### 2. Run the Low-Confidence Debug Script (`conf2.py`)

Generates clean visualizations at `conf=0.001` with solid blue prediction boxes, dashed red ground-truth boxes, and a resolution-scaled `GT | Pred` count badge (paths are resolved relative to the project root):

```
python conf2.py

```

Optional arguments:

```
python conf2.py \
  --weights data/model_weights.pt \
  --images data/extracted/bentham_test/bentham_test/images/115_111_004.jpg \
  --out-dir output \
  --imgsz 1280 \
  --iou 0.7 \
  --max-det 1000

```

## Key Results Summary (`imgsz=1280`, `eval_conf=0.001`, `vis_conf=0.25`)

| Metric | Bentham (33 pages) | Simancas (3 pages) | 
| ----- | ----- | ----- | 
| **mAP@0.50** | 0.9785 | 0.5645 | 
| **mAP@0.75** | 0.8612 | 0.0071 | 
| **mAP@\[0.50:0.95\]** | 0.7231 | 0.1381 | 
| **Pred/GT ratio (`conf=0.25`)** | 1.0047 | 1.4261 | 
| **Mean confidence (`conf=0.25`)** | 0.7123 | 0.5740 | 
| **Median rel. line height** | 0.0292 | 0.0512 | 

*Note: All dataset-level `mAP` metrics are computed on the full candidate list (`conf=0.001`) using TorchMetrics `MeanAveragePrecision`. `vis_conf=0.25` is used only for human-readable visualizations and operational detection statistics. On Simancas, `conf2.py` visualizations can hit the `max_det=1000` cap at `conf=0.001` due to domain shift, bleed-through, and tight line spacing.*

## References

* **NumPy:** Harris, C. R., et al. (2020). *Array programming with NumPy*. Nature, 585(7825), 357–362.

* **OpenCV:** Bradski, G. (2000). *The OpenCV Library*. Dr. Dobb's Journal of Software Tools.

* **Matplotlib:** Hunter, J. D. (2007). *Matplotlib: A 2D graphics environment*. Computing in Science & Engineering, 9(3), 90–95.

* **PyTorch:** Paszke, A., et al. (2019). *PyTorch: An imperative style, high-performance deep learning library*. NeurIPS 32, 8024–8035.

* **TorchMetrics:** https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision

* **Ultralytics YOLO:** https://docs.ultralytics.com/modes/predict

## Note on AI Usage

Gemini has been used as a programming partner, tutor, and sounding board during development and analysis.