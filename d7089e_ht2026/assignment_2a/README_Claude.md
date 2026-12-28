Här är ett förslag till `README.md`. Jag har skrivit den på engelska, eftersom koden, kommentarerna och uppgiften är på engelska. Vill du ha den på svenska kan jag översätta den.

````markdown
# D7089E Assignment 2 – Option A: Text Line Segmentation and Domain Shift with YOLO26n

> **Note on authorship:** This README was written by AI (Claude, Anthropic) and reviewed by the author, Mattias Westermark.

Course: D7089E Document Analysis and Recognition, Luleå University of Technology
Author: Mattias Westermark

## Overview

A pre-trained YOLO26n segmentation model (trained on the Bentham dataset) is applied to
historical document pages to segment text lines. The pipeline covers all three parts of the assignment:

| Part | Task | Implementation |
|---|---|---|
| 1 | Apply the model and visualise predicted text lines | `run_inference()`, `visualize()` |
| 2 | Evaluate against ground truth (mAP@0.5, mAP@0.75, mAP@[0.5:0.95]) | `compute_map()`, `rank_pages()` |
| 3 | Domain shift: apply the same model to the Simancas dataset | `evaluate_dataset("simancas")`, `detection_stats()` |

## Repository structure

```
assignment_2a/
├── assignment_2a_claude_bbox.py   # main program (bbox evaluation)
├── benchmark_batch.py             # optional: inference timing for different batch sizes
├── README.md
├── data/
│   ├── model_weights.pt           # YOLO26n weights, pre-trained on Bentham
│   ├── bentham_test.zip           # test images + YOLO polygon ground truth
│   ├── simancas_test.zip          # pages from a different collection (domain shift)
│   └── extracted/                 # created automatically
└── output_claude_bbox/            # created automatically
```

## Requirements

- Python 3.10 or later
- `ultralytics` (a version that supports YOLO26)
- `torch` and `torchvision` (installed from the same index)
- `torchmetrics` and `pycocotools` (required by `MeanAveragePrecision`)
- `numpy`, `opencv-python`, `matplotlib`

### Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

# GPU (NVIDIA, CUDA 12.8 build); use the CPU build from pytorch.org if no GPU is available
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics torchmetrics pycocotools numpy opencv-python matplotlib
```

Check that PyTorch detects the GPU:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Usage

Place the assignment files in `data/` and run:

```powershell
python assignment_2a_claude_bbox.py
```

The archives are extracted automatically on the first run. The program evaluates Bentham and
Simancas and prints a JSON summary of the metrics.

Settings can be changed through `Config`, for example:

```python
from pathlib import Path
from assignment_2a_claude_bbox import Config, main

main(Config(device="cpu", outputs_dir=Path("outputs_cpu")))
```

### Main configuration options

| Option | Default | Description |
|---|---|---|
| `imgsz` | 1280 | Inference size; the model was trained at 1280 px |
| `conf_eval` | 0.001 | Confidence threshold for mAP evaluation (full precision/recall curve) |
| `conf_vis` | 0.25 | Confidence threshold for drawing and counting lines |
| `max_det` | 100 | Max detections per page (matches torchmetrics' largest detection threshold) |
| `batch_size` | 1 | Inference batch size |
| `device` | `"auto"` | CUDA GPU if available, then Apple MPS, then CPU; or e.g. `"cuda:0"`, `"cpu"` |
| `class_agnostic` | `True` | Single class ("Textline"), evaluated without class labels |
| `save_all_vis` | `True` | Save an overlay image for every page |
| `n_examples` | 2 | Number of best and worst pages saved as examples |
| `vis_dpi` | 300 | Resolution of saved figures |

## Output

```
output_claude_bbox/
├── metrics/
│   ├── bentham_metrics.json
│   └── simancas_metrics.json
└── vis/
    ├── bentham/
    │   ├── all/                   # one overlay per page
    │   ├── bentham_best_*.png     # highest per-page mAP@[0.5:0.95]
    │   └── bentham_worst_*.png    # lowest per-page mAP@[0.5:0.95]
    └── simancas/
        └── ...
```

Each metrics file contains:

- `map` (mAP@[0.5:0.95]), `map_50`, `map_75`
- `mar_1`, `mar_10`, `mar_100` (mean average recall at 1, 10 and 100 detections per image)
- `per_page_map`: per-page mAP@[0.5:0.95], sorted from worst to best
- Label-free statistics: mean detections per page, mean confidence, median relative line height,
  and mean number of ground truth lines per page (if labels exist)
- `device`: the device used for the run

In the visualisations, predicted boxes are green, predicted polygons cyan and ground truth
red (dashed).

## Method notes

- **Model loading:** `YOLO("model_weights.pt")` builds the YOLO26n architecture from the yaml stored
  in the checkpoint and loads the trained weights. Building from `yolo26n.yaml` and calling `.load()`
  would silently skip the detection head, because the class count differs (80 vs. 1).
- **Ground truth:** YOLO polygon labels (`class x1 y1 … xn yn`, normalised) are scaled to pixel
  coordinates, clipped to the image and converted to minimal axis-aligned bounding rectangles.
- **Evaluation:** `torchmetrics.detection.MeanAveragePrecision` with `iou_type="bbox"` and the default
  IoU thresholds 0.50:0.05:0.95, so `map` is mAP@[0.5:0.95], and `map_50` and `map_75` are reported separately.
- **Confidence thresholds:** a low threshold (0.001) is used for mAP so that the full
  precision/recall curve is evaluated. A higher threshold (0.25) is used only for visualisation and counting.
- **Domain shift:** the label-free statistics allow a quantitative comparison even if a
  dataset has no ground truth.

## Hardware and performance

Measured on an NVIDIA GeForce RTX 5060 Laptop GPU (PyTorch 2.11.0+cu128, CUDA 12.8),
33 Bentham images, `imgsz=1280`, inference only:

| Device | batch 1 | batch 8 |
|---|---|---|
| GPU | 3.87 s (117 ms/image) | 3.79 s (115 ms/image) |
| CPU | 22.5 s (682 ms/image) | 25.4 s (768 ms/image) |

On the GPU the model step took about 11–16 ms per page. Most of the total time was spent outside
the model, mainly in loading images. Batch size had no significant effect on total run time, so
`batch_size=1` is used for reproducibility. Timings were measured with `benchmark_batch.py`.

## Use of AI tools

Gemini (Google) and Claude (Anthropic) were used as programming partners, tutors and sounding
boards during development. Claude reviewed the code, proposed the revised evaluation (correct
mAP@[0.5:0.95], separate confidence thresholds, best/worst examples, GPU support) and wrote this
README. All code and text have been reviewed by the author.

## References

- Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362. https://doi.org/10.1038/s41586-020-2649-2
- Bradski, G. (2000). The OpenCV Library. *Dr. Dobb's Journal of Software Tools*.
- Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90–95.
- Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS 32*, 8024–8035.
- TorchMetrics – Mean Average Precision: https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision
- Ultralytics YOLO: https://github.com/ultralytics/ultralytics, https://docs.ultralytics.com/modes/predict