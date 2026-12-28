# D7089E – Document Analysis and Recognition (Assignment 2, Option A)

This repository contains the inference, evaluation, and visualization pipeline for assignment **D7089E (Assignment 2, Option A)**, covering handwritten text-line segmentation with a pre-trained **YOLO26n** model on the **Bentham** test set (33 pages) and domain-shift evaluation on the **Simancas** test set (3 pages).

All paths, inference settings, and visualization flags are centralized in a single `AssignmentConfig` dataclass, with automatic GPU detection (`cuda`) and fallback to CPU.

> **Note:** This `README.md` was generated with the assistance of AI (Gemini) and reviewed by the author.

---

## Project Structure

```text
.
├── data/
│   ├── model_weights.pt              # Pre-trained YOLO26n weights (Bentham, imgsz=1280)
│   ├── bentham_test.zip              # Bentham test archive (33 images + YOLO polygon labels)
│   ├── simancas_test.zip             # Simancas test archive (3 images for domain shift)
│   └── extracted/                    # Auto-extracted dataset directories
├── output_gemini_bbox/
│   ├── metrics/                      # Exported JSON summaries (detection stats + COCO bbox mAP)
│   └── vis/                          # Saved prediction and ground-truth overlay figures (.png)
├── README.md
└── assignment_2a.py                  # Main Python script (bbox evaluation)
```

---

## Requirements

* **Python 3.10+**
* `numpy`
* `opencv-python`
* `matplotlib`
* `torch` *(CUDA-enabled build recommended if running on an NVIDIA GPU)*
* `torchmetrics`
* `ultralytics`

Install dependencies with:

```bash
pip install numpy opencv-python matplotlib torch torchmetrics ultralytics
```

---

## Usage

1. Place `model_weights.pt`, `bentham_test.zip`, and `simancas_test.zip` in the `data/` directory.
2. Run the script from the project root:
   ```bash
   python assignment_2a.py
   ```
   Archives are extracted automatically into `data/extracted/` if not already unpacked.
3. To control visualization export volume, resolution, and number of highlighted examples, adjust `AssignmentConfig`:
   ```python
   outputs_dir: Path = Path("output_gemini_bbox")
   save_all_visualizations: bool = False  # True exports all pages in addition to sample + best/worst
   vis_dpi: int = 200                     # Resolution (DPI) for saved PNG visualizations
   n_examples: int = 2                    # Number of best / worst pages to export
   ```

---

## Pipeline Overview

* **Part 0 – Setup & Configuration**
  Imports dependencies and defines `AssignmentConfig` with derived data paths, inference thresholds (`eval_conf` vs. `vis_conf`), automatic device selection, and visualization settings.
* **Part 1 – Model Application & Visualization**
  Unpacks archives, loads the YOLO26n architecture and single-class weights directly from `model_weights.pt`, runs inference at `imgsz=1280` with `eval_conf=0.001` for full precision–recall curve coverage, and renders bounding-box/polygon overlays filtered at `vis_conf=0.25` with optional ground-truth boxes, legend, and per-image mAP titles. Always exports a clean predictions-only Bentham sample (`bentham_part1_sample_*.png`).
* **Part 2 – Performance Evaluation (Bentham)**
  Converts normalized YOLO polygon ground truth to clipped pixel-space `xyxy` boxes, computes class-agnostic COCO `mAP@[0.50:0.95]`, `mAP@50`, `mAP@75`, and `mAR@100` via `TorchMetrics`, exports metrics to `output_gemini_bbox/metrics/bentham_summary.json`, and saves visual overlays. When ground-truth labels exist, the top-`n_examples` best and bottom-`n_examples` worst pages (`bentham_best_1_*.png`, `bentham_worst_1_*.png`, etc.) are always exported without overlap regardless of `save_all_visualizations`.
* **Part 3 – Domain-Shift Evaluation (Simancas)**
  Applies the same Bentham-trained model to the Simancas test set, computes label-free detection statistics (detection counts, mean confidence, median box height) alongside COCO bbox mAP when labels are available, and exports results to `output_gemini_bbox/metrics/simancas_summary.json` and `output_gemini_bbox/vis/`.

---

## Key Configuration (`AssignmentConfig`)

| Parameter | Default | Purpose |
| :--- | :--- | :--- |
| `data_dir` | `Path("data")` | Root folder for weights and input zip archives |
| `outputs_dir` | `Path("output_gemini_bbox")` | Root folder for exported metrics and visualizations |
| `imgsz` | `1280` | Inference image size matching model training |
| `eval_conf` | `0.001` | Low confidence threshold during inference for full PR-curve mAP |
| `vis_conf` | `0.25` | Confidence threshold for filtering visualized boxes and label-free stats |
| `batch_size` | `1` | Inference batch size |
| `device` | `"0"` / `"cpu"` | Automatically selects CUDA GPU `"0"` if available, else `"cpu"` |
| `save_all_visualizations` | `True` | Export overlays for all pages in addition to sample + best/worst |
| `vis_dpi` | `300` | Output resolution (DPI) for saved PNG visualizations |
| `n_examples` | `2` | Number of best and worst pages (by per-image mAP) to export |

---

## References & Libraries

* **NumPy** – Harris et al. (2020), *Array programming with NumPy*, Nature.
* **OpenCV** – Bradski (2000), *The OpenCV Library*, Dr. Dobb's Journal.
* **Matplotlib** – Hunter (2007), *Matplotlib: A 2D Graphics Environment*, Computing in Science & Engineering.
* **PyTorch** – Paszke et al. (2019), *PyTorch: An Imperative Style, High-Performance Deep Learning Library*, NeurIPS.
* **TorchMetrics** – `MeanAveragePrecision` (`iou_type="bbox"`), Lightning AI.
* **Ultralytics YOLO** – YOLO26n inference framework (`ultralytics`).