# D7089E – Document Analysis and Recognition (Assignment 2, Option A)

This repository contains the inference, evaluation, and visualization pipeline for assignment **D7089E (Assignment 2, Option A)**, covering handwritten text-line segmentation with a pre-trained **YOLO26n** model on the **Bentham** test set (33 pages) and domain-shift evaluation on the **Simancas** test set (3 pages).

All paths, inference settings, and visualization flags are centralized in a single `AssignmentConfig` dataclass, with automatic GPU detection (`cuda`) and fallback to CPU.

> **Note:** This `README.md` was generated with the assistance of AI (Gemini) and reviewed by the author.

---

## Project Structure

```text
.
├── data/
│   ├── model_weights.pt        # Pre-trained YOLO26n weights (Bentham, imgsz=1280)
│   ├── bentham_test.zip        # Bentham test archive (33 images + YOLO polygon labels)
│   ├── simancas_test.zip       # Simancas test archive (3 images for domain shift)
│   └── extracted/              # Auto-extracted dataset directories
├── output/
│   ├── metrics/                # Exported JSON summaries (detection stats + COCO bbox mAP)
│   └── vis/                    # Saved prediction and ground-truth overlay figures (.png)
├── README.md
└── assignment_2a.ipynb         # Main Jupyter notebook (.ipynb) / exported script (.py)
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
* `jupyter` *(if running the `.ipynb` notebook)*

Install dependencies with:

```bash
pip install numpy opencv-python matplotlib torch torchmetrics ultralytics jupyter
```

---

## Usage

1. Place `model_weights.pt`, `bentham_test.zip`, and `simancas_test.zip` in the `data/` directory.
2. Open `assignment_2a.ipynb` (or run the exported `assignment_2a.py` script) and execute all cells from top to bottom. Archives are extracted automatically into `data/extracted/` if not already unpacked.
3. To control visualization export volume and resolution, adjust `save_all_visualizations` and `vis_dpi` in `AssignmentConfig`:
   ```python
   save_all_visualizations: bool = False  # True exports all pages; False exports sample + best/worst
   vis_dpi: int = 200                     # Increase (e.g. 300) for high-resolution inspection
   ```

---

## Pipeline Overview

* **Part 0 – Setup & Configuration**
  Imports dependencies and defines `AssignmentConfig` with derived data paths, inference thresholds (`eval_conf` vs. `vis_conf`), device selection, and visualization flags.
* **Part 1 – Model Application & Visualization**
  Unpacks archives, loads the YOLO26n architecture and single-class weights directly from `model_weights.pt`, runs inference at `imgsz=1280` with `eval_conf=0.001` for full precision–recall curve coverage, and renders bounding-box/polygon overlays filtered at `vis_conf=0.25` with optional ground-truth boxes, legend, and per-image mAP titles.
* **Part 2 – Performance Evaluation (Bentham)**
  Converts normalized YOLO polygon ground truth to clipped pixel-space `xyxy` boxes, computes class-agnostic COCO `mAP@[0.50:0.95]`, `mAP@50`, `mAP@75`, and `mAR@100` via `TorchMetrics`, exports metrics to `output/metrics/bentham_summary.json`, and saves visual overlays (including best and worst pages by per-image mAP).
* **Part 3 – Domain-Shift Evaluation (Simancas)**
  Applies the same Bentham-trained model to the Simancas test set, computes label-free detection statistics (detection counts, mean confidence, median box height) alongside COCO bbox mAP when labels are available, and exports results to `output/metrics/simancas_summary.json` and `output/vis/`.

---

## Key Configuration (`AssignmentConfig`)

| Parameter | Default | Purpose |
| :--- | :--- | :--- |
| `data_dir` | `Path("data")` | Root folder for weights and input zip archives |
| `outputs_dir` | `Path("output")` | Root folder for exported metrics and visualizations |
| `imgsz` | `1280` | Inference image size matching model training |
| `eval_conf` | `0.001` | Low confidence threshold during inference for full PR-curve mAP |
| `vis_conf` | `0.25` | Confidence threshold for filtering visualized boxes and label-free stats |
| `batch_size` | `1` | Inference batch size |
| `device` | `"0"` / `"cpu"` | Automatically selects CUDA GPU `"0"` if available, else `"cpu"` |
| `save_all_visualizations` | `True` | Export overlays for all pages (`True`) or only sample + best/worst (`False`) |
| `vis_dpi` | `300` | Output resolution (DPI) for saved PNG visualizations |

---

## References & Libraries

* **NumPy** – Harris et al. (2020), *Array programming with NumPy*, Nature.
* **OpenCV** – Bradski (2000), *The OpenCV Library*, Dr. Dobb's Journal.
* **Matplotlib** – Hunter (2007), *Matplotlib: A 2D Graphics Environment*, Computing in Science & Engineering.
* **PyTorch** – Paszke et al. (2019), *PyTorch: An Imperative Style, High-Performance Deep Learning Library*, NeurIPS.
* **TorchMetrics** – `MeanAveragePrecision` (`iou_type="bbox"`), Lightning AI.
* **Ultralytics YOLO** – YOLO26n inference framework (`ultralytics`).