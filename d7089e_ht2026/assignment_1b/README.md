# D7089E – Document Image Analysis (Option B)

This repository contains the image-processing pipeline for assignment **D7089E (Option B)**, covering binarization, ruling-line and layout extraction (X-Y tree), text-line segmentation, and word/gap analysis across an 8-page historical document dataset.

All pipeline parameters are centralized in a single `Config` dataclass and locked on the first image (`IMAGE_PATHS[0]`) before being applied uniformly to all pages.

> **Note:** This `README.md` was generated with the assistance of AI (Gemini) and reviewed by the author.

---

## Project Structure

```text
.
├── data/                       # Input dataset (8 scanned document pages)
├── output/
│   ├── figures/                # Saved figures from Parts 1–4
│   ├── lines/<method>/<page>/  # Exported grayscale text-line crops (cX_lYYY.png)
│   └── inspect/<method>/       # Per-page inspection overlays for Part 5d
├── README.md
└── assignment_1b.ipynb         # Main Jupyter notebook (.ipynb) / exported script (.py)
```

---

## Requirements

* **Python 3.10+**
* `numpy`
* `opencv-python`
* `matplotlib`
* `jupyter` *(if running the `.ipynb` notebook)*

Install dependencies with:

```bash
pip install numpy opencv-python matplotlib jupyter
```

---

## Usage

1. Place the 8 document page images (`.jpg`, `.jpeg`, `.png`, `.tif`, or `.tiff`) in the `data/` directory.
2. Open the notebook (or run the exported `.py` script) and execute all cells from top to bottom.
3. To compare **Adaptive Gaussian** and **Otsu** binarization (e.g., for sensitivity analysis in Part 5), toggle `binarization_method` in `Config`:
   ```python
   binarization_method: Literal["otsu", "adaptive"] = "adaptive"  # or "otsu"
   ```
   Output filenames include `{method}` so results from both runs are stored side by side without overwriting each other.

---

## Pipeline Overview

* **Part 1 – Binarization (`p1a`–`p1f`)**
  Loads the design page, converts to grayscale, plots the intensity histogram, compares global Otsu thresholding against local Gaussian adaptive thresholding, and removes large border-touching connected components.
* **Part 2 – Ruling Lines & Layout (`p2a`–`p2d`)**
  Computes horizontal and vertical projection profiles alongside longest consecutive ink runs to detect the outer page frame and header separator, then builds a recursive X-Y tree to segment the page into text zones.
* **Part 3 – Text Line Extraction (`p3a`–`p3d`)**
  Calculates horizontal projection profiles within the two main text columns and compares `0%` vs. `3%` profile thresholds to separate text lines while inspecting descender clipping.
* **Part 4 – Word Segmentation & Gap Analysis (`p4a`–`p4d`)**
  Computes vertical projection profiles for each text line, segments words using locked gap/size/ink thresholds, exports individual line images, measures inter-word gaps across all 8 pages, and plots the combined gap-size histogram.

---

## Key Configuration (`Config`)

| Parameter | Default | Purpose |
| :--- | :--- | :--- |
| `binarization_method` | `"adaptive"` | Active binarization method (`"adaptive"` or `"otsu"`) |
| `adaptive_block_size` | `51` | Neighborhood size (odd) for adaptive thresholding |
| `adaptive_c` | `25` | Constant subtracted from local weighted mean |
| `border_min_area` | `500` | Min area (px) for removing border-touching components |
| `h_line_min_run` / `v_line_min_run` | `400` / `500` | Min consecutive ink run (px) to detect ruling lines |
| `max_char_gap` | `7` | Max zero-column run (px) bridged inside a word |
| `v_thresh` | `3.0` | Min ink pixels per column for word segmentation |
| `export_lines` | `True` | Export one grayscale crop per detected line |
| `save_inspect_figs` | `True` | Save per-page X-Y and word overlays for Part 5d |

---

## References & Libraries

* **NumPy** – Harris et al. (2020), *Array programming with NumPy*, Nature.
* **OpenCV** – Bradski (2000), *The OpenCV Library*, Dr. Dobb's Journal.
* **Matplotlib** – Hunter (2007), *Matplotlib: A 2D Graphics Environment*, Computing in Science & Engineering.
* **Otsu Thresholding** – Otsu (1979), *A Threshold Selection Method from Gray-Level Histograms*, IEEE Trans. SMC.
* **Connected Components** – Bolelli et al. (2020), *Spaghetti Labeling: Directed Acyclic Graphs for Block-Based Connected Components Labeling*, IEEE TIP.
* **X-Y Tree Segmentation** – Nagy & Seth (1984), *Hierarchical representation of optically scanned documents*, ICPR.