> **Note:** This README was drafted with the assistance of AI (Gemini) and reviewed by the author.

# Assignment 3a: Handwritten Text Recognition (HTR-CRNN) & Domain Shift

Course **D7089E – Document Analysis and Recognition** (Luleå University of Technology, HT2026)  
Author: **Mattias Westermark**

Evaluates a pretrained Bentham **CRNN** checkpoint on both the **Bentham** (in-domain) and **Washington** (domain-shift) test splits using the official `HTR-CRNN` evaluator, caches per-line predictions in a single inference pass, verifies aggregate CER consistency, quantifies out-of-vocabulary (OOV) ground-truth characters, and exports annotated figures, CSV rankings, and a consolidated text report.

---

## Folder Structure

```text
assignment_3a/
├── assignment_3a.py          # Main single-pass evaluation & export script
├── README.md
├── .gitignore                # Ignores external/ (paired with root .gitignore)
├── external/                 # Git-ignored external repository
│   └── HTR-CRNN/             # https://github.com/gayan68/HTR-CRNN
├── data/                     # Git-ignored course data package
│   └── Document_Analysis/
│       ├── HTR_weights/
│       │   └── Trained_on_Bentham/
│       │       └── crnn_best.torch
│       └── Datasets_Line_Images/
│           ├── Bentham/
│           │   └── text_lines_dataset1/
│           │       ├── charset2.txt
│           │       └── test/
│           └── Washington/
│               └── text_lines_dataset1/
│                   └── test/
└── output/                   # Generated artifacts (git-ignored)
```

---

## Setup & Requirements

- **Python:** 3.12+ (recommended inside a local `.venv`)
- **Hardware:** NVIDIA GPU with CUDA recommended (runs on CPU as fallback, though BLSTM inference is slower)
- **Core Packages:** PyTorch (CUDA 12.8 / `cu128` build recommended on Windows), NumPy, Matplotlib
- **External Repository:** Clone `gayan68/HTR-CRNN` into `external/HTR-CRNN` (kept out of Git via `.gitignore`).

```powershell
# Example environment check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## Usage

Run from `assignment_3a/` with the virtual environment activated:

```powershell
# Default run (official eval, single-pass cache, samples, manual CER, rankings & report)
python assignment_3a.py

# Also export one annotated PNG per evaluated line under output/all_lines/
python assignment_3a.py --save-all-lines

# Write outputs to a timestamped folder (output/run_YYYYMMDD_HHMMSS/)
python assignment_3a.py --timestamp

# Display Matplotlib figures interactively during execution
python assignment_3a.py --show-plots
```

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--save-all-lines` | `False` | Export annotated PNGs for every evaluated line under `output/all_lines/<dataset>/`. |
| `--timestamp` | `False` | Write all outputs into a timestamped subfolder under `output/`. |
| `--show-plots` | `False` | Display generated plots interactively. |
| `--batch-size` | `32` | Batch size used by the official `evaluate_one_epoch_crnn` pass. |
| `--workers` | `4` | Number of DataLoader worker processes. |
| `--seed` | `42` | Random seed for reproducible sample selection. |
| `--dpi` | `200` | DPI for exported PNG figures. |

---

## Pipeline Overview

1. **Model & Charset Loading:** Loads `charset2.txt` (Bentham training vocabulary) and `crnn_best.torch` in evaluation mode.
2. **Official Evaluation & Single-Pass Cache (`evaluate_and_cache_dataset`):**
   - Runs `evaluate_one_epoch_crnn` once per split to produce authoritative CER/WER metrics.
   - Runs a single inference pass over all lines, caching `(image, gt, pred, S, I, D, N, errors, cer, wer, alignment)` in memory.
   - Computes an aggregate **cache sanity CER** ($\sum \text{errors} / \sum N$) to cross-check consistency with the official evaluator.
   - Quantifies **OOV ground-truth characters** relative to the Bentham training charset.
3. **Qualitative Exports:**
   - **Part 1d:** 3 reproducible random Bentham test lines (`part1d_random_bentham_samples.png`).
   - **Domain Shift:** 3 reproducible random Washington test lines (`domain_shift_random_washington_samples.png`).
   - **Part 2b.3:** One Bentham line with readable errors for manual CER verification (`part2b3_manual_cer_example.png`).
     - Deletions/insertions are marked with `∅` (avoiding collisions with literal hyphens such as `commis-`).
     - Spaces in alignment strings are rendered as `␣`.
4. **Error Ranking & Export:**
   - Filters out very short lines (`min_chars_for_ranking = 10`) to avoid single-character noise dominating rankings.
   - Exports full sorted lists as CSV (`ranked_bentham_by_cer.csv`, `ranked_washington_by_wer.csv`).
   - Note: Per-line WER uses whitespace splitting for ranking only; use the official `evaluate_one_epoch_crnn` WER for reporting.
5. **Consolidated Report:** Writes `assignment_3a_results.txt` last so that official metrics, cache sanity CER, OOV statistics, sample summaries, manual alignment, and top filtered errors are all captured in one place.

---

## Generated Outputs

All artifacts are saved in `output/` (or `output/run_<timestamp>/` when `--timestamp` is used):

- `assignment_3a_results.txt` – Full text summary (official metrics, OOV stats, alignments, top errors)
- `part1d_random_bentham_samples.png` – 3 random Bentham test lines
- `domain_shift_random_washington_samples.png` – 3 random Washington test lines
- `part2b3_manual_cer_example.png` – Selected line for manual CER calculation
- `ranked_bentham_by_cer.csv` – Length-filtered Bentham lines ranked by CER
- `ranked_washington_by_wer.csv` – Length-filtered Washington lines ranked by WER
- `all_lines/<dataset>/*.png` – Optional per-line PNGs (only with `--save-all-lines`)

---

## Libraries & References

- **NumPy:** Harris, C. R., et al. (2020). *Array programming with NumPy*. Nature, 585(7825), 357–362. [https://github.com/numpy/numpy](https://github.com/numpy/numpy)
- **Matplotlib:** Hunter, J. D. (2007). *Matplotlib: A 2D graphics environment*. Computing in Science & Engineering, 9(3), 90–95. [https://github.com/matplotlib/matplotlib](https://github.com/matplotlib/matplotlib)
- **PyTorch:** Paszke, A., et al. (2019). *PyTorch: An imperative style, high-performance deep learning library*. NeurIPS 32, 8024–8035. [https://github.com/pytorch/pytorch](https://github.com/pytorch/pytorch)
- **HTR-CRNN:** [https://github.com/gayan68/HTR-CRNN](https://github.com/gayan68/HTR-CRNN)