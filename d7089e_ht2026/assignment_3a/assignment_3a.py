"""
Course D7089E Document Analysis and Recognition
Assignment 3 Option A Handwritten Text Recognition and domain shift with CRNN

- Data: "crnn_best.torch" (CRNN pre-trained on Bentham, charset2.txt),
        "Bentham" test split (in-domain line images & transcriptions),
        "Washington" test split (domain-shift line images & transcriptions).
- Tools: numpy, matplotlib, torch, external/HTR-CRNN (git-ignored)
- Deliver: official CER/WER evaluation with single-pass caching & sanity check,
           random qualitative samples (Part 1d & Washington domain shift),
           manual CER alignment example with OOV quantification (Part 2b.3),
           length-filtered CER/WER rankings (CSV) and text report

Usage:
    python assignment_3a.py                  # default run
    python assignment_3a.py --save-all-lines # also export one PNG per line
    python assignment_3a.py --timestamp      # unique output folder per run
    python assignment_3a.py --show-plots     # display plots interactively

Author: Mattias Westermark

Note: Gemini has been used as a programming partner, tutor, and a sounding board.

Libraries & References:
- NumPy
  - Repository: https://github.com/numpy/numpy
  - Paper: Harris, C. R., et al. (2020). Array programming with NumPy.
    Nature, 585(7825), 357-362. https://doi.org/10.1038/s41586-020-2649-2
- Matplotlib
  - Repository: https://github.com/matplotlib/matplotlib
  - Paper: Hunter, J. D. (2007). Matplotlib: A 2D graphics environment.
    Computing in Science & Engineering, 9(3), 90-95.
- PyTorch
  - Repository: https://github.com/pytorch/pytorch
  - Paper: Paszke, A., et al. (2019). PyTorch: An imperative style,
    high-performance deep learning library. NeurIPS 32, 8024-8035.
- HTR-CRNN (external repository)
  - Repository: https://github.com/gayan68/HTR-CRNN
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader


def resolve_project_root() -> Path:
    """Resolve the assignment_3a root directory.

    Works consistently whether the script is launched from the project root,
    a subdirectory, or via an explicit path.

    Returns:
        Path: Path to the assignment_3a directory containing `external/HTR-CRNN`.

    Raises:
        FileNotFoundError: If `external/HTR-CRNN` cannot be found near the script.
    """
    script_dir = Path(__file__).resolve().parent
    for candidate in (script_dir, script_dir.parent, Path.cwd().resolve()):
        if (candidate / "external" / "HTR-CRNN").exists():
            return candidate
    raise FileNotFoundError(f"Could not locate 'external/HTR-CRNN' from {script_dir}")


@dataclass
class Config:
    """Runtime configuration for Assignment 3a HTR-CRNN evaluation."""

    project_root: Path
    repo_root: Path
    data_root: Path
    output_dir: Path
    model_path: Path
    bentham_dir: Path
    washington_dir: Path
    charset_filename: str = "charset2.txt"
    split: str = "test"
    dataset_type: str = "images"
    model_type: str = "crnn"
    batch_size: int = 32
    num_workers: int = 4
    height_max: int = 160
    width_max: int = 1570
    pad_left: int = 64
    pad_right: int = 64
    width_divisor: int = 8
    seed: int = 42
    min_errors_for_manual_cer: int = 3
    min_chars_for_ranking: int = 10
    top_k_ranking: int = 10
    dpi: int = 200
    show_plots: bool = False
    save_all_lines: bool = False
    timestamp: bool = False


def build_config(args: argparse.Namespace) -> Config:
    """Construct a `Config` instance from parsed CLI arguments.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.

    Returns:
        Config: Populated configuration object with resolved output directory.
    """
    project_root = resolve_project_root()
    data_root = project_root / "data" / "Document_Analysis"
    base_output = project_root / "output"
    if args.timestamp:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = base_output / f"run_{run_id}"
    else:
        output_dir = base_output

    output_dir.mkdir(parents=True, exist_ok=True)
    return Config(
        project_root=project_root,
        repo_root=project_root / "external" / "HTR-CRNN",
        data_root=data_root,
        output_dir=output_dir,
        model_path=data_root / "HTR_weights" / "Trained_on_Bentham" / "crnn_best.torch",
        bentham_dir=data_root / "Datasets_Line_Images" / "Bentham" / "text_lines_dataset1",
        washington_dir=data_root / "Datasets_Line_Images" / "Washington" / "text_lines_dataset1",
        batch_size=args.batch_size,
        num_workers=args.workers,
        seed=args.seed,
        dpi=args.dpi,
        show_plots=args.show_plots,
        save_all_lines=args.save_all_lines,
        timestamp=args.timestamp,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the evaluation script.

    Args:
        argv (list[str] | None, optional): Optional argument list for testing.

    Returns:
        argparse.Namespace: Parsed CLI options.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate pretrained Bentham CRNN on Bentham and Washington test splits."
    )
    parser.add_argument(
        "--save-all-lines",
        action="store_true",
        help="Export annotated PNGs for every evaluated line under output/all_lines/.",
    )
    parser.add_argument(
        "--timestamp",
        action="store_true",
        help="Write outputs into a timestamped subfolder under output/.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display figures interactively during execution.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for official evaluation (default: 32).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="DataLoader worker processes (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling (default: 42).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Output DPI for exported figures (default: 200).",
    )
    return parser.parse_args(argv)


def make_repo_args(cfg: Config, dataset_path: Path) -> SimpleNamespace:
    """Create an argument namespace compatible with internal HTR-CRNN utilities.

    Args:
        cfg (Config): Active runtime configuration.
        dataset_path (Path): Target dataset root path.

    Returns:
        SimpleNamespace: Namespace mirroring `eval_crnn.py` attributes.
    """
    return SimpleNamespace(
        path_model=str(cfg.model_path),
        dataset_path=str(dataset_path),
        dataset_type=cfg.dataset_type,
        charset=cfg.charset_filename,
        split=cfg.split,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        height_max=cfg.height_max,
        width_max=cfg.width_max,
        pad_left=cfg.pad_left,
        pad_right=cfg.pad_right,
        model_type=cfg.model_type,
        freeze_shortcut="No",
        freeze_encoder="No",
    )


def load_charset_and_model(cfg: Config, device: torch.device):
    """Load the Bentham training charset and pretrained CRNN checkpoint.

    Args:
        cfg (Config): Active runtime configuration.
        device (torch.device): Compute device (`cuda` or `cpu`).

    Returns:
        tuple[torch.nn.Module, list[str], dict]: Model in eval mode, character list,
            and character-to-index dictionary.

    Raises:
        FileNotFoundError: If checkpoint or charset file is missing.
    """
    from src.data.text.charset_token import CharsetToken
    from src.models.crnn import CRNN
    from src.models.model_utils import load_pretrained_model

    if not cfg.model_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {cfg.model_path}")

    charset_path = cfg.bentham_dir / cfg.charset_filename
    if not charset_path.is_file():
        raise FileNotFoundError(f"Charset file not found: {charset_path}")

    charset = CharsetToken([str(charset_path)], use_blank=True)
    char_list = charset.get_charset_list()
    char_dict = charset.get_charset_dictionary()

    cnn_cfg = [(2, 64), "M", (4, 128), "M", (4, 256)]
    head_cfg = (256, 3)

    model = CRNN(cnn_cfg, head_cfg, charset.get_nb_char(), cfg.model_type)
    args = make_repo_args(cfg, cfg.bentham_dir)
    load_pretrained_model(args, model, device, print_load_ok=False)
    model = model.to(device).eval()
    return model, char_list, char_dict


def build_dataloader(cfg: Config, dataset_path: Path, char_dict: dict, device: torch.device):
    """Build the HTR dataset and DataLoader for a dataset split.

    Args:
        cfg (Config): Active runtime configuration.
        dataset_path (Path): Dataset root containing the split subfolder.
        char_dict (dict): Character-to-index dictionary.
        device (torch.device): Target device for `pin_memory`.

    Returns:
        tuple[object, DataLoader]: Dataset instance and DataLoader.

    Raises:
        FileNotFoundError: If the split directory does not exist.
    """
    from src.data.collate.collate_batch import CollateImageLabelHTR
    from src.data.datasets.htr_dataset import HTRDataset, HTRDatasetLMDB
    from src.data.global_values.text_global_values import CTC_PAD

    dataset_cls = HTRDatasetLMDB if cfg.dataset_type == "lmdb" else HTRDataset
    split_dir = dataset_path / cfg.split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    dataset = dataset_cls(
        str(split_dir),
        (cfg.height_max, cfg.width_max),
        cfg.width_divisor,
        "center",
        cfg.pad_left,
        cfg.pad_right,
        None,
        char_dict,
    )
    collate_fn = CollateImageLabelHTR(imgs_pad_value=[0], pad_txt=CTC_PAD).collate_fn
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
        shuffle=False,
    )
    return dataset, loader


def _vis_token(ch: str) -> str:
    """Format a character for readable console alignment display."""
    return "␣" if ch == " " else ch


def levenshtein_ops(ref: str, hyp: str) -> dict:
    """Compute Levenshtein edit distance, S/I/D counts, and unambiguous alignment.

    Uses `∅` for deletions and `␣` for spaces in the alignment strings so literal
    hyphens in ground truth (such as `commis-`) remain distinguishable.

    Args:
        ref (str): Ground-truth reference text.
        hyp (str): Model-predicted hypothesis text.

    Returns:
        dict: Edit statistics and alignment strings (`S`, `I`, `D`, `N`, `errors`,
            `cer`, `align_ref`, `align_hyp`, `align_ops`).
    """
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(n + 1):
        dp[i, 0] = i
    for j in range(m + 1):
        dp[0, j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + cost,
            )

    i, j = n, m
    subs = ins = dels = 0
    a_ref: list[str] = []
    a_hyp: list[str] = []
    a_ops: list[str] = []

    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i, j] == dp[i - 1, j - 1]:
            a_ref.append(_vis_token(ref[i - 1]))
            a_hyp.append(_vis_token(hyp[j - 1]))
            a_ops.append(".")
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i, j] == dp[i - 1, j - 1] + 1:
            subs += 1
            a_ref.append(_vis_token(ref[i - 1]))
            a_hyp.append(_vis_token(hyp[j - 1]))
            a_ops.append("S")
            i -= 1
            j -= 1
        elif i > 0 and dp[i, j] == dp[i - 1, j] + 1:
            dels += 1
            a_ref.append(_vis_token(ref[i - 1]))
            a_hyp.append("∅")
            a_ops.append("D")
            i -= 1
        else:
            ins += 1
            a_ref.append("∅")
            a_hyp.append(_vis_token(hyp[j - 1]))
            a_ops.append("I")
            j -= 1

    dist = int(dp[n, m])
    cer = dist / n if n > 0 else (0.0 if dist == 0 else float("nan"))
    return {
        "S": subs,
        "I": ins,
        "D": dels,
        "N": n,
        "errors": dist,
        "cer": cer,
        "align_ref": "".join(reversed(a_ref)),
        "align_hyp": "".join(reversed(a_hyp)),
        "align_ops": "".join(reversed(a_ops)),
    }


def compute_wer(ref: str, hyp: str) -> float:
    """Compute whitespace-delimited Word Error Rate (WER) for ranking purposes.

    Note:
        Treat the official `evaluate_one_epoch_crnn` WER as authoritative for
        reporting; this helper is intended for ordering lines in error analysis.

    Args:
        ref (str): Ground-truth reference text.
        hyp (str): Predicted hypothesis text.

    Returns:
        float: Word-level edit distance divided by reference word count.
    """
    ref_words = ref.split()
    hyp_words = hyp.split()
    n, m = len(ref_words), len(hyp_words)
    if n == 0:
        return 0.0 if m == 0 else 1.0

    dp = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(n + 1):
        dp[i, 0] = i
    for j in range(m + 1):
        dp[0, j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + cost,
            )

    return float(dp[n, m]) / n


def ctc_greedy_decode(indices: list[int], char_list: list[str], blank_idx: int) -> str:
    """Decode CTC argmax indices by collapsing repeats and dropping blank tokens.

    Args:
        indices (list[int]): Class index sequence across time steps.
        char_list (list[str]): Ordered character vocabulary.
        blank_idx (int): Index of the CTC blank token.

    Returns:
        str: Decoded text string.
    """
    chars: list[str] = []
    prev = None
    for idx in indices:
        if idx != prev and idx != blank_idx:
            chars.append(char_list[idx])
        prev = idx
    return "".join(chars)


@torch.no_grad()
def predict_single_item(
    model: torch.nn.Module,
    sample: dict,
    char_list: list[str],
    blank_idx: int,
    device: torch.device,
) -> tuple[np.ndarray, str, str]:
    """Run CRNN inference on a single preloaded sample dictionary.

    Args:
        model (torch.nn.Module): Pretrained CRNN model in eval mode.
        sample (dict): Dataset item containing `"img"` and `"label_str"`.
        char_list (list[str]): Ordered character vocabulary.
        blank_idx (int): Index of the CTC blank token.
        device (torch.device): Compute device.

    Returns:
        tuple[np.ndarray, str, str]: `(image_array, gt_text, pred_text)`.
    """
    img_tensor = sample["img"]
    gt_text = sample["label_str"]

    x = img_tensor.unsqueeze(0).to(device) if img_tensor.ndim == 3 else img_tensor.to(device)
    out = model(x)
    logits = out
    while isinstance(logits, (tuple, list)):
        logits = logits[0]

    if logits.ndim == 3 and logits.shape[1] == 1:
        pred_ids = logits[:, 0, :].argmax(dim=-1).cpu().tolist()
    else:
        pred_ids = logits[0, :, :].argmax(dim=-1).cpu().tolist()

    pred_text = ctc_greedy_decode(pred_ids, char_list, blank_idx)

    img_np = img_tensor.detach().cpu().numpy()
    if img_np.ndim == 3:
        img_np = img_np[0] if img_np.shape[0] == 1 else np.transpose(img_np, (1, 2, 0))

    return img_np, gt_text, pred_text


def compute_oov_stats(records: list[dict], char_list: list[str], blank_token: str) -> dict:
    """Quantify ground-truth characters outside the training charset.

    Args:
        records (list[dict]): Cached per-line prediction records.
        char_list (list[str]): Training charset tokens.
        blank_token (str): CTC blank token string to exclude.

    Returns:
        dict: OOV character set, total OOV occurrences, and affected line count.
    """
    vocab = set(char_list) - {blank_token}
    oov_chars: set[str] = set()
    oov_occurrences = 0
    affected_lines = 0

    for rec in records:
        line_oov = [ch for ch in rec["gt"] if ch not in vocab]
        if line_oov:
            affected_lines += 1
            oov_occurrences += len(line_oov)
            oov_chars.update(line_oov)

    return {
        "oov_chars": sorted(oov_chars),
        "oov_occurrences": oov_occurrences,
        "affected_lines": affected_lines,
    }


def evaluate_and_cache_dataset(
    name: str,
    dataset_path: Path,
    model: torch.nn.Module,
    char_list: list[str],
    char_dict: dict,
    cfg: Config,
    device: torch.device,
) -> dict:
    """Run official evaluation once and cache per-line predictions and metrics.

    Args:
        name (str): Dataset display label.
        dataset_path (Path): Dataset root directory.
        model (torch.nn.Module): Pretrained CRNN model in eval mode.
        char_list (list[str]): Ordered character vocabulary.
        char_dict (dict): Character-to-index dictionary.
        cfg (Config): Active runtime configuration.
        device (torch.device): Compute device.

    Returns:
        dict: Official summary, cached line records, aggregate sanity-check CER, and OOV stats.
    """
    from src.evaluate.supervised.eval_one_epoch_crnn import evaluate_one_epoch_crnn
    from src.data.global_values.text_global_values import BLANK_STR_TOKEN

    args = make_repo_args(cfg, dataset_path)
    dataset, loader = build_dataloader(cfg, dataset_path, char_dict, device)
    blank_idx = char_dict[BLANK_STR_TOKEN]
    ctc_loss_fn = torch.nn.CTCLoss(zero_infinity=True, reduction="mean")

    res = evaluate_one_epoch_crnn(args, loader, model, device, char_list, blank_idx, ctc_loss_fn)
    metrics = res["metrics_main"]

    records: list[dict] = []
    total_dist = 0
    total_chars = 0

    for idx in range(len(dataset)):
        sample = dataset[idx]
        img_np, gt_text, pred_text = predict_single_item(model, sample, char_list, blank_idx, device)
        ops = levenshtein_ops(gt_text, pred_text)
        wer = compute_wer(gt_text, pred_text)
        total_dist += ops["errors"]
        total_chars += ops["N"]
        records.append({
            "index": idx,
            "img": img_np,
            "gt": gt_text,
            "pred": pred_text,
            "wer": wer,
            **ops,
        })

    cache_cer = (total_dist / total_chars) if total_chars > 0 else 0.0
    oov_stats = compute_oov_stats(records, char_list, BLANK_STR_TOKEN)

    print("=" * 72)
    print(f"Dataset : {name} ({cfg.split}, n={len(dataset)})")
    metrics.print_cer_wer()
    print(f"Cache sanity CER : {cache_cer * 100:.2f}% ({total_dist}/{total_chars})")
    print(
        f"OOV GT chars     : {oov_stats['oov_occurrences']} occurrences across "
        f"{oov_stats['affected_lines']} lines {oov_stats['oov_chars']}"
    )

    return {
        "name": name,
        "n_samples": len(dataset),
        "summary_str": metrics.str_cer_wer(),
        "cache_cer": cache_cer,
        "oov_stats": oov_stats,
        "records": records,
    }


def export_random_samples(
    records: list[dict],
    cfg: Config,
    dataset_name: str,
    filename: str,
    k: int = 3,
) -> list[dict]:
    """Export k reproducible random line samples from cached records.

    Args:
        records (list[dict]): Cached records for a dataset split.
        cfg (Config): Active runtime configuration.
        dataset_name (str): Dataset label for figure titles.
        filename (str): Output PNG filename inside `cfg.output_dir`.
        k (int, optional): Number of samples to export. Defaults to 3.

    Returns:
        list[dict]: Selected sample records.
    """
    rng = random.Random(cfg.seed)
    chosen = rng.sample(records, k=min(k, len(records)))

    fig, axes = plt.subplots(len(chosen), 1, figsize=(14, 3.2 * len(chosen)))
    if len(chosen) == 1:
        axes = [axes]

    for ax, rec in zip(axes, chosen):
        ax.imshow(rec["img"], cmap="gray")
        ax.set_title(
            f"{dataset_name} | Index {rec['index']} | CER: {rec['cer']:.4f} "
            f"(S={rec['S']}, I={rec['I']}, D={rec['D']})\n"
            f"GT  : {rec['gt']}\n"
            f"Pred: {rec['pred']}",
            fontsize=10,
            loc="left",
            family="monospace",
        )
        ax.axis("off")

    plt.tight_layout()
    out_path = cfg.output_dir / filename
    fig.savefig(out_path, dpi=cfg.dpi, bbox_inches="tight")
    if cfg.show_plots:
        plt.show()
    plt.close(fig)
    print(f"Saved {dataset_name} sample figure: {out_path}")
    return chosen


def find_and_export_manual_cer_example(records: list[dict], cfg: Config) -> dict:
    """Select and export one Bentham line with readable errors for manual CER review.

    Args:
        records (list[dict]): Cached Bentham records.
        cfg (Config): Active runtime configuration.

    Returns:
        dict: Selected record including alignment strings.

    Raises:
        RuntimeError: If no cached record matches the selection criteria.
    """
    rng = random.Random(cfg.seed + 1)
    candidates = list(records)
    rng.shuffle(candidates)

    chosen = None
    for rec in candidates:
        if cfg.min_errors_for_manual_cer <= rec["errors"] <= 12 and 15 <= rec["N"] <= 70:
            chosen = rec
            break

    if chosen is None:
        raise RuntimeError("No sample matched the manual CER error criteria.")

    fig, ax = plt.subplots(figsize=(14, 3.6))
    ax.imshow(chosen["img"], cmap="gray")
    ax.set_title(
        f"Manual CER Line (Index {chosen['index']}) | "
        f"S={chosen['S']}, I={chosen['I']}, D={chosen['D']}, N={chosen['N']} -> "
        f"CER = ({chosen['S']}+{chosen['I']}+{chosen['D']})/{chosen['N']} = {chosen['cer']:.4f}\n"
        f"GT  : {chosen['gt']}\n"
        f"Pred: {chosen['pred']}",
        fontsize=10,
        loc="left",
        family="monospace",
    )
    ax.axis("off")

    out_path = cfg.output_dir / "part2b3_manual_cer_example.png"
    fig.savefig(out_path, dpi=cfg.dpi, bbox_inches="tight")
    if cfg.show_plots:
        plt.show()
    plt.close(fig)

    print("=" * 72)
    print(f"Part 2b.3 - Selected Line (index {chosen['index']}):")
    print(f"  GT   : {chosen['gt']!r}")
    print(f"  Pred : {chosen['pred']!r}")
    print(f"  S={chosen['S']}, I={chosen['I']}, D={chosen['D']}, N={chosen['N']}")
    print(f"  CER  : {chosen['errors']} / {chosen['N']} = {chosen['cer']:.4f}")
    print(f"  REF  : {chosen['align_ref']}")
    print(f"  HYP  : {chosen['align_hyp']}")
    print(f"  OPS  : {chosen['align_ops']}")
    return chosen


def rank_and_export_records(
    records: list[dict],
    cfg: Config,
    dataset_name: str,
    sort_by: str = "cer",
    min_chars: int | None = None,
) -> list[dict]:
    """Rank cached lines by CER or WER (filtering short lines) and export CSV.

    Args:
        records (list[dict]): Cached prediction records.
        cfg (Config): Active runtime configuration.
        dataset_name (str): Dataset display name.
        sort_by (str, optional): Metric key (`"cer"` or `"wer"`). Defaults to `"cer"`.
        min_chars (int | None, optional): Minimum GT character length. Defaults to
            `cfg.min_chars_for_ranking`.

    Returns:
        list[dict]: Sorted records.

    Raises:
        ValueError: If `sort_by` is neither `"cer"` nor `"wer"`.
    """
    metric = sort_by.lower()
    if metric not in {"cer", "wer"}:
        raise ValueError(f"sort_by must be 'cer' or 'wer', got {sort_by!r}")

    threshold = cfg.min_chars_for_ranking if min_chars is None else min_chars
    filtered = [r for r in records if r["N"] >= threshold and np.isfinite(r["cer"])]
    ranked = sorted(filtered, key=lambda r: (r[metric], r["errors"], r["cer"]), reverse=True)

    print("=" * 72)
    print(
        f"{dataset_name} - Top {min(cfg.top_k_ranking, len(ranked))} worst lines "
        f"(N>={threshold}) by {metric.upper()}:"
    )
    for rank, rec in enumerate(ranked[: cfg.top_k_ranking], start=1):
        print(
            f"{rank:2d}. idx={rec['index']:4d} | CER={rec['cer']:.4f} | WER={rec['wer']:.4f} | "
            f"err={rec['errors']:2d}/{rec['N']:2d} | GT={rec['gt']!r}"
        )

    csv_path = cfg.output_dir / f"ranked_{dataset_name.lower()}_by_{metric}.csv"
    fieldnames = ["rank", "index", "cer", "wer", "S", "I", "D", "N", "errors", "gt", "pred"]
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for rank, rec in enumerate(ranked, start=1):
            writer.writerow({"rank": rank, **{k: rec[k] for k in fieldnames if k != "rank"}})
    print(f"Saved ranking CSV: {csv_path}")
    return ranked


def export_all_lines(records: list[dict], cfg: Config, dataset_name: str) -> None:
    """Export annotated PNGs for every cached line in a dataset.

    Args:
        records (list[dict]): Cached records for a dataset split.
        cfg (Config): Active runtime configuration.
        dataset_name (str): Subfolder label under `output/all_lines/`.
    """
    out_dir = cfg.output_dir / "all_lines" / dataset_name.lower()
    out_dir.mkdir(parents=True, exist_ok=True)

    for rec in records:
        fig, ax = plt.subplots(figsize=(14, 3.6))
        ax.imshow(rec["img"], cmap="gray")
        ax.set_title(
            f"{dataset_name} (Index {rec['index']}) | "
            f"S={rec['S']}, I={rec['I']}, D={rec['D']}, N={rec['N']} -> CER={rec['cer']:.4f}\n"
            f"GT  : {rec['gt']}\n"
            f"Pred: {rec['pred']}",
            fontsize=10,
            loc="left",
            family="monospace",
        )
        ax.axis("off")
        fig.savefig(out_dir / f"{rec['index']:04d}_cer_{rec['cer']:.4f}.png", dpi=cfg.dpi, bbox_inches="tight")
        plt.close(fig)

    print(f"Exported {len(records)} annotated lines to {out_dir}")


def save_text_report(
    results: list[dict],
    bentham_samples: list[dict],
    washington_samples: list[dict],
    manual_ex: dict,
    bentham_ranked: list[dict],
    washington_ranked: list[dict],
    cfg: Config,
) -> None:
    """Write the complete evaluation summary, OOV stats, and top rankings to disk.

    Args:
        results (list[dict]): Cached evaluation results for each dataset.
        bentham_samples (list[dict]): Exported Bentham random samples.
        washington_samples (list[dict]): Exported Washington random samples.
        manual_ex (dict): Selected manual CER example.
        bentham_ranked (list[dict]): Ranked Bentham records.
        washington_ranked (list[dict]): Ranked Washington records.
        cfg (Config): Active runtime configuration.
    """
    report_path = cfg.output_dir / "assignment_3a_results.txt"
    lines = [
        "=== ASSIGNMENT 3A - HTR-CRNN EVALUATION ===",
        f"Checkpoint: {cfg.model_path.name}",
        "",
    ]

    for res in results:
        oov = res["oov_stats"]
        lines.append(
            f"[{res['name']}] (n={res['n_samples']}): {res['summary_str']} | "
            f"cache_CER={res['cache_cer'] * 100:.2f}% | "
            f"OOV={oov['oov_occurrences']} ({oov['affected_lines']} lines, {oov['oov_chars']})"
        )

    lines.append("\n=== PART 1D - RANDOM BENTHAM SAMPLES ===")
    for s in bentham_samples:
        lines.append(f"Index {s['index']} | CER={s['cer']:.4f} | GT={s['gt']!r} | Pred={s['pred']!r}")

    lines.append("\n=== DOMAIN SHIFT - RANDOM WASHINGTON SAMPLES ===")
    for s in washington_samples:
        lines.append(f"Index {s['index']} | CER={s['cer']:.4f} | GT={s['gt']!r} | Pred={s['pred']!r}")

    lines.append("\n=== PART 2B.3 - MANUAL CER EXAMPLE ===")
    lines.append(
        f"Index {manual_ex['index']} | S={manual_ex['S']}, I={manual_ex['I']}, "
        f"D={manual_ex['D']}, N={manual_ex['N']} | CER={manual_ex['cer']:.4f}"
    )
    lines.append(f"GT  : {manual_ex['gt']!r}")
    lines.append(f"Pred: {manual_ex['pred']!r}")
    lines.append(f"REF : {manual_ex['align_ref']}")
    lines.append(f"HYP : {manual_ex['align_hyp']}")
    lines.append(f"OPS : {manual_ex['align_ops']}")

    lines.append("\n=== TOP BENTHAM ERRORS (FILTERED) ===")
    for rank, rec in enumerate(bentham_ranked[: cfg.top_k_ranking], start=1):
        lines.append(f"{rank:2d}. idx={rec['index']:4d} | CER={rec['cer']:.4f} | GT={rec['gt']!r}")

    lines.append("\n=== TOP WASHINGTON ERRORS (FILTERED) ===")
    for rank, rec in enumerate(washington_ranked[: cfg.top_k_ranking], start=1):
        lines.append(f"{rank:2d}. idx={rec['index']:4d} | WER={rec['wer']:.4f} | GT={rec['gt']!r}")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved text report: {report_path}")


def main(cfg: Config) -> None:
    """Run the single-pass HTR-CRNN evaluation, ranking, and export pipeline.

    Args:
        cfg (Config): Active runtime configuration.
    """
    if str(cfg.repo_root) not in sys.path:
        sys.path.insert(0, str(cfg.repo_root))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Project root : {cfg.project_root}")
    print(f"Output dir   : {cfg.output_dir}")
    print(f"Device       : {device}")

    model, char_list, char_dict = load_charset_and_model(cfg, device)

    res_bentham = evaluate_and_cache_dataset("Bentham", cfg.bentham_dir, model, char_list, char_dict, cfg, device)
    res_washington = evaluate_and_cache_dataset(
        "Washington", cfg.washington_dir, model, char_list, char_dict, cfg, device
    )

    bentham_samples = export_random_samples(
        res_bentham["records"], cfg, "Bentham", "part1d_random_bentham_samples.png", k=3
    )
    washington_samples = export_random_samples(
        res_washington["records"], cfg, "Washington", "domain_shift_random_washington_samples.png", k=3
    )
    manual_ex = find_and_export_manual_cer_example(res_bentham["records"], cfg)

    bentham_ranked = rank_and_export_records(res_bentham["records"], cfg, "Bentham", sort_by="cer")
    washington_ranked = rank_and_export_records(res_washington["records"], cfg, "Washington", sort_by="wer")

    if cfg.save_all_lines:
        export_all_lines(res_bentham["records"], cfg, "Bentham")
        export_all_lines(res_washington["records"], cfg, "Washington")

    save_text_report(
        [res_bentham, res_washington],
        bentham_samples,
        washington_samples,
        manual_ex,
        bentham_ranked,
        washington_ranked,
        cfg,
    )


if __name__ == "__main__":
    cli_args = parse_args()
    main(build_config(cli_args))