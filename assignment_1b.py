"""
Course D7089E Document Analysis and Recognition
Assignment 1 Option B Lines and words with projection profiles

• Data: "Task B images.zip" (8 images). Use one sample for design, then run on all 8 without changing parameters.
• Tools: numpy, OpenCV, matplotlib
• Deliver: your script, one figure per step, and one image per detected line

Author: Mattias Westermark

Note: Gemini has been used as a sounding board as well as a programming partner.
"""

# %%
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

"""
Locations for image library and output folders for results.
"""

DATA_DIR = Path("data")
FIG_DIR = Path("output/figures")
LINES_DIR = Path("output/lines")
FIG_DIR.mkdir(parents=True, exist_ok=True)
LINES_DIR.mkdir(parents=True, exist_ok=True)

# Låsta parametrar från designbilden [0]
MAX_CHAR_GAP = 7
V_THRESH = 3.0
MIN_WORD_WIDTH = 3
MIN_WORD_HEIGHT = 10
MIN_INK = 15

EXPORT_LINES = True
SAVE_INSPECT_FIGS = True

IMAGE_PATHS  = sorted(
    p for p in DATA_DIR.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
)
print(f"Found {len(IMAGE_PATHS)} images:", [p.name for p in IMAGE_PATHS])


@dataclass
class Config:
    """
    Constants used for image processing.
    """

    adaptive_block_size: int = 51                                   # Used in adaptive threshold
    adaptive_c: int = 25                                            # Used in adaptive threshold

    border_min_area: int = 500                                      # Used in connected compounds

    binarization_method: Literal["otsu", "adaptive"] = "otsu"   # Method selector for program run

    h_line_min_run: int = 400                                       # Used for detecting horisontal ink runs of a certain length
    v_line_min_run: int = 500                                       # Used for detecting vertical ink runs of a certain length
    line_max_gap: int = 20                                          # Used for bridging gaps in ink runs
    border_pad: int = 15                                            # Used as margin around content borders


@dataclass
class XYNode:
    bbox: tuple[int, int, int, int]
    depth: int = 0
    split_axis: str | None = None
    children: list["XYNode"] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


def save_and_show(fig, filename: str | None = None, show: bool = True) -> None:
    if filename:
        fig.savefig(FIG_DIR / filename, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def remove_border_components(
        binary_img: np.ndarray,
        min_area: int,
        connectivity: int = 8,
) -> tuple[np.ndarray, int, int]:
    """
    Function for finding and removing connected components in
    contact with the image borders.

    Input:
        binary_img: the image file to be analysed
        min_area: the minimum size of connected components to be removed
        connectivity: N4 or N8 connectivity

    Output:
        cleaned: an image file with the border components removed
        removed_count: the number of removed components
        num_labels: the number of connected components
    """
    h, w = binary_img.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_img, connectivity=connectivity
    )

    cleaned = binary_img.copy()                     # Work on a copy, not the original image
    removed_count = 0

    for label_id in range(1, num_labels):           # Start on index 1, since 0 is background
        x = stats[label_id, cv2.CC_STAT_LEFT]
        y = stats[label_id, cv2.CC_STAT_TOP]
        bw = stats[label_id, cv2.CC_STAT_WIDTH]
        bh = stats[label_id, cv2.CC_STAT_HEIGHT]
        area = stats[label_id, cv2.CC_STAT_AREA]

        touches_border = (x == 0) or (y == 0) or (x + bw == w) or (y + bh == h)
        if touches_border and area >= min_area:
            cleaned[labels == label_id] = 0         # Replace '1' with '0' in the cleaned image
            removed_count += 1

    return cleaned, removed_count, num_labels


def longest_ink_run_1d(line: np.ndarray) -> int:
    """
    Function for detecting the longest consecutive run of black pixels.

    Input:
        img_bin_clean: Thresholded and cleaned from connected
        components on the image border.

    Output:
        The longest consecutive sequence of black pixels per row
    """

    binary = (line > 0).astype(np.int8)             # Allows for negative numbers compared to uint8
    padded = np.concatenate(([0], binary, [0]))     # Add 0 before start and after end of line
    diffs = np.diff(padded)

    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)

    if len(starts) == 0:
        return 0
    return int((ends - starts).max())


def find_line_intervals(
    profile: np.ndarray,
    threshold: int,
    max_gap: int = 20,
) -> list[tuple[int, int]]:
    """
    Group projection profile indices where profile is bigger than threshold.
    Indices within max_gap pixels are grouped to the same line.
    """

    idx = np.flatnonzero(profile >= threshold)
    if len(idx) == 0:
        return []

    splits = np.flatnonzero(np.diff(idx) > max_gap) + 1
    groups = np.split(idx, splits)
    return [(int(g[0]), int(g[-1])) for g in groups]


def build_xy_tree(
    img_bin: np.ndarray,
    bbox: tuple[int, int, int, int],
    axis: str = "y",
    depth: int = 0,
    max_depth: int = 2,
    min_run_ratio: float = 0.20,
    min_zone_size: int = 200,
    max_gap: int = 20,
    cut_pad: int = 10,
) -> XYNode:
    node = XYNode(bbox=bbox, depth=depth)
    if depth >= max_depth:
        return node

    x0, y0, x1, y1 = bbox
    roi = img_bin[y0:y1, x0:x1]
    h, w = roi.shape

    if axis == "y":
        profile = np.array([longest_ink_run_1d(row) for row in roi])
        thresh = max(200, int(w * min_run_ratio))
        span = h
    else:
        profile = np.array([longest_ink_run_1d(col) for col in roi.T])
        thresh = max(200, int(h * min_run_ratio))
        span = w

    cuts = [
        (s, e)
        for s, e in find_line_intervals(profile, threshold=thresh, max_gap=max_gap)
        if s >= min_zone_size and (span - e) >= min_zone_size
    ]
    if not cuts:
        return node

    node.split_axis = axis
    next_axis = "x" if axis == "y" else "y"
    bounds = [0]
    for s, e in cuts:
        bounds.extend([max(0, s - cut_pad), min(span, e + cut_pad)])
    bounds.append(span)

    for i in range(0, len(bounds), 2):
        a, b = bounds[i], bounds[i + 1]
        if b - a < min_zone_size:
            continue
        child_bbox = (x0, y0 + a, x1, y0 + b) if axis == "y" else (x0 + a, y0, x0 + b, y1)
        node.children.append(
            build_xy_tree(
                img_bin,
                child_bbox,
                axis=next_axis,
                depth=depth + 1,
                max_depth=max_depth,
                min_run_ratio=min_run_ratio,
                min_zone_size=min_zone_size,
                max_gap=max_gap,
                cut_pad=cut_pad,
            )
        )

    return node


def get_xy_leaves(node: XYNode) -> list[XYNode]:
    if node.is_leaf:
        return [node]
    leaves: list[XYNode] = []
    for child in node.children:
        leaves.extend(get_xy_leaves(child))
    return leaves


def tight_bbox(
        img_bin: np.ndarray,
        bbox: tuple[int, int, int, int],
        min_ink: int = 3,
        pad: int = 12,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    roi = img_bin[y0:y1, x0:x1]
    rows = np.flatnonzero(roi.sum(axis=1) >= min_ink)
    cols = np.flatnonzero(roi.sum(axis=0) >= min_ink)
    if len(rows) == 0 or len(cols) == 0:
        return bbox

    nx0 = max(x0, x0 + int(cols[0]) - pad)
    ny0 = max(y0, y0 + int(rows[0]) - pad)
    nx1 = min(x1, x0 + int(cols[-1]) + 1 + pad)
    ny1 = min(y1, y0 + int(rows[-1]) + 1 + pad)
    return (nx0, ny0, nx1, ny1)


def print_xy_tree(node: XYNode, prefix: str = "") -> None:
    x0, y0, x1, y1 = node.bbox
    kind = "LEAF" if node.is_leaf else f"SPLIT({node.split_axis.upper()})"
    print(f"{prefix}{kind} x=[{x0}, {x1}], y=[{y0}, {y1}] ({x1 - x0}x{y1 - y0} px)")
    for child in node.children:
        print_xy_tree(child, prefix + " ")


def segment_lines_from_profile(
        roi: np.ndarray,
        h_proj: np.ndarray,
        col_bbox: tuple[int, int, int, int],
        thresh_pct: float = 0.0,
        max_gap: int = 2,
        min_height: int = 10,
        x_pad: int = 4,
        y_pad: int = 0,
) -> list[tuple[int, int, int, int]]:
        x0, y0, x1, y1 = col_bbox
        h, w = roi.shape

        thresh = max(1.0, (thresh_pct / 100.0) * float(h_proj.max()))
        intervals = find_line_intervals(h_proj, threshold=thresh, max_gap=max_gap)

        line_boxes: list[tuple[int, int, int, int]] = []
        for s, e in intervals:
            if (e - s + 1) < min_height:
                continue

            line_strip = roi[s : e + 1, :]
            cols = np.flatnonzero(line_strip.sum(axis=0) > 0)
            if len(cols) == 0:
                continue

            lx0 = x0 + max(0, int(cols[0]) - x_pad)
            lx1 = x0 + min(w, int(cols[-1]) + 1 + x_pad)
            ly0 = y0 + max(0, s - y_pad)
            ly1 = y0 + min(h, e + 1  + y_pad)
            line_boxes.append((lx0, ly0, lx1, ly1))

        return line_boxes


def segment_words_from_line(
    roi: np.ndarray,
    v_proj: np.ndarray,
    line_bbox: tuple[int, int, int, int],
    max_char_gap: int = 7,
    v_thresh: float = 3.0,
    min_word_width: int = 3,
    min_word_height: int = 10,
    min_ink: int = 15,
    tight_y: bool = True,
) -> list[tuple[int, int, int, int]]:
    """Separerar ord i en textrad via den vertikala profilen och returnerar globala ordrutor."""
    lx0, ly0, lx1, ly1 = line_bbox
    intervals = find_line_intervals(v_proj, threshold=v_thresh, max_gap=max_char_gap)

    word_boxes: list[tuple[int, int, int, int]] = []
    for s, e in intervals:
        if (e - s + 1) < min_word_width:
            continue

        word_roi = roi[:, s : e + 1]
        if int(word_roi.sum()) < min_ink:
            continue

        rows = np.flatnonzero(word_roi.sum(axis=1) > 0)
        if len(rows) == 0:
            continue

        word_h = int(rows[-1]) - int(rows[0]) + 1
        if word_h < min_word_height:
            continue

        wy0 = ly0 + int(rows[0]) if tight_y else ly0
        wy1 = ly0 + int(rows[-1]) + 1 if tight_y else ly1
        wx0 = lx0 + s
        wx1 = lx0 + e + 1
        word_boxes.append((wx0, wy0, wx1, wy1))

    return word_boxes


def measure_word_gaps(
    words_by_col: dict[str, list[list[tuple[int, int, int, int]]]],
) -> list[int]:
    """Mäter horisontellt avstånd (px) mellan varje angränsande ordpar på samma rad."""
    gaps: list[int] = []
    for col_words in words_by_col.values():
        for line_words in col_words:
            for (lx0, _, lx1, _), (rx0, _, rx1, _) in zip(line_words, line_words[1:]):
                gap = rx0 - lx1
                if gap > 0:
                    gaps.append(gap)
    return gaps

cfg = Config()

# %%
"""
Part 1) Binarization
    a) Load the first image from the dataset.
    b) Convert it to grayscale.
    c) Plot the grey histogram.
"""

sample_path = IMAGE_PATHS[0]
img_bgr = cv2.imread(str(sample_path))
assert img_bgr is not None, f"Could not read {sample_path}"

img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
print(f"{sample_path.name}: shape={img_gray.shape}, dtype={img_gray.dtype}")
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)  # Convert to RGB for viewing purposes

fig, axes = plt.subplots(1, 3, figsize=(16, 6))

axes[0].imshow(img_rgb)
axes[0].set_title(f"Original: {sample_path.name}")
axes[0].axis("off")

axes[1].imshow(img_gray, cmap="gray")
axes[1].set_title(f"Grayscale: {sample_path.name}")
axes[1].axis("off")

axes[2].hist(img_gray.ravel(), bins=256, range=(0, 256), color="black")
axes[2].set_title("Grayscale Histogram")
axes[2].set_xlabel("Intensity (0 = black, 255 = white)")
axes[2].set_ylabel("Pixel count")

save_and_show(fig, f"{sample_path.stem}_p1a_gray_histogram.png")

"""
What parts of the histogram corresponds to the image?
Select a intensity range and plot that range.
"""

low = 50
high = 100

mask = (img_gray >= low) & (img_gray <= high)
plt.figure(figsize=(6, 6))
plt.imshow(mask, cmap="gray_r")
plt.title(f"Pixels with intensity {low}-{high}")
plt.axis("off")
plt.show()


# %%
"""
Part 1) Binarization
    d) Threshold using the Otsu threshold such that ink pixels have a value of 1.
"""

otsu_thresh, img_otsu = cv2.threshold(
    img_gray,
    0,
    1,                                          # Set max value
    cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU     # INVERT: points below threshold gets max value
)

ink_ratio = img_otsu.mean() * 100
print(f"Otsu treshold: {otsu_thresh:.1f}")
print(f"Unique values: {np.unique(img_otsu)}, ink ratio: {ink_ratio:.2f}%")

fig, axes = plt.subplots(1, 3, figsize=(16, 6))

axes[0].imshow(img_rgb)
axes[0].set_title(f"Original: {sample_path.name}")
axes[0].axis("off")

axes[2].hist(img_gray.ravel(), bins=256, range=(0, 256), color="gray")
axes[2].axvline(otsu_thresh, color="red", linestyle="--", label=f"Otsu = {otsu_thresh:.1f}")
axes[2].set_title(f"Histogram & Otsu threshold ({sample_path.name})")
axes[2].set_xlabel("Intensity")
axes[2].set_ylabel("Pixel count")
axes[2].legend()

axes[1].imshow(img_otsu, cmap="gray_r", vmin=0, vmax=1)
axes[1].set_title(f"Otsu binarized (ink = 1, T = {otsu_thresh:.1f})")
axes[1].axis("off")

save_and_show(fig, f"{sample_path.stem}_p1d_otsu.png")

# %%
"""
Part 1) Binarization
    e) Threshold using an adaptive threshold and compare results
       especially on the stains.
"""

img_adaptive = cv2.adaptiveThreshold(
    img_gray,
    maxValue=1,                                     # Set max value
    adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,  # Centroid gets more attention
    #adaptiveMethod=cv2.ADAPTIVE_THRESH_MEAN_C,     # Look at the mean for the block
    thresholdType=cv2.THRESH_BINARY_INV,            # INVERT: points below threshold gets max value
    blockSize=cfg.adaptive_block_size,
    C=cfg.adaptive_c
)

print(
    f"Adaptive (blockSize={cfg.adaptive_block_size}, C={cfg.adaptive_c}) - "
    f"Unique values: {np.unique(img_adaptive)}, ink ratio: {img_adaptive.mean() * 100:.2f}%"
)

"""
Compare the results from the Otsu and Adaptive thresholding.
Pixels available in Otsu and Adaptive are black.
Pixels only available in Otsu are red.
Pixels only available in Adaptive are blue.
The result is plotted.
"""

diff_rgb = np.ones((*img_gray.shape, 3), dtype=np.float32)
both = (img_otsu == 1) & (img_adaptive == 1)
only_otsu = (img_otsu == 1) & (img_adaptive == 0)
only_adaptive = (img_otsu == 0) & (img_adaptive == 1)
diff_rgb[both] = [0.0, 0.0, 0.0]
diff_rgb[only_otsu] = [0.85, 0.15, 0.15]
diff_rgb[only_adaptive] = [0.15, 0.35, 0.85]

fig, axes = plt.subplots(1, 4, figsize=(20, 6))

axes[0].imshow(img_rgb)
axes[0].set_title(f"Original: {sample_path.name}")
axes[0].axis("off")

axes[1].imshow(img_otsu, cmap="gray_r", vmin=0, vmax=1)
axes[1].set_title(f"Otsu (T = {otsu_thresh:.1f})")
axes[1].axis("off")

axes[2].imshow(img_adaptive, cmap="gray_r", vmin=0, vmax=1)
axes[2].set_title(f"Adaptive Gaussian (block={cfg.adaptive_block_size}, C={cfg.adaptive_c})")
axes[2].axis=("off")

axes[3].imshow(diff_rgb)
axes[3].set_title("Difference (Black=both, Red=Otsu, Blue=Adaptive)")
axes[3].axis=("off")

save_and_show(fig, f"{sample_path.stem}_p1e_otsu_vs_adaptive.png")

# %%
"""
Map image files to dictionary to be able to easily
switch between Otsu and Adaptive in the coming analysis.
"""

binarized_images = {
    "otsu": img_otsu,
    "adaptive": img_adaptive,
}

method = cfg.binarization_method
img_bin = binarized_images[method]

# %%
"""
Part 1) Binarization
    f) Choose one of the binarized images to continue with. Calculate all
       all the connected components in it. Delete the large components
       that are adjacent to the image (not page) borders. Use this in the
       following section.
"""

img_bin_clean, n_removed, num_labels = remove_border_components(
    img_bin, min_area=cfg.border_min_area, connectivity=8
)

print(f"Number of connected components: {num_labels} (background = 0 + {num_labels - 1}) pcs.")
print(f"Removed components (area >= {cfg.border_min_area}): {n_removed} pcs.")

fig, axes = plt.subplots(1, 3, figsize=(18,8))

axes[0].imshow(img_rgb)
axes[0].set_title(f"Original: {sample_path.name}")
axes[0].axis("off")

axes[1].imshow(img_bin, cmap="gray_r", vmin=0, vmax=1)
if method == "adaptive":
    axes[1].set_title(f"{method.capitalize()} before (block={cfg.adaptive_block_size}, C={cfg.adaptive_c})")
elif method == "otsu":
    axes[1].set_title(f"{method.capitalize()} before (Otsu Threshold={otsu_thresh})")
axes[1].axis("off")

axes[2].imshow(img_bin_clean, cmap="gray_r", vmin=0, vmax=1)
axes[2].set_title(f"{method.capitalize()} after ({n_removed} connected components removed)")
axes[2].axis("off")

save_and_show(fig, f"{sample_path.stem}_p1f_{method}_removed.png")

"""
What parts of the image was removed?
Compare the original with the cleaned image.
"""

removed_mask = (img_bin == 1) & (img_bin_clean == 0)

vis = np.ones((*img_bin.shape, 3), dtype=np.float32)
vis[img_bin_clean == 1] = [0.0, 0.0, 0.0]   # Black for remaining parts
vis[removed_mask] = [0.85, 0.15, 0.15]      # Red for removed components

plt.figure(figsize=(8, 8))
plt.imshow(vis)
plt.title(f"Removed border components: ({n_removed} pcs)")
plt.axis("off")
plt.show()

# %%
"""
Part 2) Extract Ruling Lines and Layout
    a) For every row
        *) calculate and plot a projection profile.
        *) Also calculate and plot the count of the
           longest ink run (number of consecutive
           black pixels.)
        Which would better separate a drawn rule from text?
"""

h_proj = img_bin_clean.sum(axis=1)

y = np.arange(len(h_proj))

h_longest_run = np.array([longest_ink_run_1d(row) for row in img_bin_clean])

max_run = h_longest_run.max()
max_run_row = int(np.argmax(h_longest_run))
print(f"Longest horisontal ink run: {max_run} px on row y = {max_run_row}")

fig, axes = plt.subplots(1, 3, figsize=(14,8), sharey=True, gridspec_kw={"width_ratios": [1.5, 1, 1]})

axes[0].imshow(img_bin_clean, cmap="gray_r", vmin=0, vmax=1)
axes[0].set_title(f"{method.capitalize()} - cleaned")
axes[0].set_ylabel("Row (y)")

axes[1].plot(h_proj, y, color="black", linewidth=0.7)
axes[1].set_title("Horizontal projection profile")
axes[1].set_xlabel("Ink pixels per row")
axes[1].grid(True, alpha=0.3)

axes[2].plot(h_longest_run, y, color="tab:red", linewidth=0.7)
axes[2].set_title("Longest horizontal ink run")
axes[2].set_xlabel("Max consecutive ink pixels")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()

save_and_show(fig, f"{sample_path.stem}_p2a_{method}_h_proj.png")

# %%
"""
Part 2) Extract Ruling Lines and Layout
    b) For every column
        *) calculate and plot a projection profile.
        *) Also calculate and plot the count of the
           longest ink run (number of consecutive
           black pixels.)
        Which would better separate a drawn rule from text?
"""

v_proj = img_bin_clean.sum(axis=0)

x = np.arange(len(v_proj))

v_longest_run = np.array([longest_ink_run_1d(col) for col in img_bin_clean.T])

max_run = v_longest_run.max()
max_run_col = int(np.argmax(v_longest_run))
print(f"Longest vertical ink run: {max_run} px on col x = {max_run_col}")

fig, axes = plt.subplots(3, 1, figsize=(6,14), sharex=True, gridspec_kw={"height_ratios": [3.5, 1, 1]})

axes[0].imshow(img_bin_clean, cmap="gray_r", vmin=0, vmax=1)
axes[0].set_title(f"{method.capitalize()} - cleaned")
axes[0].set_ylabel("Row (y)")

axes[1].plot(x, v_proj, color="black", linewidth=0.7)
axes[1].set_title("Vertical projection profile")
axes[1].set_ylabel("Ink pixels per column")
axes[1].grid(True, alpha=0.3)

axes[2].plot(x, v_longest_run, color="tab:red", linewidth=0.7)
axes[2].set_title("Longest vertical ink run")
axes[2].set_ylabel("Max consecutive ink pixels")
axes[2].set_xlabel("Col (x)")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()

save_and_show(fig, f"{sample_path.stem}_p2b_{method}_v_proj.png")

# %%
"""
Part 2) Extract Ruling Lines and Layout
    c) Use these results to find the page content border and to
       separate the header from the two columns of text.
"""

h_hits = np.flatnonzero(h_longest_run >= 400)   # Identify the longest horisontal ink runs
v_hits = np.flatnonzero(v_longest_run >= 500)   # Identify the longest vertical ink runs

print("Horisontal hits (y):", h_hits)
print("Vertical hits (x):", v_hits)

h_lines = find_line_intervals(                  # Group together neighboring horisontal ink runs
    h_longest_run, threshold=cfg.h_line_min_run, max_gap=cfg.line_max_gap
)
v_lines = find_line_intervals(                  # Group together neighboring vertical ink runs
    v_longest_run, threshold=cfg.v_line_min_run, max_gap=cfg.line_max_gap
)

print("Horisontal lines: ", h_lines)
print("Vertical lines: ", v_lines)

# Corners of the outer frame
y_top = h_lines[0][1]
y_bottom = h_lines[-1][0]
x_left = v_lines[0][1]
x_right =v_lines[-1][0]

# Header separator, search in top half
mid_y = (y_top + y_bottom) / 2
header_candidates = [line for line in h_lines[1:-1] if line[0] < mid_y]
y_hdr_top, y_hdr_bottom = header_candidates[0]

# Cut content, header and body
pad = 15
img_content = img_bin_clean[y_top + pad : y_bottom - pad, x_left + pad : x_right - pad]
img_header = img_bin_clean[y_top + pad : y_hdr_top - pad, x_left + pad : x_right - pad]
img_body = img_bin_clean[y_hdr_bottom + pad : y_bottom - pad, x_left + pad : x_right - pad]

print(f"Content border: x=[{x_left}, {x_right}], y= [{y_top}, {y_bottom}]")
print(f"Header separator: y=[{y_hdr_top}, {y_hdr_bottom}]")
print(f"Shapes -> content: {img_content.shape}, header: {img_header.shape}, body: {img_body.shape}")

fig = plt.figure(figsize=(12, 8))
gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1], height_ratios=[1, 3.5])

ax_full = fig.add_subplot(gs[:, 0])
ax_hdr = fig.add_subplot(gs[0, 1])
ax_body = fig.add_subplot(gs[1, 1])

ax_full.imshow(img_bin_clean, cmap="gray_r", vmin=0, vmax=1)
rect = patches.Rectangle(
    (x_left, y_top),
    x_right - x_left,
    y_bottom - y_top,
    linewidth=2,
    edgecolor="tab:blue",
    facecolor="none",
    label="Content border",
)
ax_full.add_patch(rect)
ax_full.hlines(
    y=(y_hdr_top + y_hdr_bottom) / 2,
    xmin=x_left,
    xmax=x_right,
    colors="tab:red",
    linestyles="--",
    linewidth=2,
    label="Header separator",
)
ax_full.set_title(f"{method.capitalize()} - detected borders")
ax_full.legend(loc="lower right")
ax_full.axis("off")

ax_hdr.imshow(img_header, cmap="gray_r", vmin=0, vmax=1)
ax_hdr.set_title("Separated header")
ax_hdr.axis("off")

ax_body.imshow(img_body, cmap="gray_r", vmin=0, vmax=1)
ax_body.set_title("Separated two-column body")
ax_body.axis("off")

plt.tight_layout()
save_and_show(fig, f"{sample_path.stem}_p2c_{method}_boarder_and_header.png")



# %%
"""
Part 2) Extract Ruling Lines and Layout
    d) Use these results to perform an X-Y tree page segmentation
       within the fram to separate the header from the two
       columns. Draw boxes around each text zone.
"""

frame_bbox = (x_left + pad, y_top + pad, x_right - pad, y_bottom - pad)

xy_root = build_xy_tree(
    img_bin_clean,
    bbox=frame_bbox,
    axis="y",
    max_depth=2,
    min_run_ratio=0.20,
    min_zone_size=200,
    max_gap=cfg.line_max_gap,
    cut_pad=10,
)

print("X-Y Tree structure:")
print_xy_tree(xy_root)

leaves = get_xy_leaves(xy_root)
zone_boxes = [tight_bbox(img_bin_clean, leaf.bbox) for leaf in leaves]

fig, ax = plt.subplots(figsize=(8, 11))
ax.imshow(img_bin_clean, cmap="gray_r", vmin=0, vmax=1)

fx0, fy0, fx1, fy1 = frame_bbox
ax.add_patch(
    patches.Rectangle(
        (fx0, fy0),
        fx1 - fx0,
        fy1 - fy0,
        linewidth=1.5,
        linestyle="--",
        edgecolor="gray",
        facecolor="none",
        label="Content frame",
    )
)

colors = ["tab:red", "tab:blue", "tab:green", "tab:orange"]
for idx, (bx0, by0, bx1, by1) in enumerate(zone_boxes, start=1):
    color = colors[(idx - 1) % len(colors)]
    ax.add_patch(
        patches.Rectangle(
            (bx0, by0),
            bx1 - bx0,
            by1 - by0,
            linewidth=2.5,
            edgecolor=color,
            facecolor="none",
        )
    )
    ax.text(
        bx0 + 15,
        by0 + 45,
        f"Zone {idx}",
        color=color,
        fontsize=11,
        fontweight="bold",
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": color, "pad": 2},
    )

print("Zone boxes:", zone_boxes)

ax.set_title(f"{method.capitalize()} - X-Y Tree segmentation ({len(zone_boxes)} zones)")
ax.axis("off")

plt.tight_layout()
save_and_show(fig, f"{sample_path.stem}_p2d_{method}_xy_tree.png")


# %%
"""
Part 3) Extract Text Lines
    a) Within the two tallest columns calculate and plot
       a Horizontal projection profile.
"""

body_node = xy_root.children[-1] if xy_root.split_axis == "y" else xy_root
column_boxes = [tight_bbox(img_bin_clean, leaf.bbox) for leaf in get_xy_leaves(body_node)]

columns = [(f"Column {i}", box) for i, box in enumerate(column_boxes, start=1)]
col_profiles = {}

n_cols = len(columns)
fig, axes = plt.subplots(
    n_cols, 2,
    figsize=(12, 7 * n_cols),
    gridspec_kw={"width_ratios": [1, 1.4]},
    squeeze=False,
)

for row_idx, (name, (x0, y0, x1, y1)) in enumerate(columns):
    roi = img_bin_clean[y0:y1, x0:x1]
    h_proj_col = roi.sum(axis=1)
    y_coords = np.arange(y0, y1)

    col_profiles[name] = {
        "bbox": (x0, y0, x1, y1),
        "roi": roi,
        "h_proj": h_proj_col,
        "y_coords": y_coords,
    }

    ax_img, ax_prof = axes[row_idx]
    ax_img.imshow(roi, cmap="gray_r", vmin=0, vmax=1, extent=[x0, x1, y1, y0])
    ax_img.set_title(f"{method.capitalize()} - {name}")
    ax_img.set_ylabel("Row (y)")
    ax_img.set_xlabel("Col (x)")

    ax_prof.plot(h_proj_col, y_coords, color="black", linewidth=0.7)
    ax_prof.set_ylim(y1, y0)
    ax_prof.set_title(f"{name} - horizontal projection profile")
    ax_prof.set_xlabel("Ink pixels per row")
    ax_prof.grid(True, alpha=0.3)

    """
    thresh_3pct = 0.03 * h_proj_col.max()
    ax_prof.axvline(
        thresh_3pct, color="tab:red", linestyle="--", linewidth=1,
        label=f"3 % of max {thresh_3pct:.1f} px",
    )
    ax_prof.legend(loc="lower right")
    """

plt.tight_layout()
save_and_show(fig, f"{sample_path.stem}_p3a_{method}_column_h_proj.png")

# %%
"""
Part 3) Extract Text Lines
    b) Use the projection profiles to separate the lines of text.
"""

lines_0pct: dict[str, list[tuple[int, int, int, int]]] = {}

for col_name, data in col_profiles.items():
    boxes = segment_lines_from_profile(
        roi=data["roi"],
        h_proj=data["h_proj"],
        col_bbox=data["bbox"],
        thresh_pct=0.0,
        max_gap=2,
        min_height=10,
        x_pad=4,
        y_pad=0,
    )
    lines_0pct[col_name] = boxes

    heights = [ly1 - ly0 for _, ly0, _, ly1 in boxes]
    if heights:
        print(
            f"  {col_name}: {len(boxes)} lines | "
            f"height min={min(heights)}, median={np.median(heights):.1f}, max={max(heights)} px"
        )
    else:
        print(f"  {col_name}: 0 lines.")

bx0, by0, bx1, by1 = body_node.bbox
fig, ax = plt.subplots(figsize=(9, 12))
ax.imshow(img_bin_clean, cmap="gray_r", vmin=0, vmax=1)

line_colors = ["tab:blue", "tab:orange"]
total_lines = 0
for col_name, boxes in lines_0pct.items():
    total_lines += len(boxes)
    for i, (lx0, ly0, lx1, ly1) in enumerate(boxes):
        ax.add_patch(
            patches.Rectangle(
                (lx0, ly0),
                lx1 - lx0,
                ly1 - ly0,
                linewidth=1.2,
                edgecolor=line_colors[i % 2],
                facecolor="none"
            )
        )


ax.set_xlim(bx0 - 20, bx1 + 20)
ax.set_ylim(by1 + 20, by0 - 20)
ax.set_title(f"{method.capitalize()} - text lines at 0 % threshold ({total_lines})")
ax.axis("off")

plt.tight_layout()
save_and_show(fig, f"{sample_path.stem}_p3b_{method}_text_lines_0pct.png")

# %%
"""
Part 3) Extract Text Lines
    c) Compare profile thresholds at 0 vs 3 % of the maximum.
       Look at the descenders.
    d) Draw boxes around each line of text.
"""

lines_3pct: dict[str, list[tuple[int, int, int, int]]] = {}

print("=== 3c: Comparison 0% vs 3% threshold ===")
for col_name, data in col_profiles.items():
    boxes_3 = segment_lines_from_profile(
        roi=data["roi"],
        h_proj=data["h_proj"],
        col_bbox=data["bbox"],
        thresh_pct=3.0,
        max_gap=2,
        min_height=10,
        x_pad=4,
        y_pad=0,
    )
    lines_3pct[col_name] = boxes_3

    thresh_px = max(1.0, 0.03 * float(data["h_proj"].max()))
    h0 = [ly1 - ly0 for _, ly0, _, ly1 in lines_0pct[col_name]]
    h3 = [ly1 - ly0 for _, ly0, _, ly1 in boxes_3]

    print(f"\n{col_name} (3% threshold = {thresh_px:.1f} px):")
    if h0:
        print(f"  0%: {len(h0):2d} lines | min={min(h0):2d}, median={np.median(h0):4.1f}, max={max(h0):3d} px")
    if h3:
        print(f"  3%: {len(h3):2d} lines | min={min(h3):2d}, median={np.median(h3):4.1f}, max={max(h3):3d} px")

# --- Figur 1: Översikt 0 % mot 3 % ---
bx0, by0, bx1, by1 = body_node.bbox
fig, axes = plt.subplots(1, 2, figsize=(15, 11))
line_colors = ["tab:blue", "tab:orange"]

for ax, (label, line_dict) in zip(axes, [("0%", lines_0pct), ("3%", lines_3pct)]):
    ax.imshow(img_bin_clean, cmap="gray_r", vmin=0, vmax=1)
    total = 0
    for col_name, boxes in line_dict.items():
        total += len(boxes)
        for i, (lx0, ly0, lx1, ly1) in enumerate(boxes):
            ax.add_patch(
                patches.Rectangle(
                    (lx0, ly0),
                    lx1 - lx0,
                    ly1 - ly0,
                    linewidth=1.2,
                    edgecolor=line_colors[i % 2],
                    facecolor="none",
                )
            )
    ax.set_xlim(bx0 - 20, bx1 + 20)
    ax.set_ylim(by1 + 20, by0 - 20)
    ax.set_title(f"{method.capitalize()} – threshold {label} ({total} lines)")
    ax.axis("off")

plt.tight_layout()
save_and_show(fig, f"{sample_path.stem}_p3c_{method}_compare_0_vs_3pct.png")

# --- Figur 2: Inzoomad detaljvy runt högsta 0 %-rutan per kolumn ---
n_cols = len(col_profiles)
fig_z, axes_z = plt.subplots(n_cols, 2, figsize=(13, 4.2 * n_cols), squeeze=False)

for row_idx, (col_name, data) in enumerate(col_profiles.items()):
    cx0, cy0, cx1, cy1 = data["bbox"]
    boxes_0 = lines_0pct[col_name]
    if not boxes_0:
        continue

    # Välj högsta rutan från 0 % (typiskt sammanslagna rader)
    tallest = max(boxes_0, key=lambda b: b[3] - b[1])
    zy0 = max(cy0, tallest[1] - 40)
    zy1 = min(cy1, tallest[3] + 40)

    for col_idx, (label, boxes) in enumerate([("0%", boxes_0), ("3%", lines_3pct[col_name])]):
        ax = axes_z[row_idx, col_idx]
        ax.imshow(img_bin_clean, cmap="gray_r", vmin=0, vmax=1)

        for i, (lx0, ly0, lx1, ly1) in enumerate(boxes):
            if ly1 < zy0 or ly0 > zy1:
                continue
            ax.add_patch(
                patches.Rectangle(
                    (lx0, ly0),
                    lx1 - lx0,
                    ly1 - ly0,
                    linewidth=1.6,
                    edgecolor=line_colors[i % 2],
                    facecolor="none",
                )
            )

        ax.set_xlim(cx0 - 10, cx1 + 10)
        ax.set_ylim(zy1, zy0)
        ax.set_title(f"{col_name} – zoom at {label} (y=[{zy0}, {zy1}])")
        ax.axis("off")

plt.tight_layout()
save_and_show(fig_z, f"{sample_path.stem}_p3c_{method}_zoom_descenders.png")

# %%
"""
Part 4) Extract Text Lines
    a) Within each text row calculate and plot a vertical projection profile.
"""

# Beräkna vertikal projektionsprofil för samtliga textrader (från 3 %-segmenteringen)
line_v_profiles: dict[str, list[dict]] = {}

for col_name, boxes in lines_3pct.items():
    col_list = []
    for line_idx, (lx0, ly0, lx1, ly1) in enumerate(boxes, start=1):
        roi = img_bin_clean[ly0:ly1, lx0:lx1]
        v_proj = roi.sum(axis=0)
        col_list.append({
            "line_idx": line_idx,
            "bbox": (lx0, ly0, lx1, ly1),
            "roi": roi,
            "v_proj": v_proj,
            "x_coords": np.arange(lx0, lx1),
        })
    line_v_profiles[col_name] = col_list
    print(f"{col_name}: computed vertical profiles for {len(col_list)} lines")

# Välj ut ett par representativa rader per kolumn för att plotta
samples_to_plot = []
for col_name, items in line_v_profiles.items():
    # Filtrera bort ev. korta rubriker/streck (< 250 px breda) för tydliga exempel
    full_lines = [it for it in items if (it["bbox"][2] - it["bbox"][0]) > 250]
    for it in full_lines[:2]:
        samples_to_plot.append((col_name, it))

n_show = len(samples_to_plot)
fig, axes = plt.subplots(
    2 * n_show,
    1,
    figsize=(13, 2.5 * n_show),
    gridspec_kw={"height_ratios": [0.8, 1.2] * n_show},
)

for idx, (col_name, item) in enumerate(samples_to_plot):
    lx0, ly0, lx1, ly1 = item["bbox"]
    ax_img = axes[2 * idx]
    ax_prof = axes[2 * idx + 1]

    ax_img.imshow(
        item["roi"],
        cmap="gray_r",
        vmin=0,
        vmax=1,
        extent=[lx0, lx1, ly1, ly0],
        aspect="auto",
    )
    ax_img.set_xlim(lx0, lx1)
    ax_img.set_title(f"{col_name} – Line {item['line_idx']} (y=[{ly0}, {ly1}])")
    ax_img.set_xticks([])
    ax_img.set_ylabel("y")

    ax_prof.plot(item["x_coords"], item["v_proj"], color="black", linewidth=0.8)
    ax_prof.fill_between(item["x_coords"], item["v_proj"], color="black", alpha=0.15)
    ax_prof.set_xlim(lx0, lx1)
    ax_prof.set_ylabel("Ink px")
    ax_prof.grid(True, alpha=0.3)
    if idx == n_show - 1:
        ax_prof.set_xlabel("Column (x)")

plt.tight_layout()
save_and_show(fig, f"{sample_path.stem}_p4a_{method}_line_v_profiles.png")

n_cols = len(line_v_profiles)
fig, axes = plt.subplots(
    1,
    n_cols,
    figsize=(8 * n_cols, 18),
    squeeze=False,
)

for col_idx, (col_name, items) in enumerate(line_v_profiles.items()):
    ax = axes[0, col_idx]
    cx0, cy0, cx1, cy1 = col_profiles[col_name]["bbox"]

    # Svagt tonad text i bakgrunden så att ord och profil kan läsas samtidigt
    ax.imshow(img_bin_clean, cmap="gray_r", vmin=0, vmax=1, alpha=0.22)

    for item in items:
        lx0, ly0, lx1, ly1 = item["bbox"]
        x_coords = item["x_coords"]
        y_curve = ly1 - item["v_proj"].astype(float)

        # Baslinje (0 bläckpixlar) + profilkurva i 1:1 pixelskala
        ax.hlines(ly1, lx0, lx1, colors="tab:red", linewidth=0.4, alpha=0.45)
        ax.plot(x_coords, y_curve, color="tab:blue", linewidth=0.7)
        ax.fill_between(x_coords, ly1, y_curve, color="tab:blue", alpha=0.28)

    ax.set_xlim(cx0 - 15, cx1 + 15)
    ax.set_ylim(cy1 + 15, cy0 - 15)
    ax.set_title(f"{method.capitalize()} – {col_name}: vertical profiles for all {len(items)} lines")
    ax.set_xlabel("Column (x)")
    if col_idx == 0:
        ax.set_ylabel("Row (y)")

plt.tight_layout()
save_and_show(fig, f"{sample_path.stem}_p4a_{method}_all_line_v_profiles.png")

# %%
"""
Part 4) Extract Text Lines
    b) Use the projection profile to separate the words.
"""

# 1. Samla alla interna nollföljder (mellan första och sista bläckpixel på varje rad)
all_zero_runs: list[int] = []
for col_name, items in line_v_profiles.items():
    for item in items:
        vp = item["v_proj"]
        ink = np.flatnonzero(vp > 0)
        if len(ink) < 2:
            continue
        inner_zero = vp[ink[0] : ink[-1] + 1] == 0
        padded = np.concatenate(([False], inner_zero, [False]))
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        all_zero_runs.extend((ends - starts).tolist())

max_char_gap = 7  # justera utifrån dalen i histogrammet nedan

fig, ax = plt.subplots(figsize=(10, 4))
bins = np.arange(0.5, 41.5, 1.0)
ax.hist(all_zero_runs, bins=bins, color="steelblue", edgecolor="white")
ax.axvline(
    max_char_gap + 0.5,
    color="tab:red",
    linestyle="--",
    linewidth=1.5,
    label=f"Split threshold (> {max_char_gap} zero cols)",
)
ax.set_title(f"{method.capitalize()} - consecutive zero-column runs inside text lines")
ax.set_xlabel("Consecutive zero columns (px)")
ax.set_ylabel("Count")
ax.set_xticks(range(1, 41, 2))
ax.grid(True, axis="y", alpha=0.3)
ax.legend()
plt.tight_layout()
save_and_show(fig, f"{sample_path.stem}_p4b_{method}_zero_run_histogram.png")

# 2. Separera orden på varje rad med vald brytpunkt
words_by_col: dict[str, list[list[tuple[int, int, int, int]]]] = {}

print(f"=== 4b: Word segmentation (max_char_gap={max_char_gap} px) ===")
for col_name, items in line_v_profiles.items():
    col_words = []
    for item in items:
        w_boxes = segment_words_from_line(
            roi=item["roi"],
            v_proj=item["v_proj"],
            line_bbox=item["bbox"],
            max_char_gap=max_char_gap,
            min_word_width=3,
            min_ink=6,
            tight_y=True,
        )
        col_words.append(w_boxes)

    words_by_col[col_name] = col_words
    counts = [len(w) for w in col_words]
    widths = [wx1 - wx0 for line_w in col_words for wx0, _, wx1, _ in line_w]
    print(
        f"  {col_name}: {sum(counts)} words across {len(col_words)} lines "
        f"(avg {np.mean(counts):.1f} words/line | "
        f"width min={min(widths)}, median={np.median(widths):.1f}, max={max(widths)} px)"
    )

# %%
"""
Part 4) Extract Text Lines
    c) Draw a box around each word.
"""

# --- Figur 1: Alla ordrutor över brödtextytan ---
bx0, by0, bx1, by1 = body_node.bbox
fig, ax = plt.subplots(figsize=(10, 13))
ax.imshow(img_bin_clean, cmap="gray_r", vmin=0, vmax=1)

word_colors = ["tab:blue", "tab:orange", "tab:green"]
total_words = 0

for col_name, col_words in words_by_col.items():
    for line_words in col_words:
        total_words += len(line_words)
        for i, (wx0, wy0, wx1, wy1) in enumerate(line_words):
            ax.add_patch(
                patches.Rectangle(
                    (wx0, wy0),
                    wx1 - wx0,
                    wy1 - wy0,
                    linewidth=0.9,
                    edgecolor=word_colors[i % len(word_colors)],
                    facecolor="none",
                )
            )

ax.set_xlim(bx0 - 20, bx1 + 20)
ax.set_ylim(by1 + 20, by0 - 20)
ax.set_title(
    f"{method.capitalize()} - segmented words ({total_words} words, max_char_gap={max_char_gap} px)"
)
ax.axis("off")

plt.tight_layout()
save_and_show(fig, f"{sample_path.stem}_p4c_{method}_word_boxes.png")

# --- Figur 2: Inzoomning på översta ~12 raderna per kolumn för detaljkontroll ---
n_cols = len(words_by_col)
fig_z, axes_z = plt.subplots(1, n_cols, figsize=(7 * n_cols, 7), squeeze=False)

for col_idx, (col_name, col_words) in enumerate(words_by_col.items()):
    ax = axes_z[0, col_idx]
    cx0, cy0, cx1, cy1 = col_profiles[col_name]["bbox"]
    ax.imshow(img_bin_clean, cmap="gray_r", vmin=0, vmax=1)

    sample_lines = col_words[:12]
    all_y = [wy for line_w in sample_lines for _, wy0, _, wy1 in line_w for wy in (wy0, wy1)]
    if not all_y:
        continue

    for line_words in sample_lines:
        for i, (wx0, wy0, wx1, wy1) in enumerate(line_words):
            ax.add_patch(
                patches.Rectangle(
                    (wx0, wy0),
                    wx1 - wx0,
                    wy1 - wy0,
                    linewidth=1.3,
                    edgecolor=word_colors[i % len(word_colors)],
                    facecolor="none",
                )
            )

    ax.set_xlim(cx0 - 10, cx1 + 10)
    ax.set_ylim(max(all_y) + 25, min(all_y) - 25)
    ax.set_title(f"{col_name} - zoomed word boxes (first {len(sample_lines)} lines)")
    ax.axis("off")

plt.tight_layout()
save_and_show(fig_z, f"{sample_path.stem}_p4c_{method}_word_boxes_zoom.png")

# %%
"""
Part 4) Extract Text Lines
    d) Measure the distance between every pair of words.
       Draw a histogram of the gap sizes on the 8 pages.
"""

lines_root = Path("output") / "lines" / method
inspect_root = Path("output") / "inspect" / method
if EXPORT_LINES:
    lines_root.mkdir(parents=True, exist_ok=True)
if SAVE_INSPECT_FIGS:
    inspect_root.mkdir(parents=True, exist_ok=True)

page_paths = sorted(sample_path.parent.glob(f"*{sample_path.suffix}"))
print(f"Found {len(page_paths)} pages in {sample_path.parent} (method={method})")

all_gaps: list[int] = []
gaps_by_page: dict[str, list[int]] = {}
page_stats: list[dict] = []

print(f"\n=== 4d: Word gap analysis across {len(page_paths)} pages ===")
print(f"{'Page':22s} | {'Zones':>5s} | {'Lines':>5s} | {'Words':>5s} | {'Gaps':>5s} | {'Median':>7s} | {'Max':>5s}")
print("-" * 72)

for p in page_paths:
    gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read {p}")

    # --- Steg 1: Binarisering + borttagning av kantkomponenter ---
    if method == "adaptive":
        raw_bin = (
            cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                cfg.adaptive_block_size,
                cfg.adaptive_c,
            ) > 0
        ).astype(np.uint8)
    else:
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        raw_bin = (otsu > 0).astype(np.uint8)

    bin_clean, *_ = remove_border_components(raw_bin, min_area=cfg.border_min_area)
    h_img, w_img = bin_clean.shape

    # --- Steg 2: Ytterram (med kraschskydd) + X-Y-träd ---
    h_runs = np.array([longest_ink_run_1d(row) for row in bin_clean])
    v_runs = np.array([longest_ink_run_1d(col) for col in bin_clean.T])

    h_lines = find_line_intervals(h_runs, threshold=int(0.20 * w_img), max_gap=20)
    v_lines = find_line_intervals(v_runs, threshold=int(0.15 * h_img), max_gap=20)

    y_top = h_lines[0][1] if len(h_lines) >= 2 else 0
    y_bottom = h_lines[-1][0] if len(h_lines) >= 2 else h_img
    x_left = v_lines[0][1] if len(v_lines) >= 2 else 0
    x_right = v_lines[-1][0] if len(v_lines) >= 2 else w_img

    pad = 15
    content_bbox = (
        min(x_left + pad, w_img - 1),
        min(y_top + pad, h_img - 1),
        max(x_right - pad, 1),
        max(y_bottom - pad, 1),
    )

    root = build_xy_tree(bin_clean, content_bbox)
    leaves = get_xy_leaves(root)

    # Plocka de två högsta zonerna (enligt Part 3a) sorterade vänster -> höger
    two_tallest = sorted(leaves, key=lambda lf: lf.bbox[3] - lf.bbox[1], reverse=True)[:2]
    two_tallest.sort(key=lambda lf: lf.bbox[0])
    col_boxes = [tight_bbox(bin_clean, lf.bbox) for lf in two_tallest]

    # --- Steg 3–4: Textrader (3 %) -> Ord -> Ordavstånd ---
    page_lines: dict[str, list[tuple[int, int, int, int]]] = {}
    page_words: dict[str, list[list[tuple[int, int, int, int]]]] = {}
    n_lines = 0
    n_words = 0

    if EXPORT_LINES:
        page_line_dir = lines_root / p.stem
        page_line_dir.mkdir(parents=True, exist_ok=True)

    for col_idx, (cx0, cy0, cx1, cy1) in enumerate(col_boxes, start=1):
        col_name = f"Column {col_idx}"
        col_roi = bin_clean[cy0:cy1, cx0:cx1]
        h_proj = col_roi.sum(axis=1)

        line_boxes = segment_lines_from_profile(
            roi=col_roi,
            h_proj=h_proj,
            col_bbox=(cx0, cy0, cx1, cy1),
            thresh_pct=3.0,
            max_gap=2,
            min_height=10,
            x_pad=4,
            y_pad=0,
        )
        page_lines[col_name] = line_boxes
        n_lines += len(line_boxes)

        col_words = []
        for line_idx, (lx0, ly0, lx1, ly1) in enumerate(line_boxes, start=1):
            if EXPORT_LINES:
                cv2.imwrite(str(page_line_dir / f"c{col_idx}_l{line_idx:03d}.png"), gray[ly0:ly1, lx0:lx1])

            line_roi = bin_clean[ly0:ly1, lx0:lx1]
            v_proj = line_roi.sum(axis=0)
            w_boxes = segment_words_from_line(
                roi=line_roi,
                v_proj=v_proj,
                line_bbox=(lx0, ly0, lx1, ly1),
                max_char_gap=MAX_CHAR_GAP,
                v_thresh=V_THRESH,
                min_word_width=MIN_WORD_WIDTH,
                min_word_height=MIN_WORD_HEIGHT,
                min_ink=MIN_INK,
                tight_y=True,
            )
            col_words.append(w_boxes)
            n_words += len(w_boxes)

        page_words[col_name] = col_words

    page_gaps = measure_word_gaps(page_words)
    gaps_by_page[p.name] = page_gaps
    all_gaps.extend(page_gaps)

    med_val = float(np.median(page_gaps)) if page_gaps else 0.0
    max_val = max(page_gaps) if page_gaps else 0
    page_stats.append({
        "page": p.name,
        "zones": len(leaves),
        "lines": n_lines,
        "words": n_words,
        "gaps": len(page_gaps),
        "median": med_val,
        "max": max_val,
    })
    print(
        f"{p.name:22s} | {len(leaves):5d} | {n_lines:5d} | {n_words:5d} | "
        f"{len(page_gaps):5d} | {med_val:6.1f} | {max_val:5d}"
    )

    # --- Spara sidovis kontrollbild för Part 5d (utan att fylla notebooken) ---
    if SAVE_INSPECT_FIGS:
        fig_i, (ax_z, ax_w) = plt.subplots(1, 2, figsize=(16, 11))

        # Vänster: X-Y-zoner
        ax_z.imshow(bin_clean, cmap="gray_r", vmin=0, vmax=1)
        zone_colors = ["tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple", "tab:brown"]
        for zi, lf in enumerate(leaves):
            zx0, zy0, zx1, zy1 = lf.bbox
            ax_z.add_patch(
                patches.Rectangle(
                    (zx0, zy0), zx1 - zx0, zy1 - zy0,
                    linewidth=2.0, edgecolor=zone_colors[zi % len(zone_colors)], facecolor="none",
                )
            )
        ax_z.set_title(f"{p.name} - X-Y Tree ({len(leaves)} zones)")
        ax_z.axis("off")

        # Höger: Ordrutor inom de två högsta kolumnerna
        ax_w.imshow(bin_clean, cmap="gray_r", vmin=0, vmax=1)
        word_colors = ["tab:blue", "tab:orange", "tab:green"]
        for col_words in page_words.values():
            for line_words in col_words:
                for wi, (wx0, wy0, wx1, wy1) in enumerate(line_words):
                    ax_w.add_patch(
                        patches.Rectangle(
                            (wx0, wy0), wx1 - wx0, wy1 - wy0,
                            linewidth=0.8, edgecolor=word_colors[wi % 3], facecolor="none",
                        )
                    )
        ax_w.set_title(f"{p.name} - {n_lines} lines, {n_words} words, {len(page_gaps)} gaps")
        ax_w.axis("off")

        plt.tight_layout()
        fig_i.savefig(inspect_root / f"{p.stem}_p5d_inspect.png", dpi=150, bbox_inches="tight")
        plt.close(fig_i)

# --- Sammanfattande statistik och histogram för Part 4d ---
gaps_arr = np.array(all_gaps)
med_all = float(np.median(gaps_arr))
mean_all = float(gaps_arr.mean())
std_all = float(gaps_arr.std())
p99 = int(np.percentile(gaps_arr, 99))

print(
    f"\nTotal across {len(page_paths)} pages: {len(gaps_arr)} gaps | "
    f"min={gaps_arr.min()}, median={med_all:.1f}, mean={mean_all:.1f}, "
    f"std={std_all:.1f}, p99={p99}, max={gaps_arr.max()} px"
)

fig, ax = plt.subplots(figsize=(11, 5))
max_plot_x = max(50, p99 + 5)
bins = np.arange(MAX_CHAR_GAP + 0.5, max_plot_x + 1.5, 1.0)

ax.hist(gaps_arr[gaps_arr <= max_plot_x], bins=bins, color="steelblue", edgecolor="white")
ax.axvline(med_all, color="tab:red", linestyle="--", linewidth=1.5, label=f"Median ({med_all:.1f} px)")
ax.axvline(mean_all, color="tab:orange", linestyle=":", linewidth=1.5, label=f"Mean ({mean_all:.1f} px)")

n_clipped = int((gaps_arr > max_plot_x).sum())
ax.set_title(
    f"{method.capitalize()} – inter-word gap sizes across {len(page_paths)} pages "
    f"(n={len(gaps_arr)}, >{max_plot_x} px clipped: {n_clipped})"
)
ax.set_xlabel("Distance between consecutive words (px)")
ax.set_ylabel("Count")
ax.grid(True, axis="y", alpha=0.3)
ax.legend()

plt.tight_layout()
save_and_show(fig, f"all_pages_p4d_{method}_word_gap_histogram.png")