"""
Perfect-style replica of Figure 3 from
"Academic co-authorship is a risky game"
using simulation output JSON data.

Input JSON is assumed to have the structure of the
single_sim_*.json file you provided.

The script produces one PNG image with three panels:
(A) Ultimatum rate vs project duration
(B) Ultimatum rate vs project completion
(C) Ultimatum rate vs number of authors and position

CORRECTED VERSION: Panels A and B now only show papers with up to 8 authors
"""

import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

# Path to your JSON file (Windows path – note the raw string)
JSON_PATH = Path(
    r"C:\Users\AMIT\Desktop\risky-game-2\drl_results_20251219_175402\drl_multi_sim_25_20251219_175402.json"
)

# Bins for panel A (duration in months)
DURATION_BINS_MONTHS = np.arange(2, 22 + 1, 2)  # 2,4,...,22

# Bins for panel B (percent completion)
COMPLETION_BINS = np.arange(0, 100 + 1, 5)  # every 5%, ticks later at 10%

# Maximum number of authors / positions to show in panel C
MAX_AUTHORS_PANEL_C = 9

# Maximum number of authors to show in panels A and B
MAX_AUTHORS_PANELS_AB = 8

# Colors for different numbers of authors (2–8) – tuned to look close to paper
AUTHOR_COLORS = {
    2: "#d62728",  # red
    3: "#1f77b4",  # blue
    4: "#2ca02c",  # green
    5: "#ff7f0e",  # orange
    6: "#9467bd",  # purple
    7: "#8c564b",  # brown
    8: "#e377c2",  # pink
}

# ---------------------------------------------------------------------
# Data loading and preprocessing
# ---------------------------------------------------------------------


def load_simulation(path: Path) -> dict:
    """Load the JSON file and return its content."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def extract_papers(data: dict):
    """
    Extract a unified list of papers from the JSON.

    Each entry is a dict with:
    - paper_id
    - status ('completed' or 'terminated')
    - n_authors
    - duration_weeks
    - ultimatums (list of ultimatum events; may be empty)
    """
    papers = []
    papers_block = data.get("papers", {})

    for status in ("completed", "terminated"):
        for p in papers_block.get(status, []):
            record = {
                "paper_id": p["paper_id"],
                "status": status,
                "n_authors": len(p.get("author_list", [])),
                "duration_weeks": p.get("duration_weeks"),
                "ultimatums": p.get("ultimatum_history", []),
            }
            papers.append(record)

    return papers


# ---------------------------------------------------------------------
# Panel A: Ultimatum rate vs project duration (months)
# ---------------------------------------------------------------------


def compute_duration_curves(papers, duration_bins, max_authors=8):
    """
    For each number of authors N and each duration bin (in months),
    compute the fraction of papers that had at least one ultimatum.

    Duration is taken from 'duration_weeks' and converted to months (weeks / 4).
    Papers without a valid duration are skipped.

    CORRECTION: Only include papers with n_authors <= max_authors
    """
    by_n = defaultdict(list)

    # Group papers by number of authors
    for p in papers:
        n_authors = p["n_authors"]

        # FILTER: Only include papers with up to max_authors
        if n_authors > max_authors:
            continue

        dur_weeks = p["duration_weeks"]
        if dur_weeks is None:
            continue
        dur_months = dur_weeks / 4.0
        has_ultimatum = len(p["ultimatums"]) > 0
        by_n[n_authors].append((dur_months, has_ultimatum))

    curves = {}

    for n_authors, entries in by_n.items():
        # For each bin center, look at papers in a small window around it
        x_vals = []
        y_vals = []

        for center in duration_bins:
            low = center - (duration_bins[1] - duration_bins[0]) / 2.0
            high = center + (duration_bins[1] - duration_bins[0]) / 2.0

            relevant = [e for e in entries if low <= e[0] < high]
            if not relevant:
                x_vals.append(center)
                y_vals.append(np.nan)
                continue

            num_papers = len(relevant)
            num_with_ult = sum(1 for _, has in relevant if has)
            rate = num_with_ult / num_papers

            x_vals.append(center)
            y_vals.append(rate)

        curves[n_authors] = (np.array(x_vals), np.array(y_vals))

    return curves


# ---------------------------------------------------------------------
# Panel B: Ultimatum rate vs percent of project completed
# ---------------------------------------------------------------------


def compute_completion_curves(papers, completion_bins, max_authors=8):
    """
    For each number of authors N, compute a cumulative "raising an ultimatum rate"
    as a function of project completion percentage.

    For each paper:
      - If it has ultimatums, take the earliest week an ultimatum was raised.
      - Compute completion_percent = first_week / duration_weeks * 100.
      - If no ultimatums, mark as None.

    For each completion bin x:
      rate(x) = fraction of papers for which the first ultimatum
                occurred at or before x (cumulative rate).

    CORRECTION: Only include papers with n_authors <= max_authors
    """
    by_n = defaultdict(list)

    for p in papers:
        n_authors = p["n_authors"]

        # FILTER: Only include papers with up to max_authors
        if n_authors > max_authors:
            continue

        dur_weeks = p["duration_weeks"]
        if dur_weeks is None or dur_weeks <= 0:
            continue

        if p["ultimatums"]:
            first_week = min(u["week"] for u in p["ultimatums"])
            completion_percent = (first_week / dur_weeks) * 100.0
        else:
            completion_percent = None

        by_n[n_authors].append(completion_percent)

    curves = {}

    for n_authors, completion_list in by_n.items():
        x_vals = []
        y_vals = []

        for x in completion_bins:
            # Papers that reached at least this completion (all of them,
            # because percent is defined on the whole duration)
            total = len(completion_list)
            if total == 0:
                x_vals.append(x)
                y_vals.append(np.nan)
                continue

            # Papers with an ultimatum at or before x
            with_ult = sum(
                1
                for c in completion_list
                if c is not None and c <= x
            )

            rate = with_ult / total
            x_vals.append(x)
            y_vals.append(rate)

        curves[n_authors] = (np.array(x_vals), np.array(y_vals))

    return curves


# ---------------------------------------------------------------------
# Panel C: Heatmap of ultimatum rate by number of authors and position
# ---------------------------------------------------------------------


def compute_position_matrix(papers, max_authors=9):
    """
    Build a triangular matrix for panel C.

    Rows correspond to number of authors N = 2..max_authors.
    Columns correspond to author's position j = 2..max_authors.

    For each N and j:
      rate(N, j) = fraction of N-author papers in which at least one
                   ultimatum was raised by an author who was in
                   position j when they raised it.

    Positions in the JSON are zero-based (0 = first author).
    Panel C ignores position 1, so we start from position index 1 (j=2).
    """
    # Map N -> list of papers
    by_n = defaultdict(list)
    for p in papers:
        by_n[p["n_authors"]].append(p)

    # Initialize matrix with NaN (will appear as empty cells)
    size = max_authors - 1  # positions/authors 2..max_authors
    mat = np.full((size, size), np.nan)

    for N, plist in by_n.items():
        if N < 2 or N > max_authors:
            continue

        row_idx = N - 2  # row 0 -> N=2

        # For each position j >= 2 in this N
        for pos in range(2, N + 1):
            col_idx = pos - 2  # col 0 -> position 2

            num_papers = len(plist)
            if num_papers == 0:
                continue

            # Paper "succeeds" if any ultimatum was raised from this position
            successes = 0
            for p in plist:
                if any(u.get("current_position") == (pos - 1) for u in p["ultimatums"]):
                    successes += 1

            rate = successes / num_papers
            mat[row_idx, col_idx] = rate

    return mat


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------


def make_figure3_like(data):
    """Create the three-panel figure and save it as a PNG."""
    papers = extract_papers(data)

    # Compute statistics for panels A, B, C
    # CORRECTION: Pass MAX_AUTHORS_PANELS_AB to limit panels A and B to 8 authors
    duration_curves = compute_duration_curves(papers, DURATION_BINS_MONTHS, max_authors=MAX_AUTHORS_PANELS_AB)
    completion_curves = compute_completion_curves(papers, COMPLETION_BINS, max_authors=MAX_AUTHORS_PANELS_AB)
    pos_matrix = compute_position_matrix(papers, max_authors=MAX_AUTHORS_PANEL_C)

    # Use serif font to match the paper
    plt.rcParams["font.family"] = "serif"

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14, 4),
        gridspec_kw={"width_ratios": [1.1, 1.1, 1.0]},
    )

    axA, axB, axC = axes

    # --------------------------------------------------------------
    # Panel A: duration
    # --------------------------------------------------------------
    for n_authors, (x, y) in sorted(duration_curves.items()):
        color = AUTHOR_COLORS.get(n_authors, None)
        axA.plot(
            x,
            y,
            label=f"{n_authors} authors",
            linewidth=2.0,
            alpha=0.95,
            color=color,
        )

    axA.set_xlim(DURATION_BINS_MONTHS[0], DURATION_BINS_MONTHS[-1])
    axA.set_ylim(0.0, 1.0)

    axA.set_xlabel("Project duration (months)")
    axA.set_ylabel("Raising an ultimatum rate")

    axA.set_xticks(DURATION_BINS_MONTHS)
    axA.set_yticks(np.linspace(0, 1, 6))

    axA.grid(True, which="both", linestyle="-", linewidth=0.5, alpha=0.4)

    # Panel letter "A" in a black circle
    axA.text(
        0.04,
        0.93,
        "A",
        transform=axA.transAxes,
        fontsize=12,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
        bbox=dict(boxstyle="circle", fc="black", ec="black"),
    )

    # --------------------------------------------------------------
    # Panel B: percent completed
    # --------------------------------------------------------------
    for n_authors, (x, y) in sorted(completion_curves.items()):
        color = AUTHOR_COLORS.get(n_authors, None)
        axB.plot(
            x,
            y,
            label=f"{n_authors} authors",
            linewidth=2.0,
            alpha=0.95,
            color=color,
        )

    axB.set_xlim(0, 100)
    axB.set_ylim(0.0, 1.0)

    axB.set_xlabel("Percent of the project completed")
    axB.set_xticks(np.arange(0, 101, 10))
    axB.set_yticks(np.linspace(0, 1, 6))

    axB.grid(True, which="both", linestyle="-", linewidth=0.5, alpha=0.4)

    # Panel letter "B"
    axB.text(
        0.04,
        0.93,
        "B",
        transform=axB.transAxes,
        fontsize=12,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
        bbox=dict(boxstyle="circle", fc="black", ec="black"),
    )

    # Put a shared legend on top of panels A+B
    handles, labels = axA.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(len(labels), 7),
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )

    # --------------------------------------------------------------
    # Panel C: heatmap (number of authors vs position)
    # --------------------------------------------------------------
    # Build axes for N=2..MAX_AUTHORS_PANEL_C, positions=2..MAX_AUTHORS_PANEL_C
    mat = pos_matrix
    n_rows, n_cols = mat.shape

    # Create colormap similar to orange (high) -> blue (low)
    cmap = plt.cm.RdYlBu_r
    cmap.set_bad(color="white")  # NaN cells will be white

    im = axC.imshow(
        mat,
        origin="upper",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        aspect="equal",
    )

    # Axis ticks and labels
    axC.set_xticks(np.arange(n_cols))
    axC.set_xticklabels(np.arange(2, 2 + n_cols))
    axC.set_yticks(np.arange(n_rows))
    axC.set_yticklabels(np.arange(2, 2 + n_rows))

    axC.set_xlabel("Author's position")
    axC.set_ylabel("Number of authors")

    # Draw grid lines between cells
    axC.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    axC.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    axC.grid(which="minor", color="white", linewidth=1.0)
    axC.tick_params(which="minor", bottom=False, left=False)

    # Annotate each cell with the value
    for i in range(n_rows):
        for j in range(n_cols):
            val = mat[i, j]
            if np.isnan(val):
                continue
            text_color = "black" if val < 0.6 else "white"
            axC.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color=text_color,
            )


    # Panel letter "C"
    axC.text(
        -0.35,
        -0.12,
        "C",
        transform=axC.transAxes,
        fontsize=12,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
        bbox=dict(boxstyle="circle", fc="black", ec="black"),
    )

    plt.tight_layout()
    plt.subplots_adjust(top=0.82)  # space for the legend

    # Save figure
    out_path = Path("figure3_like_from_single_sim.png")
    fig.savefig(out_path, dpi=300)
    print(f"Figure saved to: {out_path.resolve()}")


if __name__ == "__main__":
    sim_data = load_simulation(JSON_PATH)
    make_figure3_like(sim_data)