"""
Perfect recreation of Figure 2 from "Academic co-authorship is a risky game"
Using simulation output JSON data.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.cm as cm
from collections import defaultdict

# Use serif font to match the paper
plt.rcParams["font.family"] = "serif"


def load_json_data(file_path=None):
    """Load JSON data from the specified file path."""
    if file_path is None:
        file_path = r"C:\Users\AMIT\Desktop\risky-game-2\data\single_sim_20251204_120045.json"

    file_path = Path(file_path)

    if file_path.exists():
        print(f"Loading data from: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    else:
        print(f"File not found at: {file_path}")
        return None


def analyze_papers(data, allowed_sizes=(2, 5, 8), completed_only=True):
    """
    Group papers by number of authors.

    Only take:
    - papers with number of authors in allowed_sizes
    - completed papers if completed_only is True
    """
    papers_by_size = defaultdict(list)

    if "papers" not in data:
        return papers_by_size

    # Use only completed papers (successful projects) as requested
    source_lists = []
    if completed_only:
        source_lists.append(data["papers"].get("completed", []))
    else:
        source_lists.append(data["papers"].get("completed", []))
        source_lists.append(data["papers"].get("terminated", []))

    for paper_list in source_lists:
        for paper in paper_list:
            authors = paper.get("author_list", [])
            n_authors = len(authors)
            if n_authors in allowed_sizes:
                papers_by_size[n_authors].append(paper)

    return papers_by_size


def calculate_spectrums(paper):
    """
    Calculate utility and contribution spectrums for a single paper.

    Utility spectrum:
        - Based on the difference between max and min cumulative utility.
        - Normalized to [1, 5] within the paper.

    Contribution spectrum:
        - Ratio max_contribution / min_contribution.
        - Clipped to at most 5.
    """
    # ----- Utility spectrum -----
    utility_spectrum = 1.0

    utilities_raw = paper.get("utilities", {})
    utility_values = []

    for author_id, util_data in utilities_raw.items():
        # Expecting final cumulative utility under key "utility"
        if isinstance(util_data, dict) and "utility" in util_data:
            utility_values.append(util_data["utility"])
        elif isinstance(util_data, (int, float)):
            utility_values.append(util_data)

    if len(utility_values) >= 2:
        util_min = min(utility_values)
        util_max = max(utility_values)
        util_range = util_max - util_min

        if util_max != 0:
            # Normalize the range to [1, 5] using per-paper scaling
            normalized = (util_range / abs(util_max)) * 4.0
            utility_spectrum = 1.0 + normalized
        else:
            utility_spectrum = 1.0

    # Clip to [1, 5] just in case
    utility_spectrum = max(1.0, min(5.0, utility_spectrum))

    # ----- Contribution spectrum -----
    contribution_spectrum = 1.0

    contributions_raw = paper.get("total_contributions", {})
    contribution_values = [v for v in contributions_raw.values() if isinstance(v, (int, float))]

    if len(contribution_values) >= 2:
        contrib_min = min(contribution_values)
        contrib_max = max(contribution_values)

        if contrib_min > 0:
            contribution_spectrum = contrib_max / contrib_min
            contribution_spectrum = max(1.0, min(5.0, contribution_spectrum))
        else:
            contribution_spectrum = 1.0

    return utility_spectrum, contribution_spectrum


def value_to_index(v, grid_size):
    """
    Map a value in [1, 5] to an index in [0, grid_size-1].

    We use a fine grid (e.g., 40 cells between 1 and 5),
    so that there are ~10 small cells between each integer.
    """
    v_clipped = max(1.0, min(5.0, float(v)))
    # Map [1, 5] -> [0, grid_size-1]
    ratio = (v_clipped - 1.0) / 4.0  # in [0, 1]
    idx = int(ratio * (grid_size - 1) + 1e-9)
    idx = max(0, min(grid_size - 1, idx))
    return idx


def create_figure2_exact_replica(data):
    """Create a figure in the same style as Figure 2 in the paper."""
    if data is None:
        print("No data available.")
        return None, {}

    # Only sizes 2, 5, 8 and only completed papers
    target_sizes = [2, 5, 8]
    papers_by_size = analyze_papers(data, allowed_sizes=target_sizes, completed_only=True)

    # Print statistics only for 2, 5, 8 authors
    print("\n=== Data Statistics (completed papers only, sizes 2/5/8) ===")
    for n_authors in target_sizes:
        papers = papers_by_size.get(n_authors, [])
        n_papers = len(papers)
        n_ultimatums = sum(1 for p in papers if p.get("n_ultimatums", 0) > 0)
        rate = n_ultimatums / n_papers if n_papers > 0 else 0.0
        print(
            f"{n_authors} authors: {n_papers} papers, "
            f"{n_ultimatums} with ultimatums ({rate:.1%})"
        )

    # Create figure similar to the paper layout
    fig = plt.figure(figsize=(7.5, 3.0))

    positions = [
        [0.08, 0.20, 0.25, 0.65],  # (a) two authors
        [0.38, 0.20, 0.25, 0.65],  # (b) five authors
        [0.68, 0.20, 0.25, 0.65],  # (c) eight authors
    ]

    # Custom colormap similar to the paper (blue -> white -> red)
    colors = [
        "#2166AC",
        "#4393C3",
        "#92C5DE",
        "#D1E5F0",
        "#F7F7F7",
        "#FDDBC7",
        "#F4A582",
        "#D6604D",
        "#B2182B",
    ]
    cmap_paper = cm.colors.LinearSegmentedColormap.from_list(
        "paper_cmap", colors, N=256
    )

    axes = []
    last_im = None

    # Fine grid: 10 small cells between each integer -> 4 * 10 = 40
    grid_steps_per_unit = 10
    grid_size = 4 * grid_steps_per_unit  # 1..5 -> 40 cells

    for idx, n_authors in enumerate(target_sizes):
        ax = fig.add_axes(positions[idx])
        axes.append(ax)

        papers = papers_by_size.get(n_authors, [])

        # Fine grid for rates
        ultimatum_grid = np.zeros((grid_size, grid_size), dtype=float)
        count_grid = np.zeros((grid_size, grid_size), dtype=float)

        # Fill grids
        for paper in papers:
            util_spec, contrib_spec = calculate_spectrums(paper)

            # Map values in [1, 5] to fine indices [0..grid_size-1]
            contrib_idx = value_to_index(contrib_spec, grid_size)
            util_idx = value_to_index(util_spec, grid_size)

            # Invert utility index so that visually high utility is nearer the bottom,
            # as in the original figure.
            util_idx = (grid_size - 1) - util_idx

            count_grid[util_idx, contrib_idx] += 1.0

            if paper.get("n_ultimatums", 0) > 0:
                ultimatum_grid[util_idx, contrib_idx] += 1.0

        # Compute rates
        with np.errstate(divide="ignore", invalid="ignore"):
            rate_grid = np.divide(
                ultimatum_grid,
                count_grid,
                out=np.zeros_like(ultimatum_grid),
                where=count_grid > 0,
            )

        # Draw heatmap
        # Extent [1, 5] for both axes: 1.0 to 5.0 with fine cells in between
        im = ax.imshow(
            rate_grid,
            cmap=cmap_paper,
            vmin=0.0,
            vmax=1.0,
            aspect="auto",
            origin="upper",
            interpolation="nearest",
            extent=[1.0, 5.0, 1.0, 5.0],
        )
        last_im = im

        # Minor grid lines every 0.1
        step = 4.0 / grid_size  # 0.1 if grid_size=40
        for k in range(1, grid_size):
            x = 1.0 + k * step
            ax.axvline(x, color="white", linewidth=0.3, alpha=0.5)
            ax.axhline(x, color="white", linewidth=0.3, alpha=0.5)

        # Major grid lines at integers (2, 3, 4)
        for x in [2.0, 3.0, 4.0]:
            ax.axvline(x, color="black", linewidth=0.8, alpha=0.9)
            ax.axhline(x, color="black", linewidth=0.8, alpha=0.9)

        # Frame
        for spine in ax.spines.values():
            spine.set_edgecolor("black")
            spine.set_linewidth(1.0)

        # Axis labels
        ax.set_xlabel("Contribution spectrum", fontsize=10)
        if idx == 0:
            ax.set_ylabel(
                "Utility from finishing\n"
                "the project spectrum",
                fontsize=10,
            )

        # Ticks and labels
        ticks = [1, 2, 3, 4, 5]
        tick_labels = ["1.0", "2.0", "3.0", "4.0", "5.0"]

        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels, fontsize=9)

        # Show ticks at 1..5 but label them reversed so that 5.0 appears visually at bottom
        ax.set_yticks(ticks)
        ax.set_yticklabels(tick_labels[::-1], fontsize=9)

        ax.tick_params(axis="both", which="major", length=4, width=1, direction="out")

        # Panel label and title (a/b/c) + number of authors
        panel_label = chr(ord("a") + idx)
        ax.text(
            -0.25,
            1.05,
            f"({panel_label})",
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            va="bottom",
        )
        ax.text(
            0.5,
            1.05,
            f"{n_authors} authors",
            transform=ax.transAxes,
            fontsize=10,
            ha="center",
            va="bottom",
        )

        # Draw "authors" at the bottom using circles
        y_pos = 0.8   # slightly below the 1.0 edge
        x_center = 3.0

        if n_authors <= 3:
            spacing = 0.35
        elif n_authors <= 5:
            spacing = 0.26
        else:
            spacing = 0.18

        start_x = x_center - (n_authors - 1) * spacing / 2.0

        for i in range(n_authors):
            x_pos = start_x + i * spacing

            body = plt.Circle(
                (x_pos, y_pos),
                0.10,
                color="black",
                transform=ax.transData,
                clip_on=False,
            )
            head = plt.Circle(
                (x_pos, y_pos + 0.18),
                0.07,
                color="black",
                transform=ax.transData,
                clip_on=False,
            )
            ax.add_patch(body)
            ax.add_patch(head)

        # Keep the full [1,5] range visible
        ax.set_xlim(1.0, 5.0)
        ax.set_ylim(5.0, 1.0)

    # One shared horizontal colorbar for all subplots, at the top
    if last_im is not None:
        # Manual axes for colorbar at the top center
        cbar_ax = fig.add_axes([0.15, 0.87, 0.70, 0.06])
        cbar = fig.colorbar(
            last_im,
            cax=cbar_ax,
            orientation="horizontal",
        )
        cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cbar.set_ticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"])
        # Ticks on top side of the bar
        cbar.ax.xaxis.set_ticks_position("top")
        cbar.ax.xaxis.set_label_position("top")

    return fig, papers_by_size


def main():
    """Main execution function."""
    print("=" * 60)
    print("Figure 2 - Replica from Paper")
    print("'Academic co-authorship is a risky game'")
    print("=" * 60)

    data_file = r"C:\Users\AMIT\Desktop\risky-game-2\data\single_sim_20251205_003832.json"
    data = load_json_data(data_file)

    fig, papers_data = create_figure2_exact_replica(data)

    if fig is None:
        return

    current_dir = Path.cwd()

    png_path = current_dir / "figure2_exact_replica.png"
    pdf_path = current_dir / "figure2_exact_replica.pdf"

    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white", edgecolor="none")
    print(f"\nHigh-quality figure saved to: {png_path}")

    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", facecolor="white")
    print(f"PDF version saved to: {pdf_path}")

    plt.show()
    print("\nDone! Figure created.")


if __name__ == "__main__":
    main()
