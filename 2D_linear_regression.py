"""
Perfect recreation of Figure 2 from "Academic co-authorship is a risky game"
Using simulation output JSON data.
Modified version with Linear Regression using NumPy only (no sklearn required)
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.cm as cm
from collections import defaultdict
from scipy.ndimage import generic_filter
import warnings
warnings.filterwarnings('ignore')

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


def weighted_linear_regression(X, y, weights):
    """
    Perform weighted linear regression using NumPy.

    X: n x m matrix of features
    y: n x 1 vector of target values
    weights: n x 1 vector of weights

    Returns: coefficients, intercept
    """
    # Add intercept column to X
    n = X.shape[0]
    X_with_intercept = np.column_stack([np.ones(n), X])

    # Create weight matrix
    W = np.diag(weights)

    # Weighted least squares: β = (X'WX)^(-1)X'Wy
    XTWX = X_with_intercept.T @ W @ X_with_intercept
    XTWy = X_with_intercept.T @ W @ y

    # Solve for coefficients
    try:
        coefficients = np.linalg.solve(XTWX, XTWy)
    except np.linalg.LinAlgError:
        # If singular matrix, use pseudoinverse
        coefficients = np.linalg.pinv(XTWX) @ XTWy

    intercept = coefficients[0]
    coef = coefficients[1:]

    return coef, intercept


def calculate_r2_weighted(y_true, y_pred, weights):
    """Calculate weighted R-squared."""
    # Weighted mean
    y_mean = np.average(y_true, weights=weights)

    # Total sum of squares (weighted)
    ss_tot = np.sum(weights * (y_true - y_mean) ** 2)

    # Residual sum of squares (weighted)
    ss_res = np.sum(weights * (y_true - y_pred) ** 2)

    # R-squared
    if ss_tot == 0:
        return 0.0
    r2 = 1 - (ss_res / ss_tot)

    return r2


def apply_linear_regression(rate_grid, count_grid, ultimatum_grid, grid_size):
    """
    Apply 2D linear regression to the data and fill the entire matrix.

    Returns:
    - predicted_grid: The grid filled with regression predictions
    - r2: The R-squared value of the regression
    - regression_stats: Dictionary with regression statistics
    """

    # Collect training data - only cells with observations
    X_train = []  # [contribution_spectrum, utility_spectrum]
    y_train = []  # ultimatum rate
    weights = []  # number of papers in each cell (for weighted regression)

    for util_idx in range(grid_size):
        for contrib_idx in range(grid_size):
            if count_grid[util_idx, contrib_idx] > 0:
                # Convert indices back to spectrum values [1, 5]
                contrib_spec = 1.0 + (contrib_idx / (grid_size - 1)) * 4.0
                # Invert utility index back
                actual_util_idx = (grid_size - 1) - util_idx
                util_spec = 1.0 + (actual_util_idx / (grid_size - 1)) * 4.0

                X_train.append([contrib_spec, util_spec])
                y_train.append(rate_grid[util_idx, contrib_idx])
                weights.append(count_grid[util_idx, contrib_idx])

    if len(X_train) == 0:
        print("No data points for regression!")
        return rate_grid, 0.0, {}

    X_train = np.array(X_train)
    y_train = np.array(y_train)
    weights = np.array(weights)

    # Fit linear regression with weights
    coef, intercept = weighted_linear_regression(X_train, y_train, weights)

    # Calculate predictions for training data
    y_pred_train = intercept + X_train @ coef

    # Calculate R-squared on training data
    r2 = calculate_r2_weighted(y_train, y_pred_train, weights)

    # Create predicted grid - fill ALL cells
    predicted_grid = np.zeros((grid_size, grid_size))

    for util_idx in range(grid_size):
        for contrib_idx in range(grid_size):
            # Convert indices back to spectrum values
            contrib_spec = 1.0 + (contrib_idx / (grid_size - 1)) * 4.0
            # Invert utility index back
            actual_util_idx = (grid_size - 1) - util_idx
            util_spec = 1.0 + (actual_util_idx / (grid_size - 1)) * 4.0

            # Predict using the model
            pred_value = intercept + coef[0] * contrib_spec + coef[1] * util_spec

            # Clip to [0, 1] range
            predicted_grid[util_idx, contrib_idx] = np.clip(pred_value, 0, 1)

    # Prepare regression statistics
    regression_stats = {
        'r2': r2,
        'coefficients': {
            'contribution_spectrum': coef[0],
            'utility_spectrum': coef[1],
            'intercept': intercept
        },
        'n_data_points': len(X_train),
        'total_papers': np.sum(weights),
        'equation': f"Rate = {intercept:.4f} + {coef[0]:.4f} * ContribSpec + {coef[1]:.4f} * UtilSpec"
    }

    return predicted_grid, r2, regression_stats


def apply_interpolation_method(rate_grid, method_name, count_grid=None, ultimatum_grid=None, grid_size=None):
    """Apply different interpolation/smoothing methods to the rate grid."""

    if method_name == "linear_regression":
        if count_grid is None or ultimatum_grid is None or grid_size is None:
            raise ValueError("For linear regression, count_grid, ultimatum_grid, and grid_size are required")

        predicted_grid, r2, stats = apply_linear_regression(rate_grid, count_grid, ultimatum_grid, grid_size)

        # Print regression results
        print(f"\n=== Linear Regression Results ===")
        print(f"R² Score: {r2:.4f}")
        print(f"Regression Equation: {stats['equation']}")
        print(f"Number of data points: {stats['n_data_points']}")
        print(f"Total papers: {stats['total_papers']:.0f}")
        print(f"Coefficients:")
        print(f"  - Intercept: {stats['coefficients']['intercept']:.4f}")
        print(f"  - Contribution Spectrum: {stats['coefficients']['contribution_spectrum']:.4f}")
        print(f"  - Utility Spectrum: {stats['coefficients']['utility_spectrum']:.4f}")
        print("=" * 35)

        return predicted_grid

    elif method_name == "normal":
        # Original data, no interpolation needed beyond imshow
        return rate_grid

    elif method_name == "knn_3":
        # K-Nearest Neighbors with k=3
        def knn_filter(values):
            # Get the k nearest non-zero values
            center_idx = len(values) // 2
            center_val = values[center_idx]

            # Collect non-zero neighbors
            neighbors = []
            for i, v in enumerate(values):
                if i != center_idx and v > 0:
                    neighbors.append(v)

            # If we have neighbors, use k=3 nearest
            if len(neighbors) >= 3:
                neighbors.sort(key=lambda x: abs(x - center_val))
                return np.mean(neighbors[:3])
            elif len(neighbors) > 0:
                return np.mean(neighbors)
            else:
                return center_val

        # Apply k-NN filter
        smoothed = generic_filter(rate_grid, knn_filter, size=5, mode='nearest')
        return smoothed

    elif method_name == "matrix_factorization":
        # Simple matrix smoothing using SVD-like approach
        # This is a simplified version without sklearn
        rows, cols = rate_grid.shape
        smoothed = np.copy(rate_grid)

        # Apply gaussian-like smoothing as approximation
        kernel = np.array([[0.05, 0.1, 0.05],
                          [0.1, 0.4, 0.1],
                          [0.05, 0.1, 0.05]])

        from scipy.ndimage import convolve
        smoothed = convolve(rate_grid, kernel, mode='nearest')

        # Keep original non-zero values stronger
        mask = rate_grid > 0
        smoothed[mask] = 0.7 * rate_grid[mask] + 0.3 * smoothed[mask]

        return np.clip(smoothed, 0, 1)

    elif method_name == "idw":
        # Inverse Distance Weighting
        rows, cols = rate_grid.shape
        smoothed = np.zeros_like(rate_grid)

        # Get non-zero points
        non_zero_indices = np.where(rate_grid > 0)
        if len(non_zero_indices[0]) == 0:
            return rate_grid

        for i in range(rows):
            for j in range(cols):
                if rate_grid[i, j] > 0:
                    smoothed[i, j] = rate_grid[i, j]
                else:
                    # Calculate IDW for this point
                    weights = []
                    values = []

                    for idx in range(len(non_zero_indices[0])):
                        ii = non_zero_indices[0][idx]
                        jj = non_zero_indices[1][idx]

                        dist = np.sqrt((i-ii)**2 + (j-jj)**2)
                        if dist > 0:
                            weight = 1.0 / (dist ** 2)  # Inverse square distance
                            weights.append(weight)
                            values.append(rate_grid[ii, jj])

                    if weights:
                        total_weight = sum(weights)
                        smoothed[i, j] = sum(w * v for w, v in zip(weights, values)) / total_weight

        return smoothed

    else:  # bilinear or other
        # For bilinear, the interpolation parameter in imshow will handle it
        return rate_grid


def create_figure2_with_interpolation(
    data,
    target_sizes=(2, 5, 8),
    interpolation="nearest",
    method_name="normal"
):
    """Create Figure 2 with specified interpolation method and return regression stats."""
    papers_by_size = analyze_papers(data, allowed_sizes=target_sizes, completed_only=True)

    # Check if we have data
    has_data = False
    regression_results = {}

    for n_authors in target_sizes:
        papers = papers_by_size.get(n_authors, [])
        if len(papers) > 0:
            has_data = True

    if not has_data:
        print("No papers found for the specified sizes.")
        return None, papers_by_size, regression_results

    # Create figure with custom layout
    fig = plt.figure(figsize=(10, 4.5))

    # Darker colormap
    cmap_paper = plt.cm.RdBu_r

    # Positions: [left, bottom, width, height]
    positions = [
        [0.15, 0.25, 0.20, 0.50],  # Panel (a) - 2 authors
        [0.42, 0.25, 0.20, 0.50],  # Panel (b) - 5 authors
        [0.69, 0.25, 0.20, 0.50],  # Panel (c) - 8 authors
    ]

    axes = []
    last_im = None

    # Fine grid: 10 small cells between each integer -> 4 * 10 = 40
    grid_steps_per_unit = 5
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

            # Invert utility index so 5 appears at bottom and 1 at top visually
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

        # Apply interpolation method
        if method_name == "linear_regression":
            print(f"\nProcessing {n_authors} authors:")
            processed_grid = apply_interpolation_method(
                rate_grid, method_name,
                count_grid=count_grid,
                ultimatum_grid=ultimatum_grid,
                grid_size=grid_size
            )
            # Store R² for this panel
            predicted_grid, r2, stats = apply_linear_regression(rate_grid, count_grid, ultimatum_grid, grid_size)
            regression_results[n_authors] = stats
        else:
            processed_grid = apply_interpolation_method(rate_grid, method_name)

        # Draw heatmap with specified interpolation
        im = ax.imshow(
            processed_grid,
            cmap=cmap_paper,
            vmin=0.0,
            vmax=1.0,
            aspect="auto",
            origin="upper",  # Back to "upper" for inverted Y
            interpolation=interpolation,  # Use the passed interpolation parameter
            extent=[1.0, 5.0, 5.0, 1.0],  # Changed extent to [xmin, xmax, ymax, ymin]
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

        # Axis labels - move X label to top
        ax.set_xlabel("Contribution spectrum", fontsize=10)
        ax.xaxis.set_label_position('top')  # Move X label to top

        if idx == 0:
            ax.set_ylabel(
                "Utility from finishing\n"
                "the project spectrum",
                fontsize=10,
            )

        # Ticks and labels
        ticks = [1, 2, 3, 4, 5]
        tick_labels = ["1.0", "2.0", "3.0", "4.0", "5.0"]

        # X-axis ticks on top
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels, fontsize=9)
        ax.xaxis.tick_top()  # Move X ticks to top

        # Y-axis ticks - positioning them correctly for inverted axis
        # We want 5 at the bottom (position 5) and 1 at the top (position 1)
        ax.set_yticks(ticks)
        ax.set_yticklabels(tick_labels, fontsize=9)  # Normal labels because axis is already inverted

        ax.tick_params(axis="both", which="major", length=4, width=1, direction="out")

        # Panel label (a/b/c) with R² if using regression
        panel_label = chr(ord("a") + idx)
        if method_name == "linear_regression" and n_authors in regression_results:
            r2_text = f"R² = {regression_results[n_authors]['r2']:.3f}"
            ax.text(
                0.5,
                -0.15,
                r2_text,
                transform=ax.transAxes,
                fontsize=9,
                ha="center",
                va="top",
            )

        ax.text(
            -0.25,
            1.15,  # Increased from 1.05 to accommodate moved plots
            f"({panel_label})",
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            va="bottom",
        )

        # Draw "authors" at the bottom using circles
        y_pos = 5.5   # Below the heatmap (below y=5.0)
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
                (x_pos, y_pos + 0.18),  # Head above body
                0.07,
                color="black",
                transform=ax.transData,
                clip_on=False,
            )
            ax.add_patch(body)
            ax.add_patch(head)

        # Keep the full [1,5] range visible
        ax.set_xlim(1.0, 5.0)
        ax.set_ylim(5.0, 1.0)  # Inverted Y limits (5 at bottom, 1 at top)

    # One shared horizontal colorbar for all subplots, at the top
    if last_im is not None:
        # Manual axes for colorbar - at the very top of the figure
        cbar_ax = fig.add_axes([0.25, 0.88, 0.50, 0.03])  # Higher position, thinner bar
        cbar = fig.colorbar(
            last_im,
            cax=cbar_ax,
            orientation="horizontal",
        )
        cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cbar.set_ticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8)  # Smaller font
        # Ticks on top side of the bar
        cbar.ax.xaxis.set_ticks_position("top")
        cbar.ax.xaxis.set_label_position("top")
        cbar.ax.tick_params(labelsize=8)  # Smaller tick labels

    return fig, papers_by_size, regression_results


def main():
    """Main execution function."""
    print("=" * 60)
    print("Figure 2 - Linear Regression Analysis (NumPy only)")
    print("'Academic co-authorship is a risky game'")
    print("=" * 60)

    data_file = r"C:\Users\AMIT\Desktop\risky-game-2\data\single_sim_20251212_215759.json"
    data = load_json_data(data_file)

    if data is None:
        print("No data available.")
        return

    # Create output directory for all versions
    current_dir = Path.cwd()
    output_dir = current_dir / "figure2_regression"
    output_dir.mkdir(exist_ok=True)
    print(f"\nCreating output directory: {output_dir}")

    # Define interpolation methods including linear regression
    interpolation_methods = [
        ("normal", "nearest"),  # Original method
        ("linear_regression", "bilinear"),  # NEW: Linear regression
        ("bilinear", "bilinear"),
        ("knn_3", "nearest"),
        ("matrix_factorization", "bilinear"),
        ("idw", "bilinear")
    ]

    all_regression_results = {}

    for method_name, interpolation in interpolation_methods:
        print(f"\n{'='*50}")
        print(f"Generating figure with {method_name} interpolation...")
        print('='*50)

        # Create figure for this interpolation method
        fig, papers_data, regression_results = create_figure2_with_interpolation(
            data,
            interpolation=interpolation,
            method_name=method_name
        )

        if fig is None:
            continue

        # Store regression results if applicable
        if method_name == "linear_regression":
            all_regression_results = regression_results

            # Save regression results to text file
            results_path = output_dir / "regression_results.txt"
            with open(results_path, 'w') as f:
                f.write("Linear Regression Analysis Results (NumPy Implementation)\n")
                f.write("="*50 + "\n\n")

                for n_authors in sorted(regression_results.keys()):
                    stats = regression_results[n_authors]
                    f.write(f"Panel with {n_authors} authors:\n")
                    f.write(f"  R² Score: {stats['r2']:.4f}\n")
                    f.write(f"  Equation: {stats['equation']}\n")
                    f.write(f"  Number of data points: {stats['n_data_points']}\n")
                    f.write(f"  Total papers: {stats['total_papers']:.0f}\n")
                    f.write(f"  Coefficients:\n")
                    f.write(f"    - Intercept: {stats['coefficients']['intercept']:.4f}\n")
                    f.write(f"    - Contribution Spectrum: {stats['coefficients']['contribution_spectrum']:.4f}\n")
                    f.write(f"    - Utility Spectrum: {stats['coefficients']['utility_spectrum']:.4f}\n")
                    f.write("\n")

                # Calculate overall R² (weighted average)
                total_papers = sum(stats['total_papers'] for stats in regression_results.values())
                weighted_r2 = sum(stats['r2'] * stats['total_papers'] for stats in regression_results.values()) / total_papers
                f.write(f"\nOverall weighted R² across all panels: {weighted_r2:.4f}\n")

            print(f"\nRegression results saved to: {results_path}")

        # Save with appropriate filename
        png_path = output_dir / f"figure2_{method_name}.png"
        pdf_path = output_dir / f"figure2_{method_name}.pdf"

        fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white", edgecolor="none")
        print(f"Saved: {png_path}")

        fig.savefig(pdf_path, format="pdf", bbox_inches="tight", facecolor="white")
        print(f"Saved: {pdf_path}")

        plt.close(fig)  # Close figure to free memory

    # Print summary of regression results
    if all_regression_results:
        print("\n" + "="*60)
        print("SUMMARY - Linear Regression R² Values:")
        print("="*60)
        for n_authors in sorted(all_regression_results.keys()):
            print(f"{n_authors} authors: R² = {all_regression_results[n_authors]['r2']:.4f}")

        # Overall weighted R²
        total_papers = sum(stats['total_papers'] for stats in all_regression_results.values())
        weighted_r2 = sum(stats['r2'] * stats['total_papers'] for stats in all_regression_results.values()) / total_papers
        print(f"\nOverall weighted R²: {weighted_r2:.4f}")

    print("\n" + "=" * 60)
    print(f"All figures created in: {output_dir}")
    print("Done!")


if __name__ == "__main__":
    main()