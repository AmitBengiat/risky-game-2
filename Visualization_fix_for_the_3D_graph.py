import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from scipy.ndimage import gaussian_filter1d
from scipy import stats


def load_data(json_path):
    """Load the JSON data from file"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def generate_distribution_from_stats(mean, std, n_points=1000):
    """
    Generate synthetic data points from mean and std using normal distribution
    """
    if mean == 0 and std == 0:
        return np.array([])

    # Generate points from normal distribution
    points = np.random.normal(mean, std, n_points)
    # Ensure no negative values (utility can't be negative)
    points = np.maximum(points, 0)

    return points


def create_3d_distribution_plot(data, output_path='utility_distribution_adjusted_view.png'):
    """
    Create a 3D distribution plot with adjusted camera angle
    to emphasize the shift in distribution peaks
    """
    fig = plt.figure(figsize=(16, 12))
    ax = fig.add_subplot(111, projection='3d')

    # Create color gradients
    n_results = len(data)
    strategic_colors = plt.cm.Blues(np.linspace(0.3, 0.9, n_results))
    greedy_colors = plt.cm.Reds(np.linspace(0.3, 0.9, n_results))

    # Find global utility range from the actual statistics
    all_means = []
    all_stds = []
    for result in data:
        if result['strategic_stats']['mean'] > 0:
            all_means.append(result['strategic_stats']['mean'])
            all_stds.append(result['strategic_stats']['std'])
        if result['greedy_stats']['mean'] > 0:
            all_means.append(result['greedy_stats']['mean'])
            all_stds.append(result['greedy_stats']['std'])

    if all_means:
        global_mean = np.mean(all_means)
        global_std = np.max(all_stds)
        utility_min = max(0, global_mean - 3 * global_std)
        utility_max = global_mean + 3 * global_std
        utility_range = (utility_min, utility_max)
    else:
        utility_range = (0, 100000)

    # Track max density for z-axis scaling
    max_density = 0

    # Plot distributions
    for i, result in enumerate(data):
        strategic_ratio = result['strategic_ratio']
        y_position = strategic_ratio * 100

        # Plot strategic agents
        if result['strategic_stats']['mean'] > 0:
            # Generate synthetic distribution
            strategic_data = generate_distribution_from_stats(
                result['strategic_stats']['mean'],
                result['strategic_stats']['std']
            )

            if len(strategic_data) > 1:
                hist_s, bins_s = np.histogram(
                    strategic_data,
                    bins=40,
                    range=utility_range,
                    density=True
                )
                bin_centers_s = (bins_s[:-1] + bins_s[1:]) / 2
                max_density = max(max_density, np.max(hist_s))

                # Apply Gaussian smoothing
                hist_s_smooth = gaussian_filter1d(hist_s, sigma=2.0)

                # Plot main line
                ax.plot(bin_centers_s,
                        [y_position] * len(bin_centers_s),
                        hist_s_smooth,
                        color=strategic_colors[i],
                        alpha=0.95,
                        linewidth=3.0,
                        zorder=10)

                # Add vertical lines for 3D effect
                for j in range(0, len(bin_centers_s), 2):  # Every other line for performance
                    ax.plot([bin_centers_s[j], bin_centers_s[j]],
                            [y_position, y_position],
                            [0, hist_s_smooth[j]],
                            color=strategic_colors[i],
                            alpha=0.15,
                            linewidth=0.6)

        # Plot greedy agents
        if result['greedy_stats']['mean'] > 0:
            # Generate synthetic distribution
            greedy_data = generate_distribution_from_stats(
                result['greedy_stats']['mean'],
                result['greedy_stats']['std']
            )

            if len(greedy_data) > 1:
                hist_g, bins_g = np.histogram(
                    greedy_data,
                    bins=40,
                    range=utility_range,
                    density=True
                )
                bin_centers_g = (bins_g[:-1] + bins_g[1:]) / 2
                max_density = max(max_density, np.max(hist_g))

                # Apply Gaussian smoothing
                hist_g_smooth = gaussian_filter1d(hist_g, sigma=2.0)

                # Plot main line
                ax.plot(bin_centers_g,
                        [y_position] * len(bin_centers_g),
                        hist_g_smooth,
                        color=greedy_colors[i],
                        alpha=0.95,
                        linewidth=3.0,
                        zorder=10)

                # Add vertical lines for 3D effect
                for j in range(0, len(bin_centers_g), 2):  # Every other line
                    ax.plot([bin_centers_g[j], bin_centers_g[j]],
                            [y_position, y_position],
                            [0, hist_g_smooth[j]],
                            color=greedy_colors[i],
                            alpha=0.15,
                            linewidth=0.6)

    # Styling - adjusted for better view of distribution shifts
    ax.set_xlabel('Utility', fontsize=16, labelpad=12, weight='bold')
    ax.set_ylabel('Strategic Agents (%)', fontsize=16, labelpad=12, weight='bold')
    ax.set_zlabel('Probability Density', fontsize=16, labelpad=12, weight='bold')
    ax.set_title('Utility Distribution: Strategic vs Greedy Agents\nPost-Training Evaluation',
                 fontsize=18, pad=25, weight='bold')

    ax.set_xlim(utility_range)
    ax.set_ylim(0, 100)
    if max_density > 0:
        ax.set_zlim(0, max_density * 1.15)

    # ADJUSTED CAMERA ANGLE:
    # Perpendicular to utility axis (X-axis), looking along the utility direction
    # This view emphasizes how distributions shift along the utility axis
    # elev: slight upward angle to see depth
    # azim: 90 means looking along X-axis (perpendicular to utility)
    # Small deviation from 90 adds side perspective
    ax.view_init(elev=12, azim=85)

    # Enhanced grid and styling
    ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.8)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('gray')
    ax.yaxis.pane.set_edgecolor('gray')
    ax.zaxis.pane.set_edgecolor('gray')
    ax.xaxis.pane.set_alpha(0.1)
    ax.yaxis.pane.set_alpha(0.1)
    ax.zaxis.pane.set_alpha(0.1)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='blue', alpha=0.7, label='Strategic Agents (DRL)'),
        Patch(facecolor='red', alpha=0.7, label='Greedy Agents')
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=13,
              framealpha=0.95, edgecolor='gray', fancybox=True,
              shadow=True)

    # Add tick parameters for better readability
    ax.tick_params(axis='x', labelsize=11)
    ax.tick_params(axis='y', labelsize=11)
    ax.tick_params(axis='z', labelsize=11)

    plt.tight_layout()

    # Save the figure
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"✓ Plot saved to: {output_path}")

    return fig, ax


def print_summary(data):
    """Print summary statistics"""
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)

    for result in data:
        ratio = result['strategic_ratio']
        print(f"\n{ratio * 100:.0f}% Strategic Agents:")
        print(f"  Strategic ({result['num_strategic']:,}): "
              f"μ={result['strategic_stats']['mean']:.2f}, "
              f"σ={result['strategic_stats']['std']:.2f}")
        print(f"  Greedy ({result['num_greedy']:,}): "
              f"μ={result['greedy_stats']['mean']:.2f}, "
              f"σ={result['greedy_stats']['std']:.2f}")

        if result['num_strategic'] > 0 and result['num_greedy'] > 0:
            advantage = result['strategic_stats']['mean'] - result['greedy_stats']['mean']
            relative_advantage = (advantage / result['greedy_stats']['mean'] * 100) if \
                result['greedy_stats']['mean'] > 0 else 0
            print(f"  Strategic advantage: {advantage:.2f} ({relative_advantage:.1f}%)")


def main():
    """Main function"""
    # JSON file path
    json_path = r"C:\Users\AMIT\Desktop\risky-game-2\evaluation_results_20260223_181936\evaluation_summary.json"

    print("=" * 70)
    print("UTILITY DISTRIBUTION VISUALIZER")
    print("=" * 70)
    print(f"\nLoading data from: {json_path}")

    # Load data
    data = load_data(json_path)
    print(f"✓ Loaded {len(data)} configurations")

    # Print summary
    print_summary(data)

    # Create visualization
    print("\n" + "=" * 70)
    print("Creating 3D visualization with adjusted camera angle...")
    print("Camera settings: elev=12° (slight upward), azim=85° (along utility axis)")
    print("This view looks perpendicular to utility, with slight side tilt")
    print("=" * 70)

    fig, ax = create_3d_distribution_plot(data)

    print("\n✓ Visualization complete!")
    print("\nCamera: Looking along utility axis (perpendicular to it)")
    print("This clearly shows distribution differences across strategic ratios")
    print("You can adjust by changing: elev (up/down) and azim (side tilt)")
    print("  - azim=90°: perpendicular to utility axis")
    print("  - azim=85-95°: slight side angles for depth")
    print("  - elev=10-15°: optimal for seeing all layers")

    # Show the plot
    plt.show()


if __name__ == "__main__":
    main()