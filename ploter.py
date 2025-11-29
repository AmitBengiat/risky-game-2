# library imports
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from typing import Dict, List, Optional
import pandas as pd
from matplotlib.gridspec import GridSpec

# project imports
from utils import Utils


class Ploter:
    """
    Visualization and plotting for network co-authorship simulations.
    """

    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")

    # Color scheme
    COLORS = {
        'completed': '#2ecc71',
        'terminated': '#e74c3c',
        'withdrawn': '#f39c12',
        'accepted': '#3498db',
        'active': '#9b59b6',
        'friendship': '#1abc9c',
        'collaboration': '#e67e22'
    }

    def __init__(self):
        """Initialize plotter."""
        pass

    def plot_utility_distribution(self,
                                  utilities: Dict[int, float],
                                  save_path: str):
        """
        Plot distribution of agent utilities.

        Args:
            utilities: Dictionary mapping agent_id to utility
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        values = list(utilities.values())

        # Histogram
        axes[0].hist(values, bins=20, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('Utility')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Utility Distribution')
        axes[0].axvline(np.mean(values), color='red', linestyle='--',
                        label=f'Mean: {np.mean(values):.2f}')
        axes[0].axvline(np.median(values), color='green', linestyle='--',
                        label=f'Median: {np.median(values):.2f}')
        axes[0].legend()

        # Box plot
        axes[1].boxplot(values, vert=True)
        axes[1].set_ylabel('Utility')
        axes[1].set_title('Utility Box Plot')
        axes[1].set_xticks([])

        # Lorenz curve for inequality
        sorted_values = np.sort(values)
        cumsum = np.cumsum(sorted_values)
        lorenz = cumsum / cumsum[-1]
        n = len(values)

        axes[2].plot(np.arange(n) / n, lorenz, 'b-', linewidth=2)
        axes[2].plot([0, 1], [0, 1], 'k--', alpha=0.3)
        axes[2].set_xlabel('Cumulative % of Agents')
        axes[2].set_ylabel('Cumulative % of Utility')
        axes[2].set_title(f'Lorenz Curve (Gini: {Utils.calculate_gini_coefficient(values):.3f})')
        axes[2].fill_between(np.arange(n) / n, 0, lorenz, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Utility distribution plot saved to {save_path}")

    def plot_network_metrics(self,
                             network_states: List[Dict],
                             save_path: str):
        """
        Plot network metrics over time.

        Args:
            network_states: List of network state dictionaries
            save_path: Path to save the plot
        """
        if not network_states:
            return

        # Extract time series data
        steps = [state['step'] for state in network_states]
        metrics = {
            'n_edges': [state['n_friendship_edges'] for state in network_states],
            'avg_weight': [state['avg_friendship_weight'] for state in network_states],
            'density': [state['network_density'] for state in network_states],
            'clustering': [state['avg_clustering'] for state in network_states],
            'n_papers': [state['n_active_papers'] for state in network_states],
            'components': [state['n_connected_components'] for state in network_states]
        }

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        # Plot each metric
        titles = ['Number of Edges', 'Average Weight', 'Network Density',
                  'Clustering Coefficient', 'Active Papers', 'Connected Components']

        for i, (key, title) in enumerate(zip(metrics.keys(), titles)):
            axes[i].plot(steps, metrics[key], linewidth=2)
            axes[i].set_xlabel('Time Step')
            axes[i].set_ylabel(title)
            axes[i].set_title(title)
            axes[i].grid(True, alpha=0.3)

        plt.suptitle('Network Metrics Evolution', fontsize=16)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Network metrics plot saved to {save_path}")

    def plot_paper_outcomes(self,
                            papers: Dict,
                            save_path: str):
        """
        Plot paper outcome statistics.

        Args:
            papers: Dictionary with 'completed', 'terminated', and 'active' papers
            save_path: Path to save the plot
        """
        fig = plt.figure(figsize=(15, 10))
        gs = GridSpec(3, 3, figure=fig)

        # Pie chart of outcomes
        ax1 = fig.add_subplot(gs[0, :2])
        outcomes = [len(papers['completed']),
                    len(papers['terminated']),
                    len(papers['active'])]
        labels = ['Completed', 'Terminated', 'Active']
        colors = [self.COLORS['completed'], self.COLORS['terminated'], self.COLORS['active']]

        if sum(outcomes) > 0:
            ax1.pie(outcomes, labels=labels, colors=colors, autopct='%1.1f%%')
            ax1.set_title('Paper Outcomes Distribution')

        # Duration distribution for completed papers
        ax2 = fig.add_subplot(gs[1, :])
        if papers['completed']:
            durations = [p['duration_weeks'] for p in papers['completed']]
            ax2.hist(durations, bins=20, edgecolor='black',
                     color=self.COLORS['completed'], alpha=0.7)
            ax2.set_xlabel('Duration (weeks)')
            ax2.set_ylabel('Number of Papers')
            ax2.set_title('Completed Papers Duration Distribution')
            ax2.axvline(np.mean(durations), color='red', linestyle='--',
                        label=f'Mean: {np.mean(durations):.1f}')
            ax2.legend()

        # Team size distribution
        ax3 = fig.add_subplot(gs[2, 0])
        all_papers = papers['completed'] + papers['terminated']
        if all_papers:
            team_sizes = [len(p['author_list']) for p in all_papers]
            unique_sizes, counts = np.unique(team_sizes, return_counts=True)
            ax3.bar(unique_sizes, counts, edgecolor='black')
            ax3.set_xlabel('Team Size')
            ax3.set_ylabel('Number of Papers')
            ax3.set_title('Team Size Distribution')
            ax3.set_xticks(unique_sizes)

        # Ultimatum frequency
        ax4 = fig.add_subplot(gs[2, 1:])
        if all_papers:
            ultimatum_counts = [p['n_ultimatums'] for p in all_papers]
            unique_counts, frequencies = np.unique(ultimatum_counts, return_counts=True)
            ax4.bar(unique_counts, frequencies, edgecolor='black',
                    color=self.COLORS['withdrawn'])
            ax4.set_xlabel('Number of Ultimatums')
            ax4.set_ylabel('Number of Papers')
            ax4.set_title('Ultimatums per Paper')
            ax4.set_xticks(unique_counts)

        plt.suptitle('Paper Outcome Analysis', fontsize=16)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Paper outcomes plot saved to {save_path}")

    def plot_ultimatum_analysis(self,
                                papers: Dict,
                                save_path: str):
        """
        Analyze and plot ultimatum patterns.

        Args:
            papers: Dictionary with paper results
            save_path: Path to save the plot
        """
        # Collect all ultimatums
        all_ultimatums = []
        for paper_list in [papers['completed'], papers['terminated']]:
            for paper in paper_list:
                for ultimatum in paper.get('ultimatum_history', []):
                    ultimatum['paper_outcome'] = 'completed' if paper in papers['completed'] else 'terminated'
                    all_ultimatums.append(ultimatum)

        if not all_ultimatums:
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Outcome distribution
        outcomes = [u['outcome'] for u in all_ultimatums]
        outcome_counts = {o: outcomes.count(o) for o in set(outcomes)}

        axes[0, 0].bar(outcome_counts.keys(), outcome_counts.values(),
                       color=[self.COLORS.get(k, 'gray') for k in outcome_counts.keys()],
                       edgecolor='black')
        axes[0, 0].set_xlabel('Ultimatum Outcome')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].set_title('Ultimatum Outcomes')

        # Position jump analysis
        jumps = []
        for u in all_ultimatums:
            if 'current_position' in u and 'desired_position' in u:
                jumps.append(u['current_position'] - u['desired_position'])

        if jumps:
            axes[0, 1].hist(jumps, bins=range(1, max(jumps) + 2), edgecolor='black', alpha=0.7)
            axes[0, 1].set_xlabel('Position Jump Size')
            axes[0, 1].set_ylabel('Frequency')
            axes[0, 1].set_title('Requested Position Improvements')

        # Timing analysis
        weeks = [u['week'] for u in all_ultimatums if 'week' in u]
        if weeks:
            axes[1, 0].hist(weeks, bins=20, edgecolor='black', alpha=0.7,
                            color=self.COLORS['collaboration'])
            axes[1, 0].set_xlabel('Week in Project')
            axes[1, 0].set_ylabel('Number of Ultimatums')
            axes[1, 0].set_title('Ultimatum Timing')

        # Success rate by position
        position_stats = {}
        for u in all_ultimatums:
            if 'current_position' in u:
                pos = u['current_position']
                if pos not in position_stats:
                    position_stats[pos] = {'total': 0, 'accepted': 0}
                position_stats[pos]['total'] += 1
                if u['outcome'] == 'accepted':
                    position_stats[pos]['accepted'] += 1

        if position_stats:
            positions = sorted(position_stats.keys())
            success_rates = [position_stats[p]['accepted'] / position_stats[p]['total']
                             for p in positions]
            axes[1, 1].bar(positions, success_rates, edgecolor='black',
                           color=self.COLORS['accepted'])
            axes[1, 1].set_xlabel('Current Position')
            axes[1, 1].set_ylabel('Acceptance Rate')
            axes[1, 1].set_title('Ultimatum Success Rate by Position')
            axes[1, 1].set_ylim(0, 1)

        plt.suptitle('Ultimatum Behavior Analysis', fontsize=16)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Ultimatum analysis plot saved to {save_path}")

    def plot_network_evolution(self,
                               network_states: List[Dict],
                               save_path: str):
        """
        Plot detailed network evolution.

        Args:
            network_states: List of network state snapshots
            save_path: Path to save the plot
        """
        if not network_states:
            return

        df = pd.DataFrame(network_states)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Edge count and average weight
        ax1 = axes[0, 0]
        ax1_twin = ax1.twinx()
        ax1.plot(df['step'], df['n_friendship_edges'], 'b-', label='Edges', linewidth=2)
        ax1_twin.plot(df['step'], df['avg_friendship_weight'], 'r-',
                      label='Avg Weight', linewidth=2, alpha=0.7)
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Number of Edges', color='b')
        ax1_twin.set_ylabel('Average Weight', color='r')
        ax1.set_title('Friendship Network Evolution')
        ax1.tick_params(axis='y', labelcolor='b')
        ax1_twin.tick_params(axis='y', labelcolor='r')

        # Density and clustering
        axes[0, 1].plot(df['step'], df['network_density'], label='Density', linewidth=2)
        axes[0, 1].plot(df['step'], df['avg_clustering'], label='Clustering',
                        linewidth=2, linestyle='--')
        axes[0, 1].set_xlabel('Time Step')
        axes[0, 1].set_ylabel('Value')
        axes[0, 1].set_title('Network Structure Metrics')
        axes[0, 1].legend()
        axes[0, 1].set_ylim(0, 1)

        # Papers and clique size
        axes[1, 0].plot(df['step'], df['n_active_papers'], linewidth=2,
                        color=self.COLORS['active'])
        axes[1, 0].fill_between(df['step'], 0, df['n_active_papers'], alpha=0.3,
                                color=self.COLORS['active'])
        axes[1, 0].set_xlabel('Time Step')
        axes[1, 0].set_ylabel('Active Papers')
        axes[1, 0].set_title('Active Collaborations Over Time')

        # Connected components
        axes[1, 1].plot(df['step'], df['n_connected_components'], linewidth=2,
                        color='purple')
        axes[1, 1].set_xlabel('Time Step')
        axes[1, 1].set_ylabel('Connected Components')
        axes[1, 1].set_title('Network Fragmentation')
        axes[1, 1].axhline(1, color='green', linestyle='--', alpha=0.5,
                           label='Fully Connected')
        axes[1, 1].legend()

        plt.suptitle('Network Evolution Analysis', fontsize=16)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Network evolution plot saved to {save_path}")

    def plot_friendship_snapshots(self,
                                  snapshots: List[Dict],
                                  save_path: str,
                                  max_snapshots: int = 6):
        """
        Plot friendship network at different time points.

        Args:
            snapshots: List of network snapshots
            save_path: Path to save the plot
            max_snapshots: Maximum number of snapshots to display
        """
        if not snapshots:
            return

        # Select snapshots to display
        n_snapshots = min(len(snapshots), max_snapshots)
        indices = np.linspace(0, len(snapshots) - 1, n_snapshots, dtype=int)
        selected_snapshots = [snapshots[i] for i in indices]

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        for i, snapshot in enumerate(selected_snapshots):
            ax = axes[i]

            # Create graph from snapshot
            G = nx.Graph()
            G.add_nodes_from(snapshot['snapshot']['nodes'])

            for edge in snapshot['snapshot']['edges']:
                G.add_edge(edge['source'], edge['target'],
                           weight=edge['weight'])

            # Layout
            pos = nx.spring_layout(G, k=1, iterations=50)

            # Draw network
            nx.draw_networkx_nodes(G, pos, ax=ax, node_color='lightblue',
                                   node_size=300, alpha=0.8)

            # Draw edges with varying thickness based on weight
            edges = G.edges()
            weights = [G[u][v]['weight'] for u, v in edges]
            nx.draw_networkx_edges(G, pos, ax=ax, width=[w * 3 for w in weights],
                                   alpha=0.6)

            # Labels
            nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)

            ax.set_title(f"Step {snapshot['step']}")
            ax.axis('off')

        # Remove empty subplots
        for i in range(n_snapshots, 6):
            fig.delaxes(axes[i])

        plt.suptitle('Friendship Network Evolution Snapshots', fontsize=16)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Friendship snapshots saved to {save_path}")

    def plot_parameter_effects(self,
                               param_values: Dict,
                               metrics: Dict,
                               save_path: str):
        """
        Plot effects of parameters on metrics.

        Args:
            param_values: Dictionary of parameter values
            metrics: Dictionary of metric values
            save_path: Path to save the plot
        """
        # Select key parameters to visualize
        key_params = ['n_agents', 'exploration_mean', 'lambda_friendship', 'max_clique_size']
        available_params = [p for p in key_params if p in param_values]

        if not available_params:
            return

        n_params = len(available_params)
        n_metrics = len(metrics)

        fig, axes = plt.subplots(n_metrics, n_params, figsize=(4 * n_params, 4 * n_metrics))

        if n_metrics == 1:
            axes = axes.reshape(1, -1)
        if n_params == 1:
            axes = axes.reshape(-1, 1)

        for i, metric_name in enumerate(metrics.keys()):
            for j, param_name in enumerate(available_params):
                ax = axes[i, j]

                # Group by parameter value
                param_vals = param_values[param_name]
                metric_vals = metrics[metric_name]

                # Create scatter plot with averages
                unique_params = sorted(set(param_vals))
                avg_metrics = []
                std_metrics = []

                for val in unique_params:
                    indices = [k for k, v in enumerate(param_vals) if v == val]
                    values = [metric_vals[k] for k in indices]
                    avg_metrics.append(np.mean(values))
                    std_metrics.append(np.std(values))

                ax.errorbar(unique_params, avg_metrics, yerr=std_metrics,
                            marker='o', capsize=5, linewidth=2, markersize=8)

                ax.set_xlabel(param_name.replace('_', ' ').title())
                if j == 0:
                    ax.set_ylabel(metric_name.replace('_', ' ').title())
                if i == 0:
                    ax.set_title(param_name.replace('_', ' ').title())

                ax.grid(True, alpha=0.3)

        plt.suptitle('Parameter Effects on Metrics', fontsize=16)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Parameter effects plot saved to {save_path}")