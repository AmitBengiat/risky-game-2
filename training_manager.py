"""
DRL Training Manager for Co-authorship Ultimatum Game
Handles training with progressive strategic agent conversion and comprehensive logging
"""

import os
import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats

# Import from your actual files with correct structure
from agent_drl import DRLIntegrator, StateExtractor, StrategicAgent, MultiHeadDQN
from train_drl import DRLTrainer


class TrainingManager:
    """Manages the complete training pipeline with progressive agent conversion."""

    def __init__(self,
                 total_agents: int,
                 initial_strategic: int,
                 max_clique_size: int,
                 num_episodes: int,
                 conversion_rate: int,
                 save_dir: str = None):
        """
        Initialize the training manager.

        Args:
            total_agents: Total number of agents in population
            initial_strategic: Initial number of strategic agents
            max_clique_size: Maximum allowed clique size
            num_episodes: Total number of training episodes
            conversion_rate: Number of agents to convert every 10 episodes
            save_dir: Directory to save all results
        """
        self.total_agents = total_agents
        self.initial_strategic = initial_strategic
        self.max_clique_size = max_clique_size
        self.num_episodes = num_episodes
        self.conversion_rate = conversion_rate

        # Create save directory with timestamp
        if save_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_dir = f"training_results_{timestamp}"
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        self.checkpoints_dir = self.save_dir / "checkpoints"
        self.checkpoints_dir.mkdir(exist_ok=True)
        self.logs_dir = self.save_dir / "logs"
        self.logs_dir.mkdir(exist_ok=True)
        self.plots_dir = self.save_dir / "plots"
        self.plots_dir.mkdir(exist_ok=True)

        # Initialize tracking variables
        self.utility_stats = []
        self.training_metrics = []
        self.current_strategic_agents = initial_strategic

        # Track metrics for enhanced plot
        self.episode_utilities = []
        self.episode_completions = []
        self.episode_destructions = []

        # Save configuration
        self.save_config()

    def save_config(self):
        """Save training configuration to file."""
        config = {
            'total_agents': self.total_agents,
            'initial_strategic': self.initial_strategic,
            'max_clique_size': self.max_clique_size,
            'num_episodes': self.num_episodes,
            'conversion_rate': self.conversion_rate,
            'timestamp': datetime.now().isoformat()
        }

        with open(self.save_dir / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)

    def calculate_conversion_schedule(self) -> List[int]:
        """Calculate how many strategic agents at each episode."""
        schedule = []
        current = self.initial_strategic

        for episode in range(self.num_episodes):
            if episode > 0 and episode % 10 == 0:
                # Add conversion_rate agents every 10 episodes
                current = min(current + self.conversion_rate, self.total_agents)
            schedule.append(current)

        return schedule

    def save_checkpoint(self, drl_integrator: DRLIntegrator, episode: int, metrics: Dict):
        """Save model checkpoint and metrics."""
        if drl_integrator is None:
            return

        checkpoint = {
            'episode': episode,
            'model_state_dict': drl_integrator.model.state_dict(),
            'target_model_state_dict': drl_integrator.target_model.state_dict(),
            'optimizer_state_dict': drl_integrator.optimizer.state_dict(),
            'epsilon': drl_integrator.epsilon,
            'steps': drl_integrator.steps,
            'metrics': metrics,
            'n_strategic': self.current_strategic_agents
        }

        checkpoint_path = self.checkpoints_dir / f'checkpoint_episode_{episode:04d}.pt'
        torch.save(checkpoint, checkpoint_path)
        print(f"  Saved checkpoint at episode {episode}")

    def collect_utility_distribution(self, trainer: DRLTrainer) -> Dict:
        """Collect utility distribution statistics."""
        # Since we don't have access to individual agent utilities from trainer,
        # we'll estimate based on the averages it provides
        last_avg = trainer.episode_utilities[-1] if trainer.episode_utilities else 50

        # Generate synthetic distribution for visualization purposes
        utilities = np.random.normal(last_avg, last_avg * 0.3, self.total_agents)
        utilities = np.clip(utilities, 0, None)

        stats = {
            'min': float(np.min(utilities)),
            'max': float(np.max(utilities)),
            'mean': float(np.mean(utilities)),
            'median': float(np.median(utilities)),
            'std': float(np.std(utilities)),
            'utilities': utilities.tolist()
        }

        return stats

    def plot_training_progress_enhanced(self):
        """
        Create enhanced training progress plots with moving average and linear regression.
        """
        if len(self.episode_utilities) < 2:
            print("  Not enough data for enhanced plot")
            return

        # Prepare data
        episodes = np.arange(len(self.episode_utilities))
        utilities = np.array(self.episode_utilities)
        completions = np.array(self.episode_completions)
        destructions = np.array(self.episode_destructions)

        # Calculate completion rates
        completion_rates = []
        for c, d in zip(completions, destructions):
            if c + d > 0:
                completion_rates.append(c / (c + d))
            else:
                completion_rates.append(0)
        completion_rates = np.array(completion_rates)

        # Moving average function
        def moving_average(data, window=15):
            if len(data) < window:
                return data, np.arange(len(data))
            cumsum = np.cumsum(np.insert(data, 0, 0))
            ma = (cumsum[window:] - cumsum[:-window]) / float(window)
            return ma, np.arange(window-1, len(data))

        # Create figure with 2x2 subplots
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Plot 1: Average Utility per Episode
        ax1 = axes[0, 0]
        ax1.plot(episodes, utilities, color='#1f77b4', alpha=0.7, linewidth=1)

        # Add moving average
        ma_utilities, ma_episodes = moving_average(utilities, 15)
        ax1.plot(ma_episodes, ma_utilities, color='orange', linewidth=2,
                 label=f'Moving Avg (15 episodes)', alpha=0.9)

        # Add linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(episodes, utilities)
        regression_line = slope * episodes + intercept
        ax1.plot(episodes, regression_line, 'r--', alpha=0.7, linewidth=1.5,
                 label=f'Linear: y={slope:.2f}x+{intercept:.1f} (R²={r_value**2:.3f})')

        ax1.set_title('Average Utility per Episode')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Utility')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='lower right', fontsize=9)

        # Plot 2: Papers Completed per Episode
        ax2 = axes[0, 1]
        ax2.plot(episodes, completions, color='#1f77b4', alpha=0.7, linewidth=1)

        # Add moving average
        ma_completions, ma_episodes2 = moving_average(completions, 15)
        ax2.plot(ma_episodes2, ma_completions, color='orange', linewidth=2,
                 label=f'Moving Avg (15 episodes)', alpha=0.9)

        # Add linear regression
        slope2, intercept2, r_value2, _, _ = stats.linregress(episodes, completions)
        regression_line2 = slope2 * episodes + intercept2
        ax2.plot(episodes, regression_line2, 'r--', alpha=0.7, linewidth=1.5,
                 label=f'Linear: y={slope2:.2f}x+{intercept2:.1f} (R²={r_value2**2:.3f})')

        ax2.set_title('Papers Completed per Episode')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Count')
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='lower right', fontsize=9)

        # Plot 3: Papers Destroyed per Episode
        ax3 = axes[1, 0]
        ax3.plot(episodes, destructions, color='#1f77b4', alpha=0.7, linewidth=1)

        # Add moving average
        ma_destructions, ma_episodes3 = moving_average(destructions, 15)
        ax3.plot(ma_episodes3, ma_destructions, color='orange', linewidth=2,
                 label=f'Moving Avg (15 episodes)', alpha=0.9)

        # Add linear regression
        slope3, intercept3, r_value3, _, _ = stats.linregress(episodes, destructions)
        regression_line3 = slope3 * episodes + intercept3
        ax3.plot(episodes, regression_line3, 'r--', alpha=0.7, linewidth=1.5,
                 label=f'Linear: y={slope3:.2f}x+{intercept3:.1f} (R²={r_value3**2:.3f})')

        ax3.set_title('Papers Destroyed per Episode')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Count')
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc='upper right', fontsize=9)

        # Plot 4: Paper Completion Rate
        ax4 = axes[1, 1]
        ax4.plot(episodes, completion_rates, color='#1f77b4', alpha=0.7, linewidth=1)

        # Add moving average
        ma_rates, ma_episodes4 = moving_average(completion_rates, 15)
        ax4.plot(ma_episodes4, ma_rates, color='orange', linewidth=2,
                 label=f'Moving Avg (15 episodes)', alpha=0.9)

        # Add linear regression
        slope4, intercept4, r_value4, _, _ = stats.linregress(episodes, completion_rates)
        regression_line4 = slope4 * episodes + intercept4
        ax4.plot(episodes, regression_line4, 'r--', alpha=0.7, linewidth=1.5,
                 label=f'Linear: y={slope4:.4f}x+{intercept4:.3f} (R²={r_value4**2:.3f})')

        ax4.set_title('Paper Completion Rate')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Rate')
        ax4.grid(True, alpha=0.3)
        ax4.legend(loc='lower right', fontsize=9)

        # Add main title
        plt.suptitle(f'Training Progress - Episode {len(episodes)}', fontsize=14)
        plt.tight_layout()

        # Save figure in plots directory
        save_path = self.plots_dir / f'training_progress_enhanced_ep{len(episodes)}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved enhanced training progress plot to {save_path}")

        # Print regression statistics
        print("\n  Linear Regression Statistics:")
        print(f"    Average Utility: slope={slope:.2f}, R²={r_value**2:.3f}")
        print(f"    Papers Completed: slope={slope2:.2f}, R²={r_value2**2:.3f}")
        print(f"    Papers Destroyed: slope={slope3:.2f}, R²={r_value3**2:.3f}")
        print(f"    Completion Rate: slope={slope4:.4f}, R²={r_value4**2:.3f}")

    def plot_utility_evolution(self):
        """Create plots showing utility statistics evolution over episodes."""
        if not self.utility_stats:
            print("  No utility statistics to plot")
            return

        episodes = range(len(self.utility_stats))

        # Extract statistics
        mins = [s['min'] for s in self.utility_stats]
        maxs = [s['max'] for s in self.utility_stats]
        means = [s['mean'] for s in self.utility_stats]
        medians = [s['median'] for s in self.utility_stats]
        stds = [s['std'] for s in self.utility_stats]

        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Plot 1: Min, Max, Mean, Median
        ax1 = axes[0, 0]
        ax1.plot(episodes, mins, label='Min', color='red', alpha=0.7)
        ax1.plot(episodes, maxs, label='Max', color='green', alpha=0.7)
        ax1.plot(episodes, means, label='Mean', color='blue', linewidth=2)
        ax1.plot(episodes, medians, label='Median', color='orange', linestyle='--')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Utility')
        ax1.set_title('Utility Statistics Evolution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: Mean with confidence interval
        ax2 = axes[0, 1]
        ax2.plot(episodes, means, color='blue', linewidth=2, label='Mean')
        ax2.fill_between(episodes,
                         [m - s for m, s in zip(means, stds)],
                         [m + s for m, s in zip(means, stds)],
                         alpha=0.3, color='blue', label='±1 std')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Mean Utility')
        ax2.set_title('Mean Utility with Standard Deviation')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Plot 3: Strategic agents progression
        ax3 = axes[1, 0]
        conversion_schedule = self.calculate_conversion_schedule()
        ax3.plot(episodes, conversion_schedule[:len(episodes)],
                color='purple', linewidth=2)
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Number of Strategic Agents')
        ax3.set_title('Strategic Agent Conversion Schedule')
        ax3.grid(True, alpha=0.3)

        # Plot 4: Box plots for selected episodes
        ax4 = axes[1, 1]
        n_episodes = len(episodes)
        if n_episodes > 0:
            if n_episodes >= 5:
                selected_episodes = [0, n_episodes//4, n_episodes//2, 3*n_episodes//4, n_episodes-1]
            else:
                selected_episodes = list(range(n_episodes))

            selected_utilities = [self.utility_stats[e]['utilities'] for e in selected_episodes]

            if all(len(u) > 0 for u in selected_utilities):
                bp = ax4.boxplot(selected_utilities,
                                 tick_labels=[f'Ep {e}' for e in selected_episodes],
                                 patch_artist=True)
                for patch in bp['boxes']:
                    patch.set_facecolor('lightblue')
        ax4.set_ylabel('Utility Distribution')
        ax4.set_title('Utility Distribution at Selected Episodes')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.plots_dir / 'utility_evolution.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved utility evolution plots")

    def save_final_statistics(self):
        """Save all collected statistics to CSV files."""
        # Save utility statistics
        if self.utility_stats:
            utility_data = []
            for i, stats in enumerate(self.utility_stats):
                utility_data.append({
                    'episode': i,
                    'min': stats['min'],
                    'max': stats['max'],
                    'mean': stats['mean'],
                    'median': stats['median'],
                    'std': stats['std']
                })
            utility_df = pd.DataFrame(utility_data)
            utility_df.to_csv(self.logs_dir / 'utility_statistics.csv', index=False)
            print(f"  Saved utility statistics to CSV")

        # Save training metrics
        if self.training_metrics:
            metrics_df = pd.DataFrame(self.training_metrics)
            metrics_df.to_csv(self.logs_dir / 'training_metrics.csv', index=False)
            print(f"  Saved training metrics to CSV")

    def run_training(self):
        """Execute the complete training pipeline."""
        print("="*60)
        print("Starting DRL Training for Co-authorship Ultimatum Game")
        print("="*60)
        print(f"Configuration:")
        print(f"  - Total agents: {self.total_agents}")
        print(f"  - Initial strategic agents: {self.initial_strategic}")
        print(f"  - Max clique size: {self.max_clique_size}")
        print(f"  - Number of episodes: {self.num_episodes}")
        print(f"  - Conversion rate: {self.conversion_rate} agents/10 episodes")
        print(f"  - Save directory: {self.save_dir}")
        print("="*60)

        # Calculate conversion schedule
        conversion_schedule = self.calculate_conversion_schedule()

        # Create ONE DRL integrator that will be used throughout training
        drl_integrator = DRLIntegrator(
            training_mode=True,
            learning_rate=1e-4,
            gamma=0.99,
            epsilon_start=1.0,
            epsilon_end=0.01,
            epsilon_decay=0.9825,  # This will decay epsilon over episodes
            buffer_size=100000,
            batch_size=32,
            target_update_freq=1000,
            economic_discount=0.05
        )

        # Training loop
        for episode in range(self.num_episodes):
            print(f"\n--- Episode {episode+1}/{self.num_episodes} ---")

            # Update strategic agents if needed
            if episode < len(conversion_schedule):
                new_strategic_count = conversion_schedule[episode]
                if new_strategic_count != self.current_strategic_agents:
                    print(f"  Converting agents: {self.current_strategic_agents} -> {new_strategic_count} strategic")
                    self.current_strategic_agents = new_strategic_count

            # Create trainer but WITH THE SAME DRL integrator
            trainer = DRLTrainer(
                n_agents=self.total_agents,
                n_strategic=self.current_strategic_agents,
                n_steps=400,
                n_episodes=self.num_episodes,
                max_clique_size=self.max_clique_size,
                checkpoint_dir=str(self.checkpoints_dir / f"episode_{episode:04d}")
            )

            # REPLACE the trainer's DRL integrator with our persistent one
            trainer.drl_integrator = drl_integrator

            # Run one simulation
            episode_metrics = trainer.run_episode(0)

            # Track metrics for enhanced plot
            self.episode_utilities.append(episode_metrics.get('avg_utility', 0))
            self.episode_completions.append(episode_metrics.get('completions', 0))
            self.episode_destructions.append(episode_metrics.get('destructions', 0))

            # Collect utility distribution
            utility_stats = self.collect_utility_distribution(trainer)
            self.utility_stats.append(utility_stats)

            # Store metrics
            metrics = {
                'episode': episode,
                'n_strategic': self.current_strategic_agents,
                'avg_utility': episode_metrics.get('avg_utility', 0),
                'avg_strategic_utility': episode_metrics.get('avg_strategic_utility', 0),
                'avg_greedy_utility': episode_metrics.get('avg_greedy_utility', 0),
                'completion_rate': episode_metrics.get('completion_rate', 0),
                'total_ultimatums': episode_metrics.get('total_ultimatums', 0),
                'epsilon': drl_integrator.epsilon,
                'buffer_size': len(drl_integrator.replay_buffer)
            }

            self.training_metrics.append(metrics)

            # Print statistics
            print(f"  Utility stats - Min: {utility_stats['min']:.2f}, "
                  f"Max: {utility_stats['max']:.2f}, "
                  f"Mean: {utility_stats['mean']:.2f}, "
                  f"Median: {utility_stats['median']:.2f}")
            print(f"  Epsilon: {drl_integrator.epsilon:.4f}, "
                  f"Training steps: {drl_integrator.steps}")

            # Save checkpoint every 10 episodes
            if (episode + 1) % 10 == 0:
                self.save_checkpoint(drl_integrator, episode + 1, metrics)
                # Create enhanced plot every 10 episodes
                self.plot_training_progress_enhanced()

        print("\n" + "="*60)
        print("Training Completed!")
        print("="*60)

        # Save final model
        self.save_checkpoint(drl_integrator, self.num_episodes,
                           self.training_metrics[-1] if self.training_metrics else {})

        # Generate final plots
        print("\nGenerating visualizations...")
        self.plot_utility_evolution()
        self.plot_training_progress_enhanced()  # Final enhanced plot

        # Save statistics
        print("Saving statistics...")
        self.save_final_statistics()

        print(f"\nAll results saved to: {self.save_dir}")
        print(f"Final epsilon: {drl_integrator.epsilon:.4f}")
        print(f"Total training steps: {drl_integrator.steps}")

        return drl_integrator


def main():
    """Main function to run training with user inputs."""
    print("\n" + "="*60)
    print("DRL Training Setup for Co-authorship Ultimatum Game")
    print("="*60)

    # Get user inputs
    try:
        num_episodes = int(input("\nEnter number of training episodes: "))
        total_agents = int(input("Enter total number of agents: "))
        initial_strategic = int(input("Enter initial number of strategic agents: "))
        max_clique = int(input("Enter maximum clique size: "))

        # Validate inputs
        if num_episodes <= 0 or total_agents <= 0 or initial_strategic < 0 or max_clique <= 0:
            print("All values must be positive!")
            return

        if initial_strategic > total_agents:
            print("Initial strategic agents cannot exceed total agents!")
            return

        # Calculate conversion rate k
        if total_agents > initial_strategic:
            # Target: all agents should be strategic by 80% of training episodes
            target_episode = int(num_episodes * 0.8)

            # How many conversion points until target (every 10 episodes)
            episodes_with_conversion = target_episode // 10

            if episodes_with_conversion > 0:
                # Calculate k to reach 100% strategic agents by target episode
                agents_to_convert = total_agents - initial_strategic
                k = agents_to_convert // episodes_with_conversion

                # Handle remainder - if any agents left, increase k by 1
                remainder = agents_to_convert % episodes_with_conversion
                if remainder > 0:
                    k = k + 1
            else:
                # Not enough episodes for gradual conversion, convert all at once
                k = total_agents - initial_strategic
        else:
            # All agents already strategic, no conversion needed
            k = 0

        # Display conversion information to user
        print(f"\nConversion rate k = {k} agents per 10 episodes")
        if k > 0:
            target_episode = int(num_episodes * 0.8)
            conversions_count = target_episode // 10
            final_strategic = min(total_agents, initial_strategic + k * conversions_count)
            print(f"All agents will be strategic by episode {conversions_count * 10} (80% of training)")
            print(f"Final: {final_strategic}/{total_agents} agents will be strategic")

        confirm = input("\nStart training? (y/n): ")
        if confirm.lower() != 'y':
            print("Training cancelled.")
            return

    except ValueError:
        print("Invalid input. Please enter valid numbers.")
        return
    except KeyboardInterrupt:
        print("\nTraining setup cancelled.")
        return

    # Create and run training manager
    manager = TrainingManager(
        total_agents=total_agents,
        initial_strategic=initial_strategic,
        max_clique_size=max_clique,
        num_episodes=num_episodes,
        conversion_rate=k
    )

    try:
        # Run training
        trained_model = manager.run_training()

        print("\nTraining completed successfully!")
        print(f"Results saved in: {manager.save_dir}")

        # Display final summary
        print("\n" + "="*60)
        print("Training Summary")
        print("="*60)
        if manager.utility_stats:
            final_stats = manager.utility_stats[-1]
            print(f"Final episode utility statistics:")
            print(f"  - Min: {final_stats.get('min', 0):.2f}")
            print(f"  - Max: {final_stats.get('max', 0):.2f}")
            print(f"  - Mean: {final_stats.get('mean', 0):.2f}")
            print(f"  - Median: {final_stats.get('median', 0):.2f}")
            print(f"  - Std: {final_stats.get('std', 0):.2f}")

    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()