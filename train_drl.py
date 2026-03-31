# library imports
import torch
import numpy as np
import json
import os
from datetime import datetime
import matplotlib.pyplot as plt
from typing import Dict, List

# project imports
from simulator import Simulator
from population import Population
from agent_drl import DRLIntegrator, StrategicAgent
from agent import Agent


def clean_for_json(obj):
    """Deep clean object for JSON serialization."""
    import numpy as np

    if obj is None:
        return None
    elif isinstance(obj, (bool, str)):
        return obj
    elif isinstance(obj, (int, float)):
        return obj
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return clean_for_json(obj.tolist())
    elif isinstance(obj, dict):
        return {str(k): clean_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [clean_for_json(item) for item in obj]
    elif hasattr(obj, '__dict__'):
        return clean_for_json(obj.__dict__)
    else:
        return str(obj)


class DRLTrainer:
    """
    Training loop for DRL agents - works exactly like original simulator
    but with option to add strategic learning agents.
    """

    def __init__(self,
                 # Agent parameters - same defaults as original multi-simulation
                 n_agents: int = 200,
                 n_strategic: int = 190,  # 0 by default = all greedy like original

                 # Simulation parameters - exactly like original
                 n_steps: int = 1565,  # Same as original
                 papers_per_round_min: int = 0,  # Same as original
                 papers_per_round_max: int = 100,  # Same as original

                 # Network parameters - same as original
                 lambda_friendship: float = 3.0,
                 lambda_clique: float = 3.0,
                 max_clique_size: int = 13,  # 5 for multi, 15 for single
                 exploration_mean: float = 0.05,  # Same as original
                 exploration_std: float = 0.02,  # Same as original
                 rate_per_agent: float = 0.001,  # Same as original

                 # Training parameters
                 n_episodes: int = 75,  # 1 = just run once like original
                 save_interval: int = 50,
                 checkpoint_dir: str = "./checkpoints"):

        # Store all parameters
        self.n_agents = n_agents
        self.n_strategic = n_strategic
        self.n_steps = n_steps
        self.papers_per_round_min = papers_per_round_min
        self.papers_per_round_max = papers_per_round_max
        self.lambda_friendship = lambda_friendship
        self.lambda_clique = lambda_clique
        self.max_clique_size = max_clique_size
        self.exploration_mean = exploration_mean
        self.exploration_std = exploration_std
        self.rate_per_agent = rate_per_agent
        self.n_episodes = n_episodes
        self.save_interval = save_interval
        self.checkpoint_dir = checkpoint_dir

        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Initialize DRL integrator only if we have strategic agents
        self.drl_integrator = None
        if n_strategic > 0:
            self.drl_integrator = DRLIntegrator(
                training_mode=(n_episodes > 1),  # Training mode only if multiple episodes
                learning_rate=1e-4,
                gamma=0.99,
                epsilon_start=1.0 if n_episodes > 1 else 0.1,  # Low epsilon if single run
                epsilon_end=0.01,
                epsilon_decay=0.9825,
                buffer_size=10000,
                batch_size=32
            )

        # Track metrics
        self.episode_utilities = []
        self.episode_completions = []
        self.episode_destructions = []

    def create_population(self):
        """Create population exactly like the original simulator."""
        from network import Network

        # Create network - exactly like original
        network = Network(self.n_agents)
        network.initialize_friendship_network(lambda_degree=self.lambda_friendship)

        # Create agents
        agents = []

        # Select which agents will be strategic
        if self.n_strategic > 0:
            strategic_ids = set(np.random.choice(
                range(1, self.n_agents + 1),
                size=self.n_strategic,
                replace=False
            ))
        else:
            strategic_ids = set()  # Empty set = all greedy

        for agent_id in range(1, self.n_agents + 1):
            if agent_id in strategic_ids and self.drl_integrator is not None:
                # Strategic agent
                agent = StrategicAgent.create_strategic_agent(
                    id=agent_id,
                    agent_count=self.n_agents,
                    exploration_rate_mean=self.exploration_mean,
                    exploration_rate_std=self.exploration_std
                )
            else:
                # Regular greedy agent - exactly like original
                agent = Agent.random(
                    id=agent_id,
                    agent_count=self.n_agents,
                    exploration_rate_mean=self.exploration_mean,
                    exploration_rate_std=self.exploration_std
                )
            agents.append(agent)

        # Create population
        population = Population(agents, network)

        # Form initial papers - exactly like original
        initial_papers = population.form_new_cliques(
            lambda_k=self.lambda_clique,
            max_clique_size=self.max_clique_size,
            min_papers_per_round=1,
            max_papers_per_round=min(3, self.n_agents // 10)  # Reasonable initial amount
        )

        print(f"  Created population with {self.n_agents} agents "
              f"({self.n_strategic} strategic, {self.n_agents - self.n_strategic} greedy)")
        print(f"  Initial papers formed: {len(initial_papers)}")

        return population

    def run_episode(self, episode_num: int):
        """Run a single episode - exactly like original simulator.run()."""
        print(f"\n{'=' * 60}")
        print(f"Episode {episode_num + 1}/{self.n_episodes}")
        print(f"{'=' * 60}")

        # Create fresh population
        population = self.create_population()

        # Track metrics
        episode_metrics = {
            'completions': 0,
            'destructions': 0,
            'total_ultimatums': 0,
            'accepted_ultimatums': 0,
            'withdrawn_ultimatums': 0,
            'network_stats': {},
            'ultimatum_stats': {}
        }

        # Run simulation steps - EXACTLY like original simulator
        for step in range(self.n_steps):

            # Step 1: Advance all active papers
            paper_results = population.step_all_papers(drl_integrator=self.drl_integrator)

            # Process results
            for paper_id, result in paper_results.items():
                # Track ultimatums
                if 'ultimatum' in result and result['ultimatum']:
                    episode_metrics['total_ultimatums'] += 1
                    ultimatum = result['ultimatum']

                    if ultimatum['outcome'] == 'accepted':
                        episode_metrics['accepted_ultimatums'] += 1
                    elif ultimatum['outcome'] == 'withdrawn':
                        episode_metrics['withdrawn_ultimatums'] += 1

                    # If DRL is active, let strategic agents learn
                    if self.drl_integrator and self.n_episodes > 1:
                        agent_id = ultimatum['agent_id']
                        agent = population.get_by_id(agent_id)
                        if hasattr(agent, 'is_strategic') and agent.is_strategic:
                            paper = population.active_papers.get(paper_id)
                            if paper:
                                self.drl_integrator.process_outcome(
                                    agent=agent,
                                    paper=paper,
                                    population=population,
                                    decision_type='raise',
                                    action=1,
                                    outcome=ultimatum
                                )

                # Track completions/terminations
                if result.get('status') == 'completed':
                    episode_metrics['completions'] += 1
                elif result.get('status') == 'terminated':
                    episode_metrics['destructions'] += 1

            # Step 2: Form new papers - EXACTLY like original
            n_idle = sum(1 for agent in population.agents if agent.is_idle())
            n_available = sum(1 for agent in population.agents if agent.can_join_new_paper())

            # Only form new papers if we have idle agents to seed them
            if n_available >= 2 and n_idle >= 1:
                new_paper_ids = population.form_new_cliques(
                    lambda_k=self.lambda_clique,
                    max_clique_size=self.max_clique_size,
                    min_papers_per_round=self.papers_per_round_min,
                    max_papers_per_round=self.papers_per_round_max
                )

            # Print progress - exactly like original
            if step % 10 == 0:
                print(f"Step {step}/{self.n_steps} - "
                      f"Active papers: {len(population.active_papers)}, "
                      f"Completed: {episode_metrics['completions']}, "
                      f"Terminated: {episode_metrics['destructions']}")

        # Calculate final statistics - exactly like original
        print(f"\nSimulation complete. Calculating final statistics...")

        # Agent utilities
        all_utilities = [agent.total_utility for agent in population.agents]
        strategic_utils = []
        greedy_utils = []

        for agent in population.agents:
            if hasattr(agent, 'is_strategic') and agent.is_strategic:
                strategic_utils.append(agent.total_utility)
            else:
                greedy_utils.append(agent.total_utility)

        # Compile metrics
        episode_metrics['avg_utility'] = float(np.mean(all_utilities))
        episode_metrics['avg_strategic_utility'] = float(np.mean(strategic_utils)) if strategic_utils else 0
        episode_metrics['avg_greedy_utility'] = float(np.mean(greedy_utils)) if greedy_utils else 0

        total_papers = episode_metrics['completions'] + episode_metrics['destructions']
        episode_metrics['completion_rate'] = float(
            episode_metrics['completions'] / max(1, total_papers)
        )

        # Network stats
        episode_metrics['network_stats'] = population.network.get_network_stats()

        # Ultimatum stats
        episode_metrics['ultimatum_stats'] = {
            'total_ultimatums': episode_metrics['total_ultimatums'],
            'accepted': episode_metrics['accepted_ultimatums'],
            'withdrawn': episode_metrics['withdrawn_ultimatums'],
            'terminated': episode_metrics['destructions'],
            'acceptance_rate': float(episode_metrics['accepted_ultimatums'] /
                                     max(1, episode_metrics['total_ultimatums'])),
            'termination_rate': float(episode_metrics['destructions'] /
                                      max(1, episode_metrics['total_ultimatums']))
        }

        # Save results
        self.save_results_json(episode_num, population, episode_metrics)

        # Save checkpoint if needed
        if (episode_num + 1) % self.save_interval == 0:
            if self.drl_integrator:
                self.save_checkpoint(episode_num)
            self.plot_training_progress(episode_num)

        # Update tracking
        self.episode_utilities.append(episode_metrics['avg_utility'])
        self.episode_completions.append(episode_metrics['completions'])
        self.episode_destructions.append(episode_metrics['destructions'])

        # Print summary - exactly like original
        self._print_episode_summary(episode_metrics)

        if self.drl_integrator and self.n_episodes > 1:
            print(f"\n  Episode {episode_num + 1} completed.")
            if episode_num < self.n_episodes - 1:  # לא באפיזוד האחרון
                self.drl_integrator.decay_epsilon()

        return episode_metrics

    def save_results_json(self, episode: int, population, metrics):
        """Save results in original format."""
        results = {
            'config': {
                'n_agents': self.n_agents,
                'n_strategic_agents': self.n_strategic,
                'n_steps': self.n_steps,
                'papers_per_round': f"{self.papers_per_round_min}-{self.papers_per_round_max}",
                'max_clique_size': self.max_clique_size,
                'rate_per_agent': self.rate_per_agent,
                'episode': episode + 1,
                'timestamp': datetime.now().isoformat()
            },
            'summary': {
                'total_papers_started': (len(population.completed_papers) +
                                         len(population.terminated_papers) +
                                         len(population.active_papers)),
                'papers_completed': len(population.completed_papers),
                'papers_terminated': len(population.terminated_papers),
                'papers_active': len(population.active_papers),
                'completion_rate': metrics.get('completion_rate', 0),
                'avg_final_utility': metrics.get('avg_utility', 0),
                'final_network_density': float(
                    population.network.friendship_graph.number_of_edges() /
                    (self.n_agents * (self.n_agents - 1) / 2)
                ) if self.n_agents > 1 else 0
            },
            'ultimatum_stats': metrics.get('ultimatum_stats', {}),
            'papers': self._compile_paper_results(population),
            'agent_stats': self._compile_agent_stats(population),
            'network_evolution': metrics.get('network_stats', {})
        }

        # Add DRL training info only if relevant
        if self.drl_integrator and self.n_strategic > 0:
            results['drl_training'] = {
                'epsilon': float(self.drl_integrator.epsilon),
                'replay_buffer_size': len(self.drl_integrator.replay_buffer),
                'training_steps': int(self.drl_integrator.steps)
            }

        # Clean and save
        results = clean_for_json(results)

        filename = f"simulation_results_ep{episode + 1}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(self.checkpoint_dir, filename)

        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"  Saved results to {filename}")

    def _compile_paper_results(self, population):
        """Compile paper results - same format as original."""
        paper_results = {
            'completed': [],
            'terminated': [],
            'active': []
        }

        for paper in population.completed_papers:
            result = paper.get_final_results()
            paper_results['completed'].append(clean_for_json(result))

        for paper in population.terminated_papers:
            result = paper.get_final_results()
            paper_results['terminated'].append(clean_for_json(result))

        for paper in population.active_papers.values():
            paper_results['active'].append({
                'paper_id': int(paper.paper_id),
                'current_week': int(paper.current_week),
                'duration': int(paper.duration_weeks),
                'n_authors': len(paper.author_ids)
            })

        return paper_results

    def _compile_agent_stats(self, population):
        """Compile agent statistics."""
        agent_stats = []

        for agent in population.agents:
            stats = {
                'agent_id': int(agent.get_id()),
                'is_strategic': bool(getattr(agent, 'is_strategic', False)),
                'total_utility': float(agent.total_utility),
                'papers_destroyed': int(agent.papers_destroyed),
                'chicken_attempts': int(agent.chicken_attempts),
                'network_degree': len(population.network.get_neighbors(agent.get_id())),
                'exploration_rate': float(agent.exploration_rate)
            }
            agent_stats.append(stats)

        return agent_stats

    def _print_episode_summary(self, metrics):
        """Print summary - exactly like original."""
        print("\n" + "=" * 50)
        print("SIMULATION SUMMARY")
        print("=" * 50)

        print(f"\nPapers:")
        print(f"  Completion Rate: {metrics['completion_rate']:.2%}")

        print(f"\nAgent Utilities:")
        print(f"  Average (all): {metrics['avg_utility']:.2f}")
        if self.n_strategic > 0:
            print(f"  Strategic agents avg: {metrics['avg_strategic_utility']:.2f}")
            print(f"  Greedy agents avg: {metrics['avg_greedy_utility']:.2f}")

        print(f"\nUltimatums:")
        print(f"  Total: {metrics['total_ultimatums']}")
        if metrics['total_ultimatums'] > 0:
            print(f"  Acceptance Rate: {metrics['ultimatum_stats']['acceptance_rate']:.2%}")
            print(f"  Termination Rate: {metrics['ultimatum_stats']['termination_rate']:.2%}")

        print(f"\nNetwork:")
        print(f"  Final Density: {metrics['network_stats']['network_density']:.3f}")

        if self.drl_integrator and self.n_strategic > 0:
            print(f"\nDRL Status:")
            print(f"  Current Epsilon: {self.drl_integrator.epsilon:.4f}")  # שינוי כאן
            print(f"  Replay Buffer Size: {len(self.drl_integrator.replay_buffer)}")
            print(f"  Training Steps: {self.drl_integrator.steps}")

    def train(self):
        """Run training loop."""
        if self.n_episodes == 1:
            print(f"Running single simulation with {self.n_agents} agents")
            print(f"({self.n_strategic} strategic, {self.n_agents - self.n_strategic} greedy)")
        else:
            print(f"Starting DRL training with {self.n_agents} agents")
            print(f"({self.n_strategic} strategic, {self.n_agents - self.n_strategic} greedy)")
            print(f"Running {self.n_episodes} episodes")

        best_utility = -float('inf')

        for episode in range(self.n_episodes):
            metrics = self.run_episode(episode)

            # Track best model if training
            if self.n_strategic > 0 and metrics['avg_strategic_utility'] > best_utility:
                best_utility = metrics['avg_strategic_utility']
                if self.drl_integrator:
                    self.save_checkpoint(episode, is_best=True)

        # Final save
        if self.n_episodes > 1 and self.drl_integrator:
            self.save_checkpoint(self.n_episodes - 1, is_final=True)
            self.plot_training_progress(self.n_episodes - 1)

        if self.n_episodes > 1:
            print("\nTraining completed!")
            if self.n_strategic > 0:
                print(f"Best avg strategic utility: {best_utility:.2f}")

    def save_checkpoint(self, episode: int, is_best: bool = False, is_final: bool = False):
        """Save model checkpoint."""
        if not self.drl_integrator:
            return

        if is_best:
            path = os.path.join(self.checkpoint_dir, "best_model.pt")
        elif is_final:
            path = os.path.join(self.checkpoint_dir, "final_model.pt")
        else:
            path = os.path.join(self.checkpoint_dir, f"checkpoint_ep{episode + 1}.pt")

        self.drl_integrator.save_model(path)
        print(f"  Saved checkpoint to {path}")

    def plot_training_progress(self, episode: int):
        """Plot training metrics."""
        if len(self.episode_utilities) < 2:
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        axes[0, 0].plot(self.episode_utilities)
        axes[0, 0].set_title('Average Utility per Episode')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Utility')
        axes[0, 0].grid(True)

        axes[0, 1].plot(self.episode_completions)
        axes[0, 1].set_title('Papers Completed per Episode')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].grid(True)

        axes[1, 0].plot(self.episode_destructions)
        axes[1, 0].set_title('Papers Destroyed per Episode')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].grid(True)

        completion_rate = [
            c / (c + d) if (c + d) > 0 else 0
            for c, d in zip(self.episode_completions, self.episode_destructions)
        ]
        axes[1, 1].plot(completion_rate)
        axes[1, 1].set_title('Paper Completion Rate')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Rate')
        axes[1, 1].grid(True)

        plt.suptitle(f'Training Progress - Episode {episode + 1}')
        plt.tight_layout()

        plot_path = os.path.join(self.checkpoint_dir, f'progress_ep{episode + 1}.png')
        plt.savefig(plot_path)
        plt.close()

        print(f"  Saved progress plot to {plot_path}")


def main():
    """Main script - works like original but with DRL option."""
    import argparse

    parser = argparse.ArgumentParser(description='Run simulation with optional DRL agents')

    # Agent configuration
    parser.add_argument('--n_agents', type=int, default=250,
                        help='Total number of agents (default: 200 like original multi)')
    parser.add_argument('--n_strategic', type=int, default=175,
                        help='Number of strategic DRL agents (default: 0 = all greedy like original)')

    # Simulation parameters - exactly like original
    parser.add_argument('--n_steps', type=int, default=250,
                        help='Steps per episode (default: 1565 like original)')
    parser.add_argument('--n_episodes', type=int, default=300,
                        help='Number of episodes (default: 1 = single run like original)')

    # Optional: override other parameters
    parser.add_argument('--max_clique_size', type=int, default=13,
                        help='Max clique size (default: 5 for multi, use 15 for single)')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                        help='Directory for saving results')

    args = parser.parse_args()

    # Create trainer with parameters
    trainer = DRLTrainer(
        n_agents=args.n_agents,
        n_strategic=args.n_strategic,
        n_steps=args.n_steps,
        n_episodes=args.n_episodes,
        max_clique_size=args.max_clique_size,
        checkpoint_dir=args.checkpoint_dir
    )

    # Run
    trainer.train()


if __name__ == "__main__":
    main()