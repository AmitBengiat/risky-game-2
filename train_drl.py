# library imports
import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import torch

# Add project directory to path if needed
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# project imports
from simulator import Simulator
from population import Population
from agent_drl import DRLUltimatumAgent, DRLTrainer
from integration_drl import DRLSimulationIntegrator, StrategicAgent


class DRLTrainingPipeline:
    """
    Complete training pipeline for DRL-based strategic agents.
    """

    def __init__(self, base_config: dict = None):
        """
        Initialize training pipeline.

        Args:
            base_config: Base configuration for simulations
        """
        self.base_config = base_config or {
            'n_agents': 100,
            'n_steps': 150,
            'papers_per_round_min': 0,
            'papers_per_round_max': 10,
            'lambda_friendship': 3.0,
            'lambda_clique': 3.0,
            'max_clique_size': 15,
            'exploration_mean': 0.05,
            'exploration_std': 0.02,
            'rate_per_agent': 0.01
        }

        # DRL configuration
        self.drl_config = {
            'paper_features_dim': 12,
            'agent_features_dim': 8,
            'network_features_dim': 4,
            'learning_rate': 1e-4,
            'gamma_rl': 0.99,
            'epsilon_start': 1.0,
            'epsilon_end': 0.01,
            'epsilon_decay': 0.995,
            'buffer_capacity': 100000,
            'batch_size': 64,
            'target_update_freq': 100
        }

        # Create results directory
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir = f"drl_results_{self.timestamp}"
        os.makedirs(self.results_dir, exist_ok=True)

    def run_training(self,
                     n_training_episodes: int = 100,
                     n_eval_episodes: int = 10,
                     strategic_fraction: float = 0.5,
                     save_interval: int = 10):
        """
        Run complete training pipeline.

        Args:
            n_training_episodes: Number of training episodes
            n_eval_episodes: Number of evaluation episodes
            strategic_fraction: Fraction of strategic agents
            save_interval: Save model every N episodes

        Returns:
            Training and evaluation results
        """
        print("=" * 60)
        print("DRL TRAINING PIPELINE")
        print("=" * 60)
        print(f"\nConfiguration:")
        print(f"  Training episodes: {n_training_episodes}")
        print(f"  Evaluation episodes: {n_eval_episodes}")
        print(f"  Strategic fraction: {strategic_fraction:.1%}")
        print(f"  Results directory: {self.results_dir}")
        print("=" * 60)

        # Initialize integrator
        integrator = DRLSimulationIntegrator(
            n_agents=self.base_config['n_agents'],
            n_strategic_agents=int(self.base_config['n_agents'] * strategic_fraction),
            drl_config=self.drl_config
        )

        # Training phase
        print("\n--- TRAINING PHASE ---")
        training_results = self._train_agents(
            integrator,
            n_training_episodes,
            save_interval,
            strategic_fraction
        )

        # Evaluation phase
        print("\n--- EVALUATION PHASE ---")
        evaluation_results = self._evaluate_agents(
            integrator,
            n_eval_episodes,
            strategic_fraction
        )

        # Analysis phase
        print("\n--- ANALYSIS PHASE ---")
        analysis_results = self._analyze_learned_behavior(integrator)

        # Save all results
        self._save_results(training_results, evaluation_results, analysis_results)

        # Generate plots
        self._generate_plots(training_results, evaluation_results, analysis_results)

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)

        return {
            'training': training_results,
            'evaluation': evaluation_results,
            'analysis': analysis_results
        }

    def _train_agents(self,
                      integrator: DRLSimulationIntegrator,
                      n_episodes: int,
                      save_interval: int,
                      strategic_fraction: float) -> dict:
        """
        Train DRL agents.

        Args:
            integrator: DRL simulation integrator
            n_episodes: Number of training episodes
            save_interval: Model save frequency
            strategic_fraction: Fraction of strategic agents

        Returns:
            Training statistics
        """
        training_stats = {
            'episode_rewards': [],
            'completion_rates': [],
            'ultimatum_rates': [],
            'epsilon_values': [],
            'losses': [],
            'mean_utility': [],
            'std_utility': [],
        }

        all_sim_results = []

        for episode in range(n_episodes):
            print(f"\nEpisode {episode + 1}/{n_episodes}")

            # Create new simulator for this episode
            sim = Simulator(**self.base_config)

            # Create mixed population
            integrator.create_mixed_population(sim.population, strategic_fraction)

            # Make DRL accessible inside Paper via population
            sim.population.drl_agent = integrator.drl_agent
            sim.population.drl_training = True

            # Run episode
            episode_reward = 0
            ultimatum_count = 0

            for step in range(sim.n_steps):
                # Progress simulation
                sim.current_step = step
                step_results = sim._run_single_step()

                # Process decisions and collect experiences
                # Process decisions and collect experiences
                paper_results = step_results.get('paper_results', {})  # dict: paper_id -> result

                for paper_id, paper_result in paper_results.items():
                    if not isinstance(paper_result, dict):
                        continue

                    # NEW: train from DRL transitions produced inside Paper
                    for d in paper_result.get("drl_decisions", []):
                        # store transition
                        integrator.drl_agent.store_experience(
                            d["state"],
                            d["decision_type"],
                            d["action"],
                            float(d["reward"]),
                            d["next_state"],
                            bool(d["done"])
                        )

                        # count actual raised ultimatums
                        if d["decision_type"] == "raise" and d["action"] == 1:
                            ultimatum_count += 1

                        # Check for completed papers this step and give rewards
                        if 'completed_papers_ids' in step_results:
                            for paper_id in step_results['completed_papers_ids']:
                                paper = sim.population.completed_papers[-1]  # או מצא לפי paper_id
                                author_list = paper.get_author_list()

                                for agent_id in author_list:
                                    agent = sim.population.get_by_id(agent_id)

                                    # רק לסוכנים אסטרטגיים
                                    if isinstance(agent, StrategicAgent):
                                        # חלץ state
                                        state = integrator.drl_agent.extract_state_features(
                                            agent, paper, sim.population,
                                            sim.population.network, author_list
                                        )

                                        # חשב reward על השלמה מוצלחת
                                        position = author_list.index(agent_id)
                                        utilities = agent.utilities_by_paper[paper.paper_id]
                                        paper_utility = utilities['finish'] * utilities['positions'][position]

                                        # Apply time discounting
                                        time_elapsed = paper.current_week
                                        discounted_reward = paper_utility / ((1 + 0.05) ** time_elapsed)

                                        # Store experience של השלמה מוצלחת
                                        integrator.drl_agent.store_experience(
                                            state,
                                            'complete',  # או 'raise' עם action=0 (לא להרים אולטימטום)
                                            0,  # action: 0 = לא עשה אולטימטום
                                            discounted_reward,  # reward חיובי!
                                            state,  # next_state (אפשר לשפר)
                                            True  # done - המאמר הסתיים
                                        )

                                        # עדכן את episode_reward
                                        episode_reward += discounted_reward


                # Train DRL agent periodically
                if len(integrator.drl_agent.replay_buffer) >= integrator.drl_agent.batch_size:
                    integrator.drl_agent.train_step()

                    # Track loss
                    if integrator.drl_agent.training_losses:
                        training_stats['losses'].append(
                            integrator.drl_agent.training_losses[-1]
                        )

            # --- NEW: Utility distribution stats for strategic agents ---
            strategic_utilities = [
                a.total_utility for a in sim.population.agents
                if isinstance(a, StrategicAgent)
            ]

            mean_utility = float(np.mean(strategic_utilities)) if strategic_utilities else 0.0
            std_utility = float(np.std(strategic_utilities)) if strategic_utilities else 0.0


            # Calculate episode statistics
            completion_rate = len(sim.population.completed_papers) / max(1,
                                                                         len(sim.population.completed_papers) + len(
                                                                             sim.population.terminated_papers))

            # Calculate total reward for strategic agents
            for agent in sim.population.agents:
                if isinstance(agent, StrategicAgent):
                    episode_reward += agent.total_utility

            # Store statistics
            training_stats['episode_rewards'].append(episode_reward)
            training_stats['completion_rates'].append(completion_rate)
            total_finished = len(sim.population.completed_papers) + len(sim.population.terminated_papers)
            training_stats['ultimatum_rates'].append(ultimatum_count / max(1, total_finished))
            training_stats['epsilon_values'].append(integrator.drl_agent.epsilon)
            training_stats['mean_utility'].append(mean_utility)
            training_stats['std_utility'].append(std_utility)


            # Update exploration rate
            integrator.drl_agent.update_epsilon()

            # Print progress
            print(f"  Reward: {episode_reward:.2f}")
            print(f"  Completion rate: {completion_rate:.2%}")
            print(f"  Ultimatums: {ultimatum_count}")
            print(f"  Epsilon: {integrator.drl_agent.epsilon:.4f}")

            # Save model periodically
            if (episode + 1) % save_interval == 0:
                model_path = os.path.join(
                    self.results_dir,
                    f"model_episode_{episode + 1}.pth"
                )
                integrator.drl_agent.save_model(model_path)
                print(f"  Model saved to {model_path}")

            all_sim_results.append(sim._compile_results())

        aggregated = self._aggregate_multi_run_results_like_main(all_sim_results)

        out_path = os.path.join(
            self.results_dir,
            f"drl_multi_sim_{len(all_sim_results)}_{self.timestamp}.json"
        )

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self._convert_for_json(aggregated), f, indent=2)

        print(f"Aggregated simulation JSON saved to: {out_path}")

        return training_stats

    def _evaluate_agents(self,
                         integrator: DRLSimulationIntegrator,
                         n_episodes: int,
                         strategic_fraction: float) -> dict:
        """
        Evaluate trained agents.

        Args:
            integrator: DRL simulation integrator
            n_episodes: Number of evaluation episodes
            strategic_fraction: Fraction of strategic agents

        Returns:
            Evaluation statistics
        """
        print("\nEvaluating trained agents...")

        # Set to evaluation mode (no exploration)
        original_epsilon = integrator.drl_agent.epsilon
        integrator.drl_agent.epsilon = 0.0

        results = {
            'strategic': {
                'utilities': [],
                'papers_completed': [],
                'ultimatums_raised': [],
                'papers_destroyed': []
            },
            'greedy': {
                'utilities': [],
                'papers_completed': [],
                'ultimatums_raised': [],
                'papers_destroyed': []
            }
        }

        for episode in range(n_episodes):
            print(f"  Evaluation episode {episode + 1}/{n_episodes}")

            # Create new simulator
            sim = Simulator(**self.base_config)

            # Create mixed population
            integrator.create_mixed_population(sim.population, strategic_fraction)

            # Make DRL accessible inside Paper via population
            sim.population.drl_agent = integrator.drl_agent
            sim.population.drl_training = False  # training mode

            # Run simulation
            sim_results = sim.run(progress_interval=0)

            # Collect statistics for each agent type
            for agent in sim.population.agents:
                if isinstance(agent, StrategicAgent):
                    agent_type = 'strategic'
                else:
                    agent_type = 'greedy'

                results[agent_type]['utilities'].append(agent.total_utility)

                # Count completed papers
                n_completed = 0
                for paper in sim.population.completed_papers:
                    if agent.get_id() in paper.author_ids:
                        n_completed += 1
                results[agent_type]['papers_completed'].append(n_completed)

                # Count ultimatums and destroyed papers
                if isinstance(agent, StrategicAgent):
                    results[agent_type]['ultimatums_raised'].append(agent.n_ultimatums_raised)
                    results[agent_type]['papers_destroyed'].append(agent.n_papers_destroyed)
                else:
                    # For greedy agents, we'd need to track these separately
                    results[agent_type]['ultimatums_raised'].append(0)
                    results[agent_type]['papers_destroyed'].append(0)

        # Restore original epsilon
        integrator.drl_agent.epsilon = original_epsilon

        # Calculate summary statistics
        summary = {}
        for agent_type in ['strategic', 'greedy']:
            summary[agent_type] = {
                'mean_utility': np.mean(results[agent_type]['utilities']),
                'std_utility': np.std(results[agent_type]['utilities']),
                'mean_papers_completed': np.mean(results[agent_type]['papers_completed']),
                'mean_ultimatums': np.mean(results[agent_type]['ultimatums_raised']),
                'mean_destroyed': np.mean(results[agent_type]['papers_destroyed'])
            }

        # Calculate improvement
        improvement = {
            'utility_gain': (summary['strategic']['mean_utility'] -
                             summary['greedy']['mean_utility']) /
                            max(1, summary['greedy']['mean_utility']),
            'destruction_reduction': (summary['greedy']['mean_destroyed'] -
                                      summary['strategic']['mean_destroyed']) /
                                     max(1, summary['greedy']['mean_destroyed'])
        }

        print(f"\n  Strategic agents:")
        print(f"    Mean utility: {summary['strategic']['mean_utility']:.2f}")
        print(f"    Papers completed: {summary['strategic']['mean_papers_completed']:.2f}")
        print(f"    Papers destroyed: {summary['strategic']['mean_destroyed']:.2f}")

        print(f"\n  Greedy agents:")
        print(f"    Mean utility: {summary['greedy']['mean_utility']:.2f}")
        print(f"    Papers completed: {summary['greedy']['mean_papers_completed']:.2f}")
        print(f"    Papers destroyed: {summary['greedy']['mean_destroyed']:.2f}")

        print(f"\n  Improvement:")
        print(f"    Utility gain: {improvement['utility_gain']:.1%}")

        return {
            'results': results,
            'summary': summary,
            'improvement': improvement
        }

    def _analyze_learned_behavior(self,
                                  integrator: DRLSimulationIntegrator) -> dict:
        """
        Analyze learned behavior patterns.

        Args:
            integrator: DRL simulation integrator

        Returns:
            Analysis results
        """
        print("\nAnalyzing learned behavior...")

        analysis = {
            'position_effects': {},
            'timing_effects': {},
            'network_effects': {},
            'contribution_effects': {}
        }

        # Set to evaluation mode
        integrator.drl_agent.epsilon = 0.0

        # Test position effects
        print("  Testing position effects...")
        for position in range(5):
            states = []
            actions = []

            for _ in range(20):
                state = self._create_test_state(
                    position=position,
                    clique_size=5,
                    progress=np.random.uniform(0.2, 0.8)
                )
                action = integrator.drl_agent.select_action(state, 'raise', training=False)
                states.append(state)
                actions.append(action)

            analysis['position_effects'][position] = {
                'raise_probability': np.mean(actions),
                'n_samples': len(actions)
            }

        # Test timing effects
        print("  Testing timing effects...")
        for progress in [0.2, 0.5, 0.8]:
            states = []
            actions = []

            for _ in range(20):
                state = self._create_test_state(
                    position=np.random.randint(1, 4),
                    progress=progress
                )
                action = integrator.drl_agent.select_action(state, 'raise', training=False)
                states.append(state)
                actions.append(action)

            analysis['timing_effects'][f"progress_{progress:.1f}"] = {
                'raise_probability': np.mean(actions),
                'n_samples': len(actions)
            }

        # Test network effects
        print("  Testing network effects...")
        for density in [0.1, 0.5, 0.9]:
            states = []
            actions = []

            for _ in range(20):
                state = self._create_test_state(
                    network_density=density,
                    position=np.random.randint(1, 4)
                )
                action = integrator.drl_agent.select_action(state, 'raise', training=False)
                states.append(state)
                actions.append(action)

            analysis['network_effects'][f"density_{density:.1f}"] = {
                'raise_probability': np.mean(actions),
                'n_samples': len(actions)
            }

        return analysis

    def _process_ultimatum_for_training(self,
                                        integrator: DRLSimulationIntegrator,
                                        sim: Simulator,
                                        ultimatum_data: dict):
        """
        Process ultimatum event for DRL training.

        Args:
            integrator: DRL simulation integrator
            sim: Simulator instance
            ultimatum_data: Ultimatum event data
        """
        agent_id = ultimatum_data['agent_id']
        agent = sim.population.get_by_id(agent_id)

        # Only process if strategic agent
        if not isinstance(agent, StrategicAgent):
            return

        # Extract paper
        paper_id = ultimatum_data.get('paper_id')
        paper = sim.population.active_papers.get(paper_id)

        if not paper:
            return

        # Extract state
        author_list = paper.get_author_list()
        state = integrator.drl_agent.extract_state_features(
            agent, paper, sim.population, sim.population.network, author_list
        )

        # Determine reward based on outcome
        outcome = ultimatum_data['outcome']
        if outcome == 'accepted':
            reward = 10.0
        elif outcome == 'withdrawn':
            reward = -5.0
        elif outcome == 'terminated':
            reward = -50.0
        else:
            reward = 0.0

        # Store experience
        done = (outcome == 'terminated')
        integrator.drl_agent.store_experience(
            state, 'raise', 1, reward, state, done
        )

    def _create_test_state(self,
                           position: int = 2,
                           clique_size: int = 4,
                           progress: float = 0.5,
                           network_density: float = 0.5,
                           contribution_share: float = 0.25) -> np.ndarray:
        """
        Create test state for analysis.

        Args:
            position: Author position
            clique_size: Size of collaboration
            progress: Paper progress
            network_density: Network density
            contribution_share: Contribution share

        Returns:
            State vector
        """
        # Paper features (12 dims)
        paper_features = [
            clique_size,
            clique_size / 15,
            contribution_share,
            0.2,  # gini
            position,
            position / clique_size,
            1.0 if position == 0 else 0.0,
            1.0 if position == clique_size - 1 else 0.0,
            0.5,  # utility
            progress,
            1.0 - progress,
            0.1  # myopic gain
        ]

        # Agent features (8 dims)
        agent_features = [0.3, 2, 0, 0, 0, 0, 0, 0]

        # Network features (4 dims)
        network_features = [10, 5.0, network_density, 0.1]

        state = np.concatenate([paper_features, agent_features, network_features])
        return state.astype(np.float32)

    def _convert_for_json(self, obj):
        # Converts numpy types to native Python types so json.dump won't crash
        import numpy as np

        if obj is None:
            return None

        # numpy scalar -> python scalar
        if isinstance(obj, np.generic):
            return obj.item()

        # numpy array -> list
        if isinstance(obj, np.ndarray):
            return obj.tolist()

        if isinstance(obj, dict):
            return {str(k): self._convert_for_json(v) for k, v in obj.items()}

        if isinstance(obj, (list, tuple)):
            return [self._convert_for_json(x) for x in obj]

        return obj

    def _save_results(self,
                      training_results: dict,
                      evaluation_results: dict,
                      analysis_results: dict):
        """
        Save all results to files.

        Args:
            training_results: Training statistics
            evaluation_results: Evaluation statistics
            analysis_results: Analysis results
        """
        # Save training results
        with open(os.path.join(self.results_dir, 'training_results.json'), 'w') as f:
            json.dump(training_results, f, indent=2)

        # Save evaluation results
        with open(os.path.join(self.results_dir, 'evaluation_results.json'), 'w') as f:
            json.dump(evaluation_results, f, indent=2)

        # Save analysis results
        with open(os.path.join(self.results_dir, 'analysis_results.json'), 'w') as f:
            json.dump(analysis_results, f, indent=2)

        print(f"\nResults saved to {self.results_dir}/")

    def _generate_plots(self,
                        training_results: dict,
                        evaluation_results: dict,
                        analysis_results: dict):
        """
        Generate visualization plots.

        Args:
            training_results: Training statistics
            evaluation_results: Evaluation statistics
            analysis_results: Analysis results
        """
        print("\nGenerating plots...")

        # Training curves
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Episode rewards
        axes[0, 0].plot(training_results['episode_rewards'])
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        axes[0, 0].set_title('Training Rewards')
        axes[0, 0].grid(True)

        # Completion rates
        axes[0, 1].plot(training_results['completion_rates'])
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Completion Rate')
        axes[0, 1].set_title('Paper Completion Rates')
        axes[0, 1].grid(True)

        # Epsilon decay
        axes[1, 0].plot(training_results['epsilon_values'])
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Epsilon')
        axes[1, 0].set_title('Exploration Rate Decay')
        axes[1, 0].grid(True)

        # Training loss
        if training_results['losses']:
            axes[1, 1].plot(training_results['losses'])
            axes[1, 1].set_xlabel('Training Step')
            axes[1, 1].set_ylabel('Loss')
            axes[1, 1].set_title('Training Loss')
            axes[1, 1].grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'training_curves.png'))
        plt.close()

        # Comparison plot
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))

        if 'summary' in evaluation_results:
            metrics = ['mean_utility', 'mean_papers_completed', 'mean_destroyed']
            strategic_values = [evaluation_results['summary']['strategic'][m] for m in metrics]
            greedy_values = [evaluation_results['summary']['greedy'][m] for m in metrics]

            x = np.arange(len(metrics))
            width = 0.35

            ax.bar(x - width / 2, strategic_values, width, label='Strategic', color='blue')
            ax.bar(x + width / 2, greedy_values, width, label='Greedy', color='orange')

            ax.set_xlabel('Metrics')
            ax.set_ylabel('Values')
            ax.set_title('Strategic vs Greedy Agents Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels(['Utility', 'Papers\nCompleted', 'Papers\nDestroyed'])
            ax.legend()
            ax.grid(True, axis='y')

            plt.tight_layout()
            plt.savefig(os.path.join(self.results_dir, 'agent_comparison.png'))
            plt.close()

        print(f"  Plots saved to {self.results_dir}/")

    def _aggregate_multi_run_results_like_main(self, sim_results):
        import numpy as np

        if not sim_results:
            raise ValueError("No simulation results to aggregate")

        k = len(sim_results)

        base_config = dict(sim_results[0].get("config", {}))
        base_config["n_runs"] = k

        summary_keys = sim_results[0]["summary"].keys()
        summary_avg = {}
        for key in summary_keys:
            values = [r["summary"][key] for r in sim_results]
            summary_avg[key] = float(np.mean(values)) if isinstance(values[0], (int, float, np.number)) else values[0]

        ult_keys = sim_results[0]["ultimatum_stats"].keys()
        ult_avg = {}
        for key in ult_keys:
            values = [r["ultimatum_stats"][key] for r in sim_results]
            ult_avg[key] = float(np.mean(values)) if isinstance(values[0], (int, float, np.number)) else values[0]

        return {
            "config": base_config,
            "summary": summary_avg,
            "history": sim_results[0]["history"],
            "papers": sim_results[0]["papers"],
            "ultimatum_stats": ult_avg,
        }


if __name__ == "__main__":
    # Run training pipeline
    pipeline = DRLTrainingPipeline()

    # You can adjust these parameters
    results = pipeline.run_training(
        n_training_episodes=250,  # Reduce for testing
        n_eval_episodes=1,
        strategic_fraction=0.9,
        save_interval=10
    )

    print("\nTraining pipeline completed successfully!")
    print(f"Results saved in: {pipeline.results_dir}")