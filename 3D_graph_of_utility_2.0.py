import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import json
from typing import Dict, List, Tuple
import random
import sys
from scipy.ndimage import gaussian_filter1d
import time
from datetime import datetime

sys.path.append('.')

from agent_drl import DRLIntegrator, StrategicAgent
from population import Population
from network import Network
from agent import Agent
from paper import Paper
from simulator import Simulator


class SimulationEvaluator:
    def __init__(self, checkpoint_path: str, total_agents: int = 10000, max_clique_size: int = 8):
        self.total_agents = total_agents
        self.max_clique_size = max_clique_size
        self.checkpoint_path = checkpoint_path

        self.output_dir = "evaluation_results_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs(self.output_dir, exist_ok=True)
        print(f"Created output directory: {self.output_dir}")

        print(f"Loading checkpoint from: {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        except:
            print("Note: Loading with weights_only=False")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')

        self.drl_integrator = DRLIntegrator(
            training_mode=False,
            epsilon_start=0.0,
            epsilon_end=0.0
        )

        if 'model_state_dict' in checkpoint:
            self.drl_integrator.model.load_state_dict(checkpoint['model_state_dict'])
            self.drl_integrator.target_model.load_state_dict(checkpoint['model_state_dict'])
        elif 'q_network_state_dict' in checkpoint:
            print("Warning: checkpoint has 'q_network_state_dict' but DRLIntegrator expects 'model_state_dict'")

        self.drl_integrator.model.eval()
        self.drl_integrator.target_model.eval()

        with torch.no_grad():
            for param in self.drl_integrator.model.parameters():
                param.requires_grad = False
            for param in self.drl_integrator.target_model.parameters():
                param.requires_grad = False

        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            self.drl_integrator.model = self.drl_integrator.model.to(self.device)
            self.drl_integrator.target_model = self.drl_integrator.target_model.to(self.device)
            print("Using CUDA for DRL acceleration")
        else:
            self.device = torch.device('cpu')

        episode = checkpoint.get('episode', checkpoint.get('episodes', 'unknown'))
        mean_reward = checkpoint.get('mean_reward', checkpoint.get('avg_reward', 'N/A'))
        print(f"Model loaded successfully from episode {episode}")
        if mean_reward != 'N/A' and mean_reward != 0:
            print(f"Training reward: {mean_reward:.2f}")

    def create_mixed_population(self, num_strategic: int) -> Population:
        network = Network(self.total_agents)
        network.initialize_friendship_network(lambda_degree=3.0)

        agents = []
        strategic_ids = set(random.sample(range(1, self.total_agents + 1), min(num_strategic, self.total_agents)))

        for agent_id in range(1, self.total_agents + 1):
            if agent_id in strategic_ids:
                agent = StrategicAgent.create_strategic_agent(
                    id=agent_id,
                    agent_count=self.total_agents,
                    exploration_rate_mean=0.05,
                    exploration_rate_std=0.02
                )
            else:
                agent = Agent.random(
                    id=agent_id,
                    agent_count=self.total_agents,
                    exploration_rate_mean=0.05,
                    exploration_rate_std=0.02
                )
            agents.append(agent)

        population = Population(agents, network)
        population.form_new_cliques(
            lambda_k=3.0,
            max_clique_size=self.max_clique_size,
            min_papers_per_round=0,
            max_papers_per_round=99999
        )
        return population

    def _collect_detailed_simulation_data(self, population: Population, num_steps: int,
                                          num_strategic: int, num_greedy: int) -> Dict:
        papers_data = []

        # Active papers
        all_papers = list(population.active_papers.values()) if isinstance(population.active_papers, dict) \
            else list(population.active_papers)

        # Completed papers
        if hasattr(population, 'completed_papers'):
            if isinstance(population.completed_papers, list):
                all_papers.extend(population.completed_papers)
            elif isinstance(population.completed_papers, dict):
                all_papers.extend(population.completed_papers.values())
            else:
                try:
                    all_papers.extend(list(population.completed_papers))
                except Exception:
                    pass

        # ── FIX 2: also collect terminated papers ──────────────────────────
        if hasattr(population, 'terminated_papers'):
            tp = population.terminated_papers
            if isinstance(tp, list):
                all_papers.extend(tp)
            elif isinstance(tp, dict):
                all_papers.extend(tp.values())
            else:
                try:
                    all_papers.extend(list(tp))
                except Exception:
                    pass
        # ───────────────────────────────────────────────────────────────────

        for paper in all_papers:
            authors = []
            if hasattr(paper, 'authors'):
                authors = paper.authors
            elif hasattr(paper, 'author_ids'):
                author_ids = paper.author_ids if isinstance(paper.author_ids, list) else list(paper.author_ids)
                authors = [population.get_by_id(aid) for aid in author_ids if hasattr(population, 'get_by_id')]

            paper_info = {
                'id': getattr(paper, 'paper_id', getattr(paper, 'id', None)),
                'status': 'completed' if getattr(paper, 'is_completed', False) else (
                    'terminated' if getattr(paper, 'is_terminated', False) else 'unknown'),
                'step_created': getattr(paper, 'step_created', None),
                'step_completed': getattr(paper, 'step_completed', None),
                'num_authors': len(authors),
                'author_ids': [a.get_id() if hasattr(a, 'get_id') else a for a in authors],
                'total_effort': getattr(paper, 'total_effort', 0),
                'quality': getattr(paper, 'quality', 0),
            }

            if hasattr(paper, 'ultimatums'):
                paper_info['ultimatums'] = []
                for ult in paper.ultimatums:
                    ult_info = {
                        'proposer_id': getattr(ult, 'proposer_id', None),
                        'respondent_id': getattr(ult, 'respondent_id', None),
                        'offer': getattr(ult, 'offer', None),
                        'status': getattr(ult, 'status', None),
                        'step': getattr(ult, 'step', None),
                    }
                    paper_info['ultimatums'].append(ult_info)
            elif hasattr(paper, 'ultimatum_history'):
                paper_info['ultimatums'] = paper.ultimatum_history

            papers_data.append(paper_info)

        agent_utilities = {}
        for agent in population.agents:
            agent_id = agent.get_id() if hasattr(agent, 'get_id') else agent.id
            agent_utilities[agent_id] = {
                'utility': agent.total_utility,
                'is_strategic': hasattr(agent, 'is_strategic') and agent.is_strategic,
                'num_papers': len(getattr(agent, 'papers', [])) if hasattr(agent, 'papers') else len(
                    getattr(agent, 'current_papers', [])),
                'num_completed': len([p for p in getattr(agent, 'papers', [])
                                      if hasattr(p, 'status') and p.status == 'completed']) if hasattr(agent,
                                                                                                       'papers') else 0,
            }

        network_data = {
            'num_agents': self.total_agents,
            'density': self._calculate_network_density(population.network),
        }

        ultimatum_stats = self._collect_ultimatum_stats(all_papers)

        completed_papers = [p for p in all_papers if getattr(p, 'is_completed', False)]
        terminated_papers = [p for p in all_papers if getattr(p, 'is_terminated', False)]
        active_papers = list(population.active_papers.values()) if isinstance(population.active_papers, dict) \
            else list(population.active_papers)

        summary = {
            'total_papers_started': len(all_papers),
            'papers_completed': len(completed_papers),
            'papers_terminated': len(terminated_papers),
            'papers_active': len(active_papers),
            'completion_rate': len(completed_papers) / len(all_papers) if all_papers else 0,
            'final_network_density': network_data['density'],
            'avg_final_utility': np.mean([u['utility'] for u in agent_utilities.values()]),
            'num_strategic_agents': num_strategic,
            'num_greedy_agents': num_greedy,
        }

        return {
            'config': {
                'n_agents': self.total_agents,
                'n_steps': num_steps,
                'max_clique_size': self.max_clique_size,
                'num_strategic': num_strategic,
                'num_greedy': num_greedy,
                'exploration_mean': 0.05,
                'exploration_std': 0.02,
            },
            'summary': summary,
            'papers': papers_data,
            'agent_utilities': agent_utilities,
            'network': network_data,
            'ultimatum_stats': ultimatum_stats,
        }

    def _calculate_network_density(self, network) -> float:
        if not hasattr(network, 'edges') or not hasattr(network, 'agents'):
            return 0.0
        num_agents = len(network.agents)
        if num_agents <= 1:
            return 0.0
        max_edges = num_agents * (num_agents - 1) / 2
        actual_edges = len(network.edges) / 2
        return actual_edges / max_edges if max_edges > 0 else 0.0

    # ── FIX 1: read 'outcome' field, not 'status' ──────────────────────────
    def _collect_ultimatum_stats(self, papers) -> Dict:
        """Collect ultimatum statistics from papers.
        Supports both Paper objects (attribute access) and plain dicts
        from ultimatum_history (key access, field name = 'outcome').
        """
        total_ultimatums = 0
        accepted = 0
        withdrawn = 0
        terminated = 0

        for paper in papers:
            ults = []
            if hasattr(paper, 'ultimatum_history'):
                ults = paper.ultimatum_history        # list of dicts, field = 'outcome'
            elif hasattr(paper, 'ultimatums'):
                ults = paper.ultimatums               # list of Ultimatum objects

            for ult in ults:
                total_ultimatums += 1
                # dict (from ultimatum_history JSON) uses 'outcome';
                # object (Ultimatum) may use .outcome or .status
                if isinstance(ult, dict):
                    outcome = ult.get('outcome', ult.get('status', None))
                else:
                    outcome = getattr(ult, 'outcome', getattr(ult, 'status', None))

                if outcome == 'accepted':
                    accepted += 1
                elif outcome == 'withdrawn':
                    withdrawn += 1
                elif outcome in ('terminated', 'insist', 'destroy'):
                    terminated += 1

        return {
            'total_ultimatums': total_ultimatums,
            'accepted': accepted,
            'withdrawn': withdrawn,
            'terminated': terminated,
            'acceptance_rate': accepted / total_ultimatums if total_ultimatums > 0 else 0,
            'termination_rate': terminated / total_ultimatums if total_ultimatums > 0 else 0,
        }
    # ───────────────────────────────────────────────────────────────────────

    def run_simulation_with_strategic_ratio(self, strategic_ratio: float, num_steps: int = 1565) -> Dict:
        num_strategic = int(self.total_agents * strategic_ratio)
        num_greedy = self.total_agents - num_strategic

        print(f"\n{'=' * 60}")
        print(f"  Starting simulation: {num_strategic} strategic, {num_greedy} greedy agents")
        print(f"  Total steps to run: {num_steps}")
        print(f"{'=' * 60}")

        start_time = time.time()
        detailed_data = None

        if num_strategic == 0:
            print(f"  Using fast Simulator (no strategic agents)")
            sim = Simulator(
                n_agents=self.total_agents,
                n_steps=num_steps,
                papers_per_round_min=0,
                papers_per_round_max=99999,
                lambda_friendship=3.0,
                lambda_clique=3.0,
                max_clique_size=self.max_clique_size,
                exploration_mean=0.05,
                exploration_std=0.02,
                rate_per_agent=0.001
            )
            results = sim.run(progress_interval=100)
            final_utilities = results['history']['agent_utilities'][-1]['utilities']
            utilities_greedy = list(final_utilities.values())
            utilities_strategic = []
            detailed_data = results

        else:
            print(f"  Creating mixed population with DRL agents...")
            population = self.create_mixed_population(num_strategic)

            # ── FIX 3: initialise terminated_papers list ───────────────────
            population.terminated_papers = []
            # ──────────────────────────────────────────────────────────────

            print(f"  Population created with {len(population.active_papers)} initial papers")
            last_print_time = start_time

            for step in range(num_steps):
                current_time = time.time()
                if step % 100 == 0 or (current_time - last_print_time) > 10:
                    elapsed = current_time - start_time
                    steps_per_sec = (step + 1) / elapsed if elapsed > 0 else 0
                    eta = (num_steps - step) / steps_per_sec if steps_per_sec > 0 else 0
                    active_count = len(population.active_papers)
                    completed_count = len(getattr(population, 'completed_papers', []))
                    print(f"    Step {step:4d}/{num_steps} ({step / num_steps * 100:5.1f}%) | "
                          f"Active papers: {active_count:3d} | "
                          f"Completed: {completed_count:3d} | "
                          f"Speed: {steps_per_sec:.1f} steps/sec | "
                          f"ETA: {eta / 60:.1f} min")
                    last_print_time = current_time

                with torch.no_grad():
                    if num_strategic > 0:
                        try:
                            paper_results = population.step_all_papers(drl_integrator=self.drl_integrator)
                        except TypeError:
                            population.drl_integrator = self.drl_integrator
                            paper_results = population.step_all_papers()
                            population.drl_integrator = None
                    else:
                        paper_results = population.step_all_papers()

                # ── FIX 3: capture terminated papers from step results ─────
                if isinstance(paper_results, dict):
                    for p in paper_results.get('terminated', []):
                        population.terminated_papers.append(p)
                elif isinstance(paper_results, (list, tuple)):
                    for p in paper_results:
                        if getattr(p, 'is_terminated', False):
                            population.terminated_papers.append(p)
                # ──────────────────────────────────────────────────────────

                n_idle = sum(1 for agent in population.agents if agent.is_idle())
                n_available = sum(1 for agent in population.agents if agent.can_join_new_paper())

                if n_available >= 2 and n_idle >= 1:
                    new_papers = population.form_new_cliques(
                        lambda_k=3.0,
                        max_clique_size=self.max_clique_size,
                        min_papers_per_round=0,
                        max_papers_per_round=99999
                    )
                    if new_papers and step % 500 == 0:
                        print(f"      Created {len(new_papers)} new papers")

            utilities_strategic = []
            utilities_greedy = []
            for agent in population.agents:
                if hasattr(agent, 'is_strategic') and agent.is_strategic:
                    utilities_strategic.append(agent.total_utility)
                else:
                    utilities_greedy.append(agent.total_utility)

            detailed_data = self._collect_detailed_simulation_data(
                population, num_steps, num_strategic, num_greedy
            )

        strategic_stats = self._calculate_stats(utilities_strategic)
        greedy_stats = self._calculate_stats(utilities_greedy)

        total_time = time.time() - start_time
        print(f"\n  Simulation completed in {total_time:.1f} seconds ({total_time / 60:.1f} minutes)")
        print(f"  Strategic: Mean={strategic_stats['mean']:.2f}, Std={strategic_stats['std']:.2f}")
        print(f"  Greedy: Mean={greedy_stats['mean']:.2f}, Std={greedy_stats['std']:.2f}")

        ratio_percent = int(strategic_ratio * 100)
        detailed_file = os.path.join(
            self.output_dir,
            f"simulation_detailed_{ratio_percent:03d}pct_strategic.json"
        )
        with open(detailed_file, 'w') as f:
            json.dump(self._convert_for_json(detailed_data), f, indent=2)
        print(f"  Detailed data saved to: {detailed_file}")

        return {
            'strategic': utilities_strategic,
            'greedy': utilities_greedy,
            'strategic_ratio': strategic_ratio,
            'num_strategic': num_strategic,
            'num_greedy': num_greedy,
            'strategic_stats': strategic_stats,
            'greedy_stats': greedy_stats,
            'detailed_data_file': detailed_file,
        }

    def _calculate_stats(self, values: List[float]) -> Dict:
        if not values:
            return {'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'median': 0}
        return {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
            'median': np.median(values)
        }

    def _convert_for_json(self, obj):
        if obj is None:
            return None
        if isinstance(obj, np.generic):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.bool_):
                return bool(obj)
            return obj.item()
        if isinstance(obj, np.ndarray):
            return self._convert_for_json(obj.tolist())
        if isinstance(obj, dict):
            new_dict = {}
            for key, value in obj.items():
                if isinstance(key, np.generic):
                    key = self._convert_for_json(key)
                elif not isinstance(key, (str, int, float, bool)) and key is not None:
                    key = str(key)
                new_dict[key] = self._convert_for_json(value)
            return new_dict
        if isinstance(obj, (list, tuple, set)):
            return [self._convert_for_json(item) for item in obj]
        return obj

    def create_3d_distribution_plot(self, results: List[Dict]):
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')

        n_results = len(results)
        strategic_colors = plt.cm.Blues(np.linspace(0.3, 0.9, n_results))
        greedy_colors = plt.cm.Reds(np.linspace(0.3, 0.9, n_results))

        all_utilities = []
        for result in results:
            if result['strategic']:
                all_utilities.extend(result['strategic'])
            if result['greedy']:
                all_utilities.extend(result['greedy'])

        if all_utilities:
            utility_min = np.percentile(all_utilities, 1)
            utility_max = np.percentile(all_utilities, 99)
            utility_range = (utility_min - 5, utility_max + 5)
        else:
            utility_range = (0, 100)

        max_density = 0
        for i, result in enumerate(results):
            strategic_ratio = result['strategic_ratio']
            y_position = strategic_ratio * 100

            if result['strategic'] and len(result['strategic']) > 1:
                hist_s, bins_s = np.histogram(result['strategic'], bins=30, range=utility_range, density=True)
                bin_centers_s = (bins_s[:-1] + bins_s[1:]) / 2
                max_density = max(max_density, np.max(hist_s))
                hist_s_smooth = gaussian_filter1d(hist_s, sigma=1.5)
                ax.plot(bin_centers_s, [y_position] * len(bin_centers_s), hist_s_smooth,
                        color=strategic_colors[i], alpha=0.9, linewidth=2.5)
                for j in range(len(bin_centers_s)):
                    ax.plot([bin_centers_s[j], bin_centers_s[j]], [y_position, y_position],
                            [0, hist_s_smooth[j]], color=strategic_colors[i], alpha=0.2, linewidth=0.5)

            if result['greedy'] and len(result['greedy']) > 1:
                hist_g, bins_g = np.histogram(result['greedy'], bins=30, range=utility_range, density=True)
                bin_centers_g = (bins_g[:-1] + bins_g[1:]) / 2
                max_density = max(max_density, np.max(hist_g))
                hist_g_smooth = gaussian_filter1d(hist_g, sigma=1.5)
                ax.plot(bin_centers_g, [y_position] * len(bin_centers_g), hist_g_smooth,
                        color=greedy_colors[i], alpha=0.9, linewidth=2.5)
                for j in range(len(bin_centers_g)):
                    ax.plot([bin_centers_g[j], bin_centers_g[j]], [y_position, y_position],
                            [0, hist_g_smooth[j]], color=greedy_colors[i], alpha=0.2, linewidth=0.5)

        ax.set_xlabel('Utility', fontsize=14, labelpad=10)
        ax.set_ylabel('Strategic Agents (%)', fontsize=14, labelpad=10)
        ax.set_zlabel('Probability Density', fontsize=14, labelpad=10)
        ax.set_title('Utility Distribution: Strategic vs Greedy Agents\nPost-Training Evaluation',
                     fontsize=16, pad=20, weight='bold')
        ax.set_xlim(utility_range)
        ax.set_ylim(0, 100)
        if max_density > 0:
            ax.set_zlim(0, max_density * 1.1)
        ax.view_init(elev=20, azim=-45)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False

        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='blue', alpha=0.7, label='Strategic Agents (DRL)'),
            Patch(facecolor='red', alpha=0.7, label='Greedy Agents')
        ]
        ax.legend(handles=legend_elements, loc='upper left', fontsize=12,
                  framealpha=0.95, edgecolor='gray', fancybox=True)
        plt.tight_layout()
        return fig

    def run_full_evaluation(self, num_steps: int = 1565):
        strategic_ratios = np.arange(0, 1.1, 0.1)
        results = []
        results_file = os.path.join(self.output_dir, 'evaluation_summary.json')

        start_index = 0
        # Always start fresh — delete existing summary if present
        if os.path.exists(results_file):
            os.remove(results_file)
            print(f"Deleted existing results file: {results_file} — starting fresh.")

        print("\n" + "=" * 60)
        print("RUNNING EVALUATION WITH TRAINED DRL MODEL")
        print("=" * 60)
        print(f"Output directory: {self.output_dir}")
        print(f"Total agents: {self.total_agents}")
        print(f"Max clique size: {self.max_clique_size}")
        print(f"Simulation steps per configuration: {num_steps}")
        print(f"Total configurations to test: {len(strategic_ratios)}")
        if start_index > 0:
            print(f"Configurations already completed: {start_index}")
            print(f"Configurations remaining: {len(strategic_ratios) - start_index}")
        print("=" * 60)

        if start_index >= len(strategic_ratios):
            print("\nAll configurations already completed!")
            print(f"Delete '{results_file}' to start fresh")
            self._print_summary(results)
            return results

        total_start_time = time.time()

        for i in range(start_index, len(strategic_ratios)):
            ratio = strategic_ratios[i]
            print(f"\n[{i + 1}/{len(strategic_ratios)}] Evaluating with {ratio * 100:.0f}% strategic agents...")
            config_start_time = time.time()

            result = self.run_simulation_with_strategic_ratio(ratio, num_steps)
            results.append(result)

            config_time = time.time() - config_start_time
            print(f"Configuration completed in {config_time:.1f} seconds")

            with open(results_file, 'w') as f:
                json_results = []
                for r in results:
                    json_r = {
                        'strategic_ratio': r['strategic_ratio'],
                        'num_strategic': r['num_strategic'],
                        'num_greedy': r['num_greedy'],
                        'strategic_stats': r['strategic_stats'],
                        'greedy_stats': r['greedy_stats'],
                        'detailed_data_file': r.get('detailed_data_file', ''),
                    }
                    json_results.append(json_r)
                json.dump(json_results, f, indent=2)
            print(f"  Summary saved to: {results_file} (completed: {len(results)}/{len(strategic_ratios)})")

            elapsed_total = time.time() - total_start_time
            configs_done_this_run = (i - start_index + 1)
            avg_time_per_config = elapsed_total / configs_done_this_run if configs_done_this_run > 0 else 0
            remaining_configs = len(strategic_ratios) - (i + 1)
            eta_seconds = avg_time_per_config * remaining_configs
            if remaining_configs > 0:
                print(f"Estimated time remaining: {eta_seconds / 60:.1f} minutes")

        total_time = time.time() - total_start_time
        print(f"\n{'=' * 60}")
        print(f"Session completed in {total_time / 60:.1f} minutes")
        print(f"Average time per configuration: "
              f"{total_time / max(1, len(strategic_ratios) - start_index):.1f} seconds")
        print(f"{'=' * 60}")

        print("\nCreating 3D visualization...")
        fig = self.create_3d_distribution_plot(results)
        output_path = os.path.join(self.output_dir, 'utility_distribution_3d_drl_evaluation.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Plot saved to: {output_path}")
        plt.show()
        self._print_summary(results)

        print(f"\n{'=' * 60}")
        print(f"ALL FILES SAVED TO: {self.output_dir}")
        print(f"{'=' * 60}")
        return results

    def _print_summary(self, results: List[Dict]):
        print("\n" + "=" * 60)
        print("SUMMARY STATISTICS")
        print("=" * 60)
        advantages = []
        for result in results:
            ratio = result['strategic_ratio']
            print(f"\n{ratio * 100:.0f}% Strategic Agents:")
            print(f"  Strategic ({result['num_strategic']}): "
                  f"μ={result['strategic_stats']['mean']:.2f}, "
                  f"σ={result['strategic_stats']['std']:.2f}")
            print(f"  Greedy ({result['num_greedy']}): "
                  f"μ={result['greedy_stats']['mean']:.2f}, "
                  f"σ={result['greedy_stats']['std']:.2f}")
            if result['num_strategic'] > 0 and result['num_greedy'] > 0:
                advantage = result['strategic_stats']['mean'] - result['greedy_stats']['mean']
                relative_advantage = (advantage / result['greedy_stats']['mean'] * 100) \
                    if result['greedy_stats']['mean'] > 0 else 0
                advantages.append(relative_advantage)
                print(f"  Strategic advantage: {advantage:.2f} ({relative_advantage:.1f}%)")
        if advantages:
            print(f"\nAverage strategic advantage: {np.mean(advantages):.1f}%")


def main():
    CHECKPOINT_DIR = r"C:\Users\AMIT\Desktop\risky-game-2\training_results_20251227_170712"

    print(f"Looking for checkpoint files in: {CHECKPOINT_DIR}")
    if not os.path.exists(CHECKPOINT_DIR):
        print(f"ERROR: Directory does not exist: {CHECKPOINT_DIR}")
        return

    checkpoints_dir = os.path.join(CHECKPOINT_DIR, 'checkpoints')
    if os.path.exists(checkpoints_dir) and os.path.isdir(checkpoints_dir):
        print(f"Found checkpoints subdirectory")
        CHECKPOINT_DIR = checkpoints_dir

    all_files = os.listdir(CHECKPOINT_DIR)
    print(f"Files in checkpoint directory: {all_files}")

    checkpoint_files = [f for f in all_files
                        if f.endswith(('.pt', '.pth')) and os.path.isfile(os.path.join(CHECKPOINT_DIR, f))]
    if not checkpoint_files:
        print("ERROR: No checkpoint files found!")
        return

    def extract_episode_num(filename):
        import re
        match = re.search(r'episode[_\-]?(\d+)', filename, re.IGNORECASE)
        return int(match.group(1)) if match else 0

    checkpoint_files.sort(key=extract_episode_num, reverse=True)
    checkpoint_file = checkpoint_files[0]
    print(f"Available checkpoints: {checkpoint_files}")
    print(f"Using checkpoint: {checkpoint_file}")

    checkpoint_path = os.path.join(CHECKPOINT_DIR, checkpoint_file)

    evaluator = SimulationEvaluator(
        checkpoint_path=checkpoint_path,
        total_agents=10000,
        max_clique_size=8
    )
    results = evaluator.run_full_evaluation(num_steps=1565)
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()