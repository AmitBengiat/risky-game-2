# library imports
import numpy as np
from typing import Dict, List, Optional
import random
import math

# project imports
from population import Population
from network import Network
from agent import Agent


class Simulator:
    """
    Extended simulator managing multiple concurrent papers with network dynamics.
    """

    def __init__(self,
                 n_agents: int,
                 n_steps: int,
                 papers_per_round_min: int,
                 papers_per_round_max: int,
                 lambda_friendship: float,
                 lambda_clique: float,
                 max_clique_size: int,
                 exploration_mean: float,
                 exploration_std: float,
                 rate_per_agent: float):
        """
        Initialize the extended simulator.

        Args:
            n_agents: Number of agents in the simulation
            n_steps: Number of time steps to simulate
            papers_per_round_min: Minimum papers to form per round
            papers_per_round_max: Maximum papers to form per round
            lambda_friendship: Expected number of friends per agent
            lambda_clique: Poisson parameter for clique size
            max_clique_size: Maximum allowed clique size
            exploration_mean: Mean exploration rate for agents
            exploration_std: Standard deviation of exploration rate
            rate_per_agent: Rate of papers per researcher per step (can be tuned in experiments)
        """
        self.n_agents = n_agents
        self.n_steps = n_steps
        self.papers_per_round_min = papers_per_round_min
        self.papers_per_round_max = papers_per_round_max
        self.lambda_clique = lambda_clique
        self.max_clique_size = max_clique_size
        self.rate_per_agent = rate_per_agent

        # Create population with network and initial papers
        self.population = Population.create_random_population(
            n_agents=n_agents,
            lambda_friendship=lambda_friendship,
            exploration_mean=exploration_mean,
            exploration_std=exploration_std,
            initial_papers=True,  # Form initial cliques as specified in paper
            lambda_clique=lambda_clique,
            max_clique_size=max_clique_size
        )

        # Track simulation history
        self.history = {
            'network_states': [],
            'population_stats': [],
            'paper_outcomes': [],
            'friendship_evolution': [],
            'agent_utilities': []
        }

        self.current_step = 0

    def run(self, progress_interval: int = 10) -> Dict:
        """
        Run the complete simulation.

        Args:
            progress_interval: Print progress every N steps. Set to 0 to disable progress printing.

        Returns:
            Dictionary with simulation results
        """
        print(f"Starting simulation with {self.n_agents} agents for {self.n_steps} steps")

        for step in range(self.n_steps):
            self.current_step = step
            self._run_single_step()

            # Print progress based on interval (0 means no printing)
            if progress_interval > 0 and step % progress_interval == 0:
                print(f"Step {step}/{self.n_steps} - "
                      f"Active papers: {len(self.population.active_papers)}, "
                      f"Completed: {len(self.population.completed_papers)}, "
                      f"Terminated: {len(self.population.terminated_papers)}")

        return self._compile_results()

    def _run_single_step(self):
        """
        Run a single simulation step.

        Returns:
            dict with keys:
                - step: current step index
                - paper_results: list of per-paper result dicts
                - new_papers: list of newly created paper IDs
        """
        step_data = {'step': self.current_step}

        # ------------------------------------------------------------
        # 1) Advance all active papers
        # ------------------------------------------------------------
        # step_all_papers() returns: dict {paper_id: paper_result}
        paper_results_by_id = self.population.step_all_papers()

        # train_drl expects a LIST of paper results
        step_data['paper_results'] = list(paper_results_by_id.values())

        # ------------------------------------------------------------
        # 2) Count idle / available agents
        # ------------------------------------------------------------
        n_idle = sum(1 for agent in self.population.agents if agent.is_idle())
        n_available = sum(1 for agent in self.population.agents if agent.can_join_new_paper())

        # ------------------------------------------------------------
        # 3) Form new papers (only if idle agents can seed them)
        # ------------------------------------------------------------
        if n_available >= 2 and n_idle >= 1:
            new_paper_ids = self.population.form_new_cliques(
                lambda_k=self.lambda_clique,
                max_clique_size=self.max_clique_size,
                min_papers_per_round=0,
                max_papers_per_round=999999  # effectively no upper bound
            )
            step_data['new_papers'] = new_paper_ids
        else:
            step_data['new_papers'] = []

        # ------------------------------------------------------------
        # 4) Record state snapshot
        # ------------------------------------------------------------
        self._record_state()

        # ------------------------------------------------------------
        # 5) Advance global step counter
        # ------------------------------------------------------------
        self.current_step += 1

        return step_data

    def _record_state(self):
        """Record current simulation state for analysis."""
        # Network state
        network_stats = self.population.network.get_network_stats()
        self.history['network_states'].append({
            'step': self.current_step,
            **network_stats
        })

        # Population statistics
        pop_stats = self.population.get_statistics()
        self.history['population_stats'].append({
            'step': self.current_step,
            **pop_stats
        })

        # Friendship network snapshot (sample for visualization)
        if self.current_step % 10 == 0:  # Every 10 steps
            friendship_snapshot = self._get_friendship_snapshot()
            self.history['friendship_evolution'].append({
                'step': self.current_step,
                'snapshot': friendship_snapshot
            })

        # Agent utilities tracking
        agent_utilities = {
            agent.get_id(): agent.total_utility
            for agent in self.population.agents
        }
        self.history['agent_utilities'].append({
            'step': self.current_step,
            'utilities': agent_utilities
        })

    def _get_friendship_snapshot(self) -> Dict:
        """Get current friendship network snapshot for visualization."""
        edges = []
        for u, v, data in self.population.network.friendship_graph.edges(data=True):
            edges.append({
                'source': u,
                'target': v,
                'weight': data['weight']
            })

        return {
            'nodes': list(range(1, self.n_agents + 1)),
            'edges': edges
        }

    def _compile_results(self) -> Dict:
        """Compile final simulation results."""
        results = {
            'config': {
                'n_agents': self.n_agents,
                'n_steps': self.n_steps,
                'papers_per_round': f"{self.papers_per_round_min}-{self.papers_per_round_max}",
                'max_clique_size': self.max_clique_size,
                'rate_per_agent': self.rate_per_agent
            },
            'summary': {
                'total_papers_started': (len(self.population.completed_papers) +
                                         len(self.population.terminated_papers) +
                                         len(self.population.active_papers)),
                'papers_completed': len(self.population.completed_papers),
                'papers_terminated': len(self.population.terminated_papers),
                'papers_active': len(self.population.active_papers),
                'completion_rate': len(self.population.completed_papers) /
                                   max(1, len(self.population.completed_papers) +
                                       len(self.population.terminated_papers)),
                'avg_final_utility': np.mean([agent.total_utility
                                              for agent in self.population.agents]),
                'final_network_density': self.population.network.friendship_graph.number_of_edges() /
                                         (self.n_agents * (self.n_agents - 1) / 2)
            },
            'history': self.history,
            'papers': self._compile_paper_results()
        }

        # Add ultimatum statistics
        ultimatum_stats = self._compile_ultimatum_stats()
        results['ultimatum_stats'] = ultimatum_stats

        return results

    def _compile_paper_results(self) -> Dict:
        """Compile detailed results for all papers."""
        paper_results = {
            'completed': [],
            'terminated': [],
            'active': []
        }

        # Get results for completed papers
        for paper in self.population.completed_papers:
            paper_results['completed'].append(paper.get_final_results())

        # Get results for terminated papers
        for paper in self.population.terminated_papers:
            paper_results['terminated'].append(paper.get_final_results())

        # Get current state of active papers
        for paper in self.population.active_papers.values():
            paper_results['active'].append({
                'paper_id': paper.paper_id,
                'current_week': paper.current_week,
                'duration': paper.duration_weeks,
                'n_authors': len(paper.author_ids)
            })

        return paper_results

    def _compile_ultimatum_stats(self) -> Dict:
        """Compile statistics about ultimatum games."""
        all_ultimatums = []

        # Collect from all papers
        for paper in self.population.completed_papers:
            all_ultimatums.extend(paper.ultimatum_history)
        for paper in self.population.terminated_papers:
            all_ultimatums.extend(paper.ultimatum_history)
        for paper in self.population.active_papers.values():
            all_ultimatums.extend(paper.ultimatum_history)

        if not all_ultimatums:
            return {
                'total_ultimatums': 0,
                'accepted': 0,
                'withdrawn': 0,
                'terminated': 0,
                'acceptance_rate': 0,
                'termination_rate': 0
            }

        # Count outcomes
        outcomes = {'accepted': 0, 'withdrawn': 0, 'terminated': 0}
        for ultimatum in all_ultimatums:
            outcomes[ultimatum['outcome']] += 1

        return {
            'total_ultimatums': len(all_ultimatums),
            'accepted': outcomes['accepted'],
            'withdrawn': outcomes['withdrawn'],
            'terminated': outcomes['terminated'],
            'acceptance_rate': outcomes['accepted'] / len(all_ultimatums) if all_ultimatums else 0,
            'termination_rate': outcomes['terminated'] / len(all_ultimatums) if all_ultimatums else 0
        }


class MultiSimulator:
    """
    Run multiple simulations with different configurations for parameter studies.
    """

    def __init__(self, n_simulations: int):
        """
        Initialize multi-simulator.

        Args:
            n_simulations: Number of simulations to run per configuration
        """
        self.n_simulations = n_simulations
        self.results = []

    def run_parameter_sweep(self,
                            param_ranges: Dict) -> List[Dict]:
        """
        Run simulations with parameter sweep.

        Args:
            param_ranges: Dictionary of parameter names to lists of values

        Returns:
            List of simulation results
        """
        import itertools

        # Generate all parameter combinations
        param_names = list(param_ranges.keys())
        param_values = list(param_ranges.values())
        combinations = list(itertools.product(*param_values))

        results = []
        total = len(combinations)

        for i, combo in enumerate(combinations):
            params = dict(zip(param_names, combo))
            print(f"\nRunning simulation {i + 1}/{total} with params: {params}")

            # Run multiple simulations with these parameters
            sim_results = []
            for j in range(self.n_simulations):
                print(f"  Repetition {j + 1}/{self.n_simulations}")
                sim = Simulator(**params)
                result = sim.run()
                sim_results.append(result)

            # Aggregate results
            aggregated = self._aggregate_results(sim_results)
            aggregated['parameters'] = params
            results.append(aggregated)

        return results

    def _aggregate_results(self, sim_results: List[Dict]) -> Dict:
        """
        Aggregate results from multiple simulations.

        Args:
            sim_results: List of simulation results

        Returns:
            Aggregated statistics
        """
        aggregated = {
            'n_simulations': len(sim_results),
            'completion_rate': {
                'mean': np.mean([r['summary']['completion_rate'] for r in sim_results]),
                'std': np.std([r['summary']['completion_rate'] for r in sim_results])
            },
            'avg_utility': {
                'mean': np.mean([r['summary']['avg_final_utility'] for r in sim_results]),
                'std': np.std([r['summary']['avg_final_utility'] for r in sim_results])
            },
            'network_density': {
                'mean': np.mean([r['summary']['final_network_density'] for r in sim_results]),
                'std': np.std([r['summary']['final_network_density'] for r in sim_results])
            },
            'ultimatum_stats': {
                'acceptance_rate_mean': np.mean([r['ultimatum_stats']['acceptance_rate']
                                                 for r in sim_results]),
                'termination_rate_mean': np.mean([r['ultimatum_stats']['termination_rate']
                                                  for r in sim_results])
            }
        }

        return aggregated