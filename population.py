# library imports
import numpy as np
import random
from typing import List, Set, Dict, Tuple, Optional

# project imports
from agent import Agent
from network import Network
from paper import Paper
from utils import Utils


class Population:
    """
    Extended population class managing agents and network-based collaborations.
    """

    def __init__(self, agents: List[Agent], network: Network, discount_rate: float = 0.05):
        """
        Initialize population with agents and network.

        Args:
            agents: List of agents
            network: Network object managing friendships and collaborations
            discount_rate: Discount rate for time-based utility discounting (default 0.05)
        """
        self.agents = agents
        self.network = network
        self.agent_dict = {agent.get_id(): agent for agent in agents}
        self.discount_rate = discount_rate

        # Track active and finished papers
        self.active_papers: Dict[int, Paper] = {}
        self.completed_papers: List[Paper] = []
        self.terminated_papers: List[Paper] = []

    @staticmethod
    def create_random_population(n_agents: int,
                                 lambda_friendship: float = 3.0,
                                 exploration_mean: float = 0.5,
                                 exploration_std: float = 0.2,
                                 initial_papers: bool = True,
                                 lambda_clique: float = 3.0,
                                 max_clique_size: int = 6,
                                 discount_rate: float = 0.05) -> 'Population':
        """
        Create a random population with initialized network and optional initial cliques.

        Args:
            n_agents: Number of agents
            lambda_friendship: Expected number of friends per agent
            exploration_mean: Mean exploration rate
            exploration_std: Standard deviation of exploration rate
            initial_papers: Whether to form initial collaboration cliques
            lambda_clique: Poisson parameter for initial clique sizes
            max_clique_size: Maximum initial clique size
            discount_rate: Discount rate for time-based utility discounting

        Returns:
            Initialized Population object with network and possibly initial papers
        """
        # Create agents with random parameters
        agents = [Agent.random(id=i + 1,
                               agent_count=n_agents,
                               exploration_rate_mean=exploration_mean,
                               exploration_rate_std=exploration_std)
                  for i in range(n_agents)]

        # Create and initialize network
        network = Network(n_agents)
        network.initialize_friendship_network(lambda_degree=lambda_friendship)

        # Create population with discount rate
        population = Population(agents, network, discount_rate)

        # Form initial collaboration cliques if requested (as specified in paper)
        if initial_papers and n_agents >= 2:
            # Determine number of initial papers (proportional to population size)
            n_initial_papers = max(1, min(n_agents // 4, 5))

            initial_paper_ids = population.form_new_cliques(
                lambda_k=lambda_clique,
                max_clique_size=max_clique_size,
                min_papers_per_round=n_initial_papers,
                max_papers_per_round=n_initial_papers
            )

            if initial_paper_ids:
                print(f"Initialized with {len(initial_paper_ids)} collaboration cliques")

        return population

    def get_by_id(self, agent_id: int) -> Optional[Agent]:
        """
        Get agent by ID.

        Args:
            agent_id: Agent ID to retrieve

        Returns:
            Agent object or None if not found
        """
        return self.agent_dict.get(agent_id)

    def form_new_cliques(self,
                         lambda_k: float = 3.0,
                         max_clique_size: int = 6,
                         min_papers_per_round: int = 1,
                         max_papers_per_round: int = 999999) -> List[int]:
        """
        Form new collaboration cliques - as many as possible from available agents.
        """
        new_paper_ids = []

        # Continue creating cliques as long as there are available researchers
        while True:
            # Get available agents
            available_agents = [agent for agent in self.agents if agent.can_join_new_paper()]

            # Need at least 2 agents for a paper
            if len(available_agents) < 2:
                break

            # Stop if we reached max papers (but with 999999 it won't happen)
            if len(new_paper_ids) >= max_papers_per_round:
                break

            # Choose initiator - prefer idle agents
            idle_agents = [agent for agent in available_agents if agent.is_idle()]

            if idle_agents:
                initiator = random.choice(idle_agents)
            else:
                # If no idle agents, take any available
                initiator = random.choice(available_agents)

            clique = self._form_single_clique(
                initiator, available_agents, lambda_k, max_clique_size
            )

            if clique and len(clique) >= 2:
                paper_id = self._create_paper_from_clique(clique)
                new_paper_ids.append(paper_id)
            else:
                # If we couldn't create a clique, try with another initiator
                # But give up after a few attempts to prevent infinite loop
                if len([a for a in available_agents if a not in [initiator]]) < 2:
                    break  # Not enough other researchers

        return new_paper_ids

    def _form_single_clique(self,
                            initiator: Agent,
                            available_agents: List[Agent],
                            lambda_k: float,
                            max_clique_size: int) -> Optional[Set[int]]:
        """
        Form a single clique starting from an initiator using exploration/exploitation.
        Implements the iterative recruitment algorithm described in the paper.

        Args:
            initiator: Starting agent (seed author)
            available_agents: List of agents with capacity
            lambda_k: Poisson parameter for size
            max_clique_size: Maximum size (K in the paper)

        Returns:
            Set of agent IDs in the clique, or None if failed
        """
        # Sample target clique size as per paper: |K_m| = min{max(X,2), K}
        X = np.random.poisson(lambda_k)
        target_size = min(max(X, 2), max_clique_size)

        # Ensure we don't exceed available agents
        target_size = min(target_size, len(available_agents))

        if target_size < 2:
            return None

        # Initialize clique with seed author
        clique = {initiator.get_id()}

        # Keep track of who is currently recruiting (focal author)
        focal_author = initiator

        # Track backtracking attempts to avoid infinite loops
        backtrack_attempts = 0
        max_backtrack = len(available_agents)

        # Iterative recruitment until target size reached
        while len(clique) < target_size:
            # Focal author chooses next collaborator
            if random.random() < focal_author.exploration_rate:
                # Exploration: select from all reachable agents based on path strength
                next_agent_id = self._select_by_exploration(
                    focal_author, clique, available_agents
                )
            else:
                # Exploitation: select from immediate neighbors
                next_agent_id = self._select_by_exploitation(
                    focal_author, clique, available_agents
                )

            if next_agent_id is not None:
                # Successfully recruited a new member
                clique.add(next_agent_id)
                # New member becomes focal author for next recruitment
                focal_author = self.get_by_id(next_agent_id)
                backtrack_attempts = 0  # Reset backtrack counter
            else:
                # No feasible candidates - need to backtrack
                if len(clique) == 1 or backtrack_attempts >= max_backtrack:
                    # Cannot backtrack further or too many attempts
                    return None if len(clique) < 2 else clique

                # Backtrack to a previous clique member
                clique_list = list(clique)
                # Remove current focal from consideration and pick another
                remaining = [aid for aid in clique_list if aid != focal_author.get_id()]
                if remaining:
                    focal_author = self.get_by_id(random.choice(remaining))
                    backtrack_attempts += 1
                else:
                    return None

        return clique

    def _select_by_exploration(self,
                               selector: Agent,
                               current_clique: Set[int],
                               available_agents: List[Agent]) -> Optional[int]:
        """
        Select collaborator by exploration (considering all reachable agents).
        Implements the formula from the paper: Pr(j|exploration,i) = d_G(i,j) / Σ_k d_G(i,k)

        Args:
            selector: Selecting agent (focal author)
            current_clique: Current clique members
            available_agents: Available agents

        Returns:
            Selected agent ID or None
        """
        selector_id = selector.get_id()

        # Get all reachable agents with their path strengths
        reachable = self.network.get_reachable_agents(selector_id)

        # Filter for available agents not already in clique
        candidates = {}
        for agent_id, strength in reachable.items():
            agent = self.get_by_id(agent_id)
            if agent and agent in available_agents and agent_id not in current_clique:
                candidates[agent_id] = strength

        if not candidates:
            return None

        # Calculate total strength (denominator in the paper's formula)
        total_strength = sum(candidates.values())
        if total_strength == 0:
            return None

        # Calculate selection probabilities as per paper: d_G(i,j) / Σ_k d_G(i,k)
        probabilities = {aid: strength / total_strength
                         for aid, strength in candidates.items()}

        # Sample from probability distribution
        agent_ids = list(probabilities.keys())
        probs = list(probabilities.values())

        # Ensure probabilities sum to 1 (handle numerical errors)
        probs = np.array(probs)
        probs = probs / probs.sum()

        return np.random.choice(agent_ids, p=probs)

    def _select_by_exploitation(self,
                                selector: Agent,
                                current_clique: Set[int],
                                available_agents: List[Agent]) -> Optional[int]:
        """
        Select collaborator by exploitation (from immediate neighbors).

        Args:
            selector: Selecting agent
            current_clique: Current clique members
            available_agents: Available agents

        Returns:
            Selected agent ID or None
        """
        selector_id = selector.get_id()
        neighbors = self.network.get_neighbors(selector_id)

        # Filter for available neighbors not already in clique
        candidates = []
        weights = []

        for neighbor_id in neighbors:
            agent = self.get_by_id(neighbor_id)
            if agent and agent in available_agents and neighbor_id not in current_clique:
                candidates.append(neighbor_id)
                weights.append(self.network.get_friendship_strength(selector_id, neighbor_id))

        if not candidates:
            return None

        if sum(weights) == 0:
            # Uniform selection if all weights are 0
            return random.choice(candidates)

        # Select proportionally to friendship weight
        probabilities = np.array(weights) / sum(weights)
        return np.random.choice(candidates, p=probabilities)

    def _create_paper_from_clique(self, clique: Set[int]) -> int:
        """
        Create a new paper collaboration from a clique.

        Args:
            clique: Set of agent IDs

        Returns:
            Paper ID
        """
        # Register clique in network
        paper_id = self.network.create_clique(clique)

        # Determine paper duration (8-88 weeks, uniform distribution)
        duration = random.randint(8, 88)

        # Create Paper object with default parameters for utility reduction factors
        paper = Paper(paper_id, clique, duration,
                     max_reduce_factor=0.2,
                     max_initial_reduce=0.25)

        # Register paper with each agent
        for agent_id in clique:
            agent = self.get_by_id(agent_id)
            utilities = paper.author_utilities[agent_id]
            agent.join_paper(paper_id, utilities['finish'], utilities['positions'])

        # Add to active papers
        self.active_papers[paper_id] = paper
        return paper_id

    def step_all_papers(self) -> Dict:
        """
        Execute one time step for all active papers.

        Returns:
            Dictionary with step results for all papers
        """
        step_results = {}
        completed_this_step = []
        terminated_this_step = []

        # Step each active paper
        for paper_id, paper in list(self.active_papers.items()):
            result = paper.step(self)
            step_results[paper_id] = result

            # Check paper status
            if result['status'] == 'completed':
                completed_this_step.append(paper_id)
            elif result['status'] == 'terminated':
                terminated_this_step.append(paper_id)

        # Handle completed papers
        for paper_id in completed_this_step:
            self._handle_paper_completion(paper_id)

        # Handle terminated papers
        for paper_id in terminated_this_step:
            self._handle_paper_termination(paper_id)

        return step_results

    def _handle_paper_completion(self, paper_id: int):
        """
        Handle successful paper completion.

        Args:
            paper_id: Completed paper ID
        """
        paper = self.active_papers[paper_id]

        # Update agent utilities
        author_list = paper.get_author_list()
        for position, agent_id in enumerate(author_list):
            agent = self.get_by_id(agent_id)
            # Pass time_elapsed (weeks the paper took) and the discount rate
            agent.update_cumulative_utility(
                paper_id,
                position,
                time_elapsed=paper.current_week,
                discount_rate=self.discount_rate
            )
            agent.leave_paper(paper_id)

        # Update network (strengthen friendships)
        self.network.update_friendship_success(paper_id)
        self.network.remove_clique(paper_id)

        # Move to completed papers list
        self.completed_papers.append(paper)
        del self.active_papers[paper_id]

    def _handle_paper_termination(self, paper_id: int):
        """
        Handle paper termination due to ultimatum.

        Args:
            paper_id: Terminated paper ID
        """
        paper = self.active_papers[paper_id]

        # Find terminating agent from ultimatum history
        terminating_agent = None
        for ultimatum in reversed(paper.ultimatum_history):
            if ultimatum['outcome'] == 'terminated':
                terminating_agent = ultimatum['agent_id']
                break

        # Update agents (remove from current papers)
        for agent_id in paper.author_ids:
            agent = self.get_by_id(agent_id)
            agent.leave_paper(paper_id)

        # Update network if terminating agent found
        if terminating_agent:
            self.network.update_friendship_termination(
                paper_id, terminating_agent, paper.contributions
            )

        self.network.remove_clique(paper_id)

        # Move to terminated papers list
        self.terminated_papers.append(paper)
        del self.active_papers[paper_id]

    def get_statistics(self) -> Dict:
        """
        Get population and collaboration statistics.

        Returns:
            Dictionary with various statistics
        """
        stats = {
            'n_agents': len(self.agents),
            'n_active_papers': len(self.active_papers),
            'n_completed_papers': len(self.completed_papers),
            'n_terminated_papers': len(self.terminated_papers),
            'completion_rate': len(self.completed_papers) /
                               (len(self.completed_papers) + len(self.terminated_papers))
            if (self.completed_papers or self.terminated_papers) else 0,
            'avg_agent_utility': np.mean([agent.total_utility for agent in self.agents]),
            'agent_capacities': [len(agent.current_papers) for agent in self.agents],
            'network_stats': self.network.get_network_stats()
        }

        return stats