# library imports
import numpy as np
import random
from typing import List, Set, Dict, Tuple, Optional

# project imports
from agent import Agent
from network import Network
from paper import Paper
from utils import Utils

# ============================================
# GLOBAL CONFIGURATION PARAMETERS
# ============================================
# Modify these values to experiment with different scenarios

# UTILITY PARAMETERS
UTILITY_FACTOR = 5.0  # Multiply utility ranges by this (1-5)
UTILITY_FINISH_MIN_BASE = 10.0  # Base minimum utility from finishing
UTILITY_FINISH_MAX_BASE = 100.0  # Base maximum utility from finishing

# POSITION UTILITY PARAMETERS
POSITION_UTILITY_FACTOR = 4.0  # Multiply position utilities by this (1-5)
POSITION_MAX_INITIAL_REDUCE = 0.25  # How much first position can be reduced
POSITION_MAX_REDUCE_FACTOR = 0.2  # Reduction factor for subsequent positions

# DISCOUNT PARAMETERS
DEFAULT_DISCOUNT_RATE = 0.05  # Default discount rate (0.01-0.1)


# Smaller values (0.01) = less discounting = agents wait longer to ultimatum
# Larger values (0.1) = more discounting = agents ultimatum earlier

# ============================================


class Population:
    """
    Extended population class managing agents and network-based collaborations.
    """

    def __init__(self, agents: List[Agent], network: Network, discount_rate: float = None, cfg=None):
        """
        Initialize population with agents and network.

        Args:
            agents: List of agents
            network: Network object managing friendships and collaborations
            discount_rate: Discount rate for time-based utility discounting
        """
        self.agents = agents
        self.network = network
        self.n_agents = len(agents)
        self.agent_dict = {agent.get_id(): agent for agent in agents}
        self.discount_rate = discount_rate if discount_rate is not None else DEFAULT_DISCOUNT_RATE

        # Revision options (sim_config.SimConfig); None = behaviour of the submitted code
        self.cfg = cfg
        self.current_step = 0          # global week counter, advanced by step_all_papers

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
                                 discount_rate: float = None) -> 'Population':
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
        # Use global default if not specified
        if discount_rate is None:
            discount_rate = DEFAULT_DISCOUNT_RATE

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
            population._form_initial_cliques(lambda_clique, max_clique_size)

        return population

    def _form_initial_cliques(self, lambda_clique: float, max_clique_size: int):
        """
        Form initial collaboration cliques. Start with about 80% of agents in cliques
        to leave room for dynamic formation.

        Args:
            lambda_clique: Poisson parameter for clique sizes
            max_clique_size: Maximum allowed clique size
        """
        # Start with 80% of agents in initial cliques
        n_agents_to_assign = int(len(self.agents) * 0.8)

        # Track which agents have been assigned to cliques
        all_agent_ids = list(range(1, len(self.agents) + 1))
        random.shuffle(all_agent_ids)  # Randomize who starts in cliques

        agents_to_assign = set(all_agent_ids[:n_agents_to_assign])
        unassigned_agents = set(agents_to_assign)
        initial_paper_ids = []

        while unassigned_agents:
            # Pick a random unassigned agent as initiator
            initiator_id = random.choice(list(unassigned_agents))
            initiator = self.get_by_id(initiator_id)

            # Determine clique size
            X = np.random.poisson(lambda_clique)
            target_size = min(max(X, 2), max_clique_size, len(unassigned_agents))

            if target_size < 2 and len(unassigned_agents) == 1:
                # Last agent alone - add to a random existing clique if possible
                if initial_paper_ids:
                    # Pick a random paper that hasn't reached max size
                    for paper_id in random.sample(initial_paper_ids, len(initial_paper_ids)):
                        paper = self.active_papers[paper_id]
                        if len(paper.author_ids) < max_clique_size:
                            # Add this agent to the paper
                            paper.author_ids.add(initiator_id)
                            new_size = len(paper.author_ids)

                            # First create the utilities for the new agent with GLOBAL FACTORS
                            finish_utility = np.random.uniform(
                                UTILITY_FINISH_MIN_BASE * UTILITY_FACTOR,
                                UTILITY_FINISH_MAX_BASE * UTILITY_FACTOR
                            )
                            paper.author_utilities[initiator_id] = {
                                'finish': finish_utility,
                                'positions': []  # Will be set below
                            }

                            # Update position utilities for ALL agents in this paper
                            for agent_id in paper.author_ids:
                                agent = self.get_by_id(agent_id)
                                # Regenerate position utilities for the new size with GLOBAL FACTORS
                                paper.author_utilities[agent_id]['positions'] = [
                                    (POSITION_UTILITY_FACTOR - random.random() * POSITION_MAX_INITIAL_REDUCE) /
                                    (i + 1 + random.random() * POSITION_MAX_REDUCE_FACTOR)
                                    for i in range(new_size)
                                ]
                                # Update agent's utilities
                                if agent_id == initiator_id:
                                    # New agent needs full initialization
                                    agent.join_paper(paper_id,
                                                     paper.author_utilities[agent_id]['finish'],
                                                     paper.author_utilities[agent_id]['positions'])
                                    paper.contributions[agent_id] = 0.0
                                    paper.chicken_contributions[agent_id] = 0.0
                                else:
                                    # Existing agents just need updated position utilities
                                    agent.utilities_by_paper[paper_id]['positions'] = paper.author_utilities[agent_id][
                                        'positions']

                            unassigned_agents.remove(initiator_id)
                            break
                break

            # Build clique starting with initiator
            clique = {initiator_id}
            unassigned_agents.remove(initiator_id)

            # Add more members - only from the agents we want to assign initially
            available_for_clique = [aid for aid in unassigned_agents if aid in agents_to_assign]

            while len(clique) < target_size and available_for_clique:
                # For initial cliques, use a simpler selection:
                # 50% chance to pick based on friendship, 50% random
                if random.random() < 0.5 and len(clique) > 0:
                    # Try to pick someone connected to current clique members
                    candidates_with_weights = []
                    for candidate_id in available_for_clique:
                        max_friendship = 0
                        for member_id in clique:
                            friendship = self.network.get_friendship_strength(member_id, candidate_id)
                            max_friendship = max(max_friendship, friendship)
                        if max_friendship > 0:
                            candidates_with_weights.append((candidate_id, max_friendship))

                    if candidates_with_weights:
                        # Select proportionally to friendship
                        candidates, weights = zip(*candidates_with_weights)
                        probabilities = np.array(weights) / sum(weights)
                        selected_id = np.random.choice(candidates, p=probabilities)
                    else:
                        # No friends available, pick randomly
                        selected_id = random.choice(available_for_clique)
                else:
                    # Random selection
                    selected_id = random.choice(available_for_clique)

                clique.add(selected_id)
                unassigned_agents.discard(selected_id)
                available_for_clique.remove(selected_id)

            # Create paper from this clique
            if len(clique) >= 2:
                paper_id = self._create_paper_from_clique(clique)
                initial_paper_ids.append(paper_id)

        n_agents_in_cliques = sum(len(self.active_papers[pid].author_ids) for pid in initial_paper_ids)
        n_agents_free = len(self.agents) - n_agents_in_cliques

        print(
            f"Initialized {n_agents_in_cliques} agents (out of {len(self.agents)}) into {len(initial_paper_ids)} initial collaboration cliques")
        print(f"Free agents available for new collaborations: {n_agents_free}")
        print(f"Initial clique sizes: {[len(self.active_papers[pid].author_ids) for pid in initial_paper_ids]}")

    def form_new_cliques(self,
                         lambda_k: float = 3.0,
                         max_clique_size: int = 6,
                         min_papers_per_round: int = 1,
                         max_papers_per_round: int = 999999) -> List[int]:
        """
        Form new collaboration cliques - as many as possible from available agents.
        New papers are always initiated by idle agents (agents with no active papers).
        If there are no idle agents, no new papers are formed in this round.
        """
        new_paper_ids = []
        consecutive_failures = 0  # Track consecutive failures
        max_consecutive_failures = 10  # Give up after 10 failed attempts

        # Agents that still have capacity for additional papers, and the idle ones among them
        # (both in self.agents order). They are built once and then updated incrementally:
        # only the members of a newly created paper change state (join_paper adds a paper),
        # so removing those who lost capacity / stopped being idle gives exactly the lists a
        # full rescan would produce, in the same order.
        available_agents = [agent for agent in self.agents if agent.can_join_new_paper()]
        idle_agents = [agent for agent in available_agents if agent.is_idle()]

        # Continue creating cliques as long as there are available researchers
        while True:
            # Need at least 2 agents for a paper
            if len(available_agents) < 2:
                break

            # Stop if we reached max papers
            if len(new_paper_ids) >= max_papers_per_round:
                break

            # Choose initiator - MUST be idle (no active papers)
            # If there are no idle agents left, we stop forming new cliques this round
            if not idle_agents:
                break

            initiator = random.choice(idle_agents)

            clique = self._form_single_clique(
                initiator, available_agents, lambda_k, max_clique_size
            )

            if clique and len(clique) >= 2:
                paper_id = self._create_paper_from_clique(clique)
                new_paper_ids.append(paper_id)
                consecutive_failures = 0  # Reset failure counter on success
                for member_id in clique:
                    member = self.get_by_id(member_id)
                    if member in available_agents and not member.can_join_new_paper():
                        available_agents.remove(member)
                    if member in idle_agents and not member.is_idle():
                        idle_agents.remove(member)
            else:
                consecutive_failures += 1
                # If we've failed too many times in a row, give up
                if consecutive_failures >= max_consecutive_failures:
                    break  # Stop trying to create papers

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

        # Set view of the available agents for O(1) membership tests
        # (Agent has no __eq__/__hash__ override, so set membership == list membership).
        available_set = set(available_agents)
        available_ids = {a.get_id() for a in available_set}

        # Iterative recruitment until target size reached
        while len(clique) < target_size:
            # Optional cross-component exploration (R1#10); no RNG draw when disabled
            if self.cfg is not None and self.cfg.eps_cross > 0 and np.random.random() < self.cfg.eps_cross:
                next_agent_id = self._select_cross_component(focal_author, clique, available_set)
                if next_agent_id is not None:
                    clique.add(next_agent_id)
                    focal_author = self.get_by_id(next_agent_id)
                    backtrack_attempts = 0
                    continue
            # Focal author chooses next collaborator
            if random.random() < focal_author.exploration_rate:
                # Exploration: select from all reachable agents based on path strength
                next_agent_id = self._select_by_exploration(
                    focal_author, clique, available_set, available_ids
                )
            else:
                # Exploitation: select from immediate neighbors
                next_agent_id = self._select_by_exploitation(
                    focal_author, clique, available_set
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
                               available_agents: List[Agent],
                               available_ids: Optional[Set[int]] = None) -> Optional[int]:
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
        if not isinstance(available_agents, (set, frozenset)):
            available_agents = set(available_agents)

        # Get all reachable agents with their path strengths
        reachable = self.network.get_reachable_agents(selector_id)

        # Filter for available agents not already in clique (same order as `reachable`)
        if available_ids is None:
            available_ids = {a.get_id() for a in available_agents}
        candidates = {aid: s for aid, s in reachable.items()
                      if aid in available_ids and aid not in current_clique}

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

    def _select_cross_component(self, selector: Agent, current_clique: Set[int], available_agents) -> Optional[int]:
        """Uniformly pick an available researcher OUTSIDE the selector's connected component."""
        selector_id = selector.get_id()
        own_component = set(self.network.get_reachable_agents_prefix(selector_id, len(self.network.friendship_graph)))
        own_component.add(selector_id)
        candidates = [a.get_id() for a in self.agents
                      if a in available_agents and a.get_id() not in own_component
                      and a.get_id() not in current_clique]
        if not candidates:
            return None
        return candidates[np.random.randint(len(candidates))]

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
        if not isinstance(available_agents, (set, frozenset)):
            available_agents = set(available_agents)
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
        if self.cfg is not None:
            duration = random.randint(self.cfg.duration_min, self.cfg.duration_max)
        else:
            duration = random.randint(8, 88)

        # Create Paper object with global parameters for utility reduction factors
        paper = Paper(paper_id, clique, duration,
                      max_reduce_factor=POSITION_MAX_REDUCE_FACTOR,
                      max_initial_reduce=POSITION_MAX_INITIAL_REDUCE)

        # Override Paper's utility generation with our global factors
        for agent_id in clique:
            # Get agent FIRST (otherwise 'agent' is undefined)
            agent = self.get_by_id(agent_id)
            if agent is None:
                print(f"Warning: Agent id {agent_id} not found, skipping")
                continue

            # Check capacity
            if not agent.can_join_new_paper():
                print(f"Warning: Agent {agent.get_id()} at capacity, skipping")
                continue

            # Generate utilities with GLOBAL FACTORS
            finish_utility = np.random.uniform(
                UTILITY_FINISH_MIN_BASE * UTILITY_FACTOR,
                UTILITY_FINISH_MAX_BASE * UTILITY_FACTOR
            )
            position_utilities = self._position_utilities(agent, len(clique))

            paper.author_utilities[agent_id] = {
                'finish': finish_utility,
                'positions': position_utilities
            }

            # Register paper with agent
            agent.join_paper(paper_id, finish_utility, position_utilities)

            # Initialize contributions
            paper.contributions[agent_id] = 0.0
            paper.chicken_contributions[agent_id] = 0.0

        # Add to active papers
        paper.step_created = self.current_step
        self.active_papers[paper_id] = paper
        return paper_id

    def _position_utilities(self, agent: Agent, n_positions: int) -> List[float]:
        """
        Authorship-position utilities of `agent` for a paper with n_positions authors.
        "smooth" (default): (a - r*0.25) / (j + r'*0.2), j = 1..n, decreasing and convex.
        "top2" (R1#11-12): two key roles carry most credit: a*(k1, k2, k3, k3, ...).
        """
        regime = "smooth"
        if self.cfg is not None:
            regime = getattr(agent, 'credit_type', None) or self.cfg.credit_regime
        if regime == "paper":
            # Sec. 3.1: u1(j) = (1 - eta) / (j + xi), j = 1..n, eta ~ U[eta_min, eta_max] per author and paper
            eta = np.random.uniform(self.cfg.eta_min, self.cfg.eta_max)
            return [(1.0 - eta) / (j + self.cfg.xi) for j in range(1, n_positions + 1)]
        if regime == "top2":
            k1, k2, k3 = self.cfg.key_roles
            return [POSITION_UTILITY_FACTOR * (k1 if i == 0 else k2 if i == 1 else k3)
                    for i in range(n_positions)]
        return [
            (POSITION_UTILITY_FACTOR - random.random() * POSITION_MAX_INITIAL_REDUCE) /
            (i + 1 + random.random() * POSITION_MAX_REDUCE_FACTOR)
            for i in range(n_positions)
        ]

    def step_all_papers(self, drl_integrator=None) -> Dict:
        """
        Advance all active papers by one step.

        Args:
            drl_integrator: Optional DRL integrator for strategic decisions

        Returns:
            Dictionary mapping paper_id to step results
        """
        results = {}
        papers_to_complete = []
        papers_to_terminate = []

        for paper_id, paper in list(self.active_papers.items()):
            # Pass DRL integrator to paper step
            step_result = paper.step(self, drl_integrator=drl_integrator)
            results[paper_id] = step_result

            # Withdrawn ultimatum weakens the withdrawing author's ties to the team (Sec. 2.2)
            if (self.cfg is not None and self.cfg.apply_withdraw_penalty and step_result.get('ultimatum')
                    and step_result['ultimatum'].get('outcome') == 'withdrawn'):
                self.network.update_friendship_withdraw(paper_id, step_result['ultimatum']['agent_id'])

            if step_result.get('status') == 'completed':
                papers_to_complete.append(paper_id)
            elif step_result.get('status') == 'terminated':
                papers_to_terminate.append(paper_id)

        # Handle completed papers
        for paper_id in papers_to_complete:
            paper = self.active_papers.pop(paper_id)
            paper.step_finished = self.current_step
            self.completed_papers.append(paper)
            self.network.update_friendship_success(paper_id)

            for author_id in paper.author_ids:
                agent = self.get_by_id(author_id)
                agent.leave_paper(paper_id)

                if hasattr(agent, 'active_paper_ids') and paper_id in agent.active_paper_ids:
                    agent.active_paper_ids.remove(paper_id)

            # Update agent utilities
            final_results = paper.get_final_results()
            rho = self.cfg.rho_per_step if self.cfg is not None else 0.0
            for author_id, utility_info in final_results.get('utilities', {}).items():
                agent = self.get_by_id(author_id)
                if rho > 0:
                    # Discounted utility (Sec. 2.3): u0*u1 / (1+rho)^t_m
                    agent.total_utility += utility_info['utility'] / (1.0 + rho) ** self.current_step
                else:
                    agent.total_utility += utility_info['utility']
                agent.total_utility_undiscounted = getattr(agent, 'total_utility_undiscounted', 0.0) + utility_info['utility']
                agent.papers_completed = getattr(agent, 'papers_completed', 0) + 1

        # Handle terminated papers
        for paper_id in papers_to_terminate:
            paper = self.active_papers.pop(paper_id)
            paper.step_finished = self.current_step
            self.terminated_papers.append(paper)

            # Remove from agent's active papers list
            for author_id in paper.author_ids:
                agent = self.get_by_id(author_id)
                agent.leave_paper(paper_id)

                if hasattr(agent, 'active_paper_ids') and paper_id in agent.active_paper_ids:
                    agent.active_paper_ids.remove(paper_id)
                # (destruction count is updated once, below; it used to be incremented twice)

            # Update network on termination
            if paper.ultimatum_history:
                last_ultimatum = paper.ultimatum_history[-1]
                if last_ultimatum.get('outcome') == 'terminated':
                    terminating_agent = last_ultimatum.get('terminating_agent')
                    contributions = {
                        aid: paper.contributions[aid] + paper.chicken_contributions[aid]
                        for aid in paper.author_ids
                    }
                    self.network.update_friendship_termination(
                        paper_id, terminating_agent, contributions
                    )

            # Update agent destruction counts
            for author_id in paper.author_ids:
                agent = self.get_by_id(author_id)
                agent.papers_destroyed += 1

            self.network.remove_clique(paper_id)   # team no longer active

        for paper_id in papers_to_complete:
            self.network.remove_clique(paper_id)   # team no longer active (after the success update)

        self.current_step += 1
        return results

    def get_by_id(self, agent_id: int):
        """Get agent by ID (O(1) lookup via agent_dict; same result as a linear scan since IDs are unique)."""
        return self.agent_dict.get(agent_id)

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
                time_elapsed=paper.duration_weeks-paper.current_week,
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
            'network_stats': self.network.get_network_stats(),
            'current_discount_rate': self.discount_rate,
            'current_utility_factor': UTILITY_FACTOR,
            'current_position_factor': POSITION_UTILITY_FACTOR
        }

        return stats