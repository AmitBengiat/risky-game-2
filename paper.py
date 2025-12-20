# library imports
import numpy as np
from typing import Dict, List, Set, Optional
import random

# project imports
from agent import Agent
from utils import Utils


class Paper:
    """
    Represents a single academic paper collaboration.
    """

    def __init__(self,
                 paper_id: int,
                 author_ids: Set[int],
                 duration_weeks: int,
                 max_reduce_factor: float = 0.2,
                 max_initial_reduce: float = 0.25):
        """
        Initialize a paper collaboration.

        Args:
            paper_id: Unique identifier for the paper
            author_ids: Set of author agent IDs
            duration_weeks: Expected duration in weeks
            max_reduce_factor: Maximum factor for position utility reduction (default 0.2)
            max_initial_reduce: Maximum initial reduction for first position (default 0.25, i.e., 1/4)
        """
        self.paper_id = paper_id
        self.author_ids = set(author_ids)
        self.duration_weeks = duration_weeks
        self.current_week = 0
        self.is_completed = False
        self.is_terminated = False
        self.max_reduce_factor = max_reduce_factor
        self.max_initial_reduce = max_initial_reduce

        # Track contributions
        self.contributions: Dict[int, float] = {aid: 0.0 for aid in author_ids}
        self.chicken_contributions: Dict[int, float] = {aid: 0.0 for aid in author_ids}

        # Track author utilities
        self.author_utilities: Dict[int, Dict] = {}

        # Track ultimatum history
        self.ultimatum_history = []

        # Initialize utilities for each author
        self._initialize_utilities()

    def _initialize_utilities(self):
        """Initialize utility functions for each author."""
        n_authors = len(self.author_ids)

        for author_id in self.author_ids:
            # Utility from finishing the paper
            utility_finish = np.random.uniform(10, 100)

            # Position utilities (decreasing with position)
            reduce_factor = random.random() * self.max_reduce_factor
            initial_reduce = random.random() * self.max_initial_reduce
            position_utilities = [
                1 / (  1 + i*reduce_factor)
                for i in range(n_authors)
            ]

            self.author_utilities[author_id] = {
                'finish': utility_finish,
                'positions': position_utilities
            }

    def get_author_list(self, with_contributions: bool = False) -> List[int]:
        """
        Get current author list ordered by contribution.

        Args:
            with_contributions: If True, also return contribution values

        Returns:
            List of author IDs ordered by contribution (highest first)
            If with_contributions=True, returns (contributions, author_ids)
        """
        # Calculate total contributions (regular + chicken game adjustments)
        total_contributions = [
            (self.contributions[aid] + self.chicken_contributions[aid], aid)
            for aid in self.author_ids
        ]
        # Sort by contribution (descending)
        total_contributions.sort(key=lambda x: x[0], reverse=True)

        if with_contributions:
            return [c[0] for c in total_contributions], [c[1] for c in total_contributions]
        return [c[1] for c in total_contributions]

    def step(self, population) -> Dict:
        """
        Execute one week of the paper collaboration.

        Args:
            population: The population object containing all agents

        Returns:
            Dictionary with step results including any ultimatum events
        """
        # Check if paper is already finished
        if self.is_completed or self.is_terminated:
            return {'status': 'finished'}

        self.current_week += 1
        step_result = {
            'week': self.current_week,
            'contributions': {},
            'ultimatum': None,
            'drl_decisions': []  # NEW: collect DRL transitions here
        }

        # Each author contributes to the paper
        for author_id in self.author_ids:
            agent = population.get_by_id(author_id)
            contribution = agent.contribute_to_paper(self.paper_id)
            self.contributions[author_id] += contribution
            step_result['contributions'][author_id] = contribution

        # Check if paper is ready for submission
        if self.current_week >= self.duration_weeks:
            self.is_completed = True
            step_result['status'] = 'completed'
            return step_result

        # Handle potential ultimatum games
        author_list = self.get_author_list()
        ultimatum_result = self._handle_ultimatums(population, author_list)

        if ultimatum_result:
            step_result['ultimatum'] = ultimatum_result

            if ultimatum_result['outcome'] == 'terminated':
                self.is_terminated = True
                step_result['status'] = 'terminated'
            elif ultimatum_result['outcome'] == 'accepted':
                # Update chicken contributions to reflect new positions
                agent_id = ultimatum_result['agent_id']
                position = ultimatum_result['position']
                added_value = self._calculate_chicken_contribution(
                    author_list, agent_id, position
                )
                self.chicken_contributions[agent_id] += added_value

        # At this stage:
        # - If the paper was completed: we already returned earlier.
        # - If there was an ultimatum 'terminated': we already have status='terminated'.
        # - Otherwise: the paper simply continues → 'ongoing'.
        if 'status' not in step_result:
            step_result['status'] = 'ongoing'

        # Attach DRL decisions collected during this step (if any)
        step_result["drl_decisions"] = getattr(population, "_last_drl_decisions", [])
        # Reset buffer for next step
        population._last_drl_decisions = []

        return step_result

    def _handle_ultimatums(self, population, author_list: List[int]) -> Optional[Dict]:
        """
        Handle potential ultimatum games.

        Args:
            population: Population object
            author_list: Current author ordering

        Returns:
            Dictionary with ultimatum results or None if no ultimatum
        """

        # Randomly order authors for ultimatum consideration
        random_order = list(self.author_ids)
        random.shuffle(random_order)

        for author_id in random_order:
            agent = population.get_by_id(author_id)

            # Check if agent wants to issue an ultimatum
            # ----------------------------
            # DRL gate: decide raise / not raise BEFORE running the greedy rule
            # ----------------------------
            drl_agent = getattr(population, "drl_agent", None)
            is_training = bool(getattr(population, "drl_training", False))

            state_pre = None
            action = None

            if drl_agent is not None:
                # We only want DRL to control "Strategic" agents.
                # We avoid importing StrategicAgent here to prevent circular imports.
                # So we use a duck-typing flag: integrator should set agent.is_strategic = True for StrategicAgent.
                if getattr(agent, "is_strategic", False) is True:
                    author_list_pre = author_list  # already computed
                    state_pre = drl_agent.extract_state_features(
                        agent, self, population, population.network, author_list_pre
                    )
                    action = drl_agent.select_action(state_pre, "raise", training=is_training)

                    if action == 0:
                        # Store a "no raise" transition (reward 0 for now)
                        population._last_drl_decisions.append({
                            "agent_id": author_id,
                            "decision_type": "raise",
                            "state": state_pre,
                            "action": 0,
                            "reward": 0.0,
                            "next_state": state_pre,
                            "done": False,
                            "outcome": "no_raise"
                        })
                        continue  # do NOT attempt ultimatum for this author

            # If not strategic or no DRL agent: fallback to original greedy logic
            desired_position = agent.eval_chicken_for_paper(
                self.paper_id, author_list, population
            )

            if desired_position != Agent.NO_GAME_VAL:
                # Agent issues ultimatum
                ultimatum_result = {
                    'agent_id': author_id,
                    'current_position': author_list.index(author_id),
                    'desired_position': desired_position,
                    'week': self.current_week
                }

                # Calculate new author list if ultimatum is accepted
                new_author_list = Utils.author_list_after_chicken(
                    author_list, author_id, desired_position
                )

                # Check if all other authors accept
                all_accept = True
                responses = []

                for other_id in self.author_ids:
                    if other_id != author_id:
                        other_agent = population.get_by_id(other_id)
                        accepts = other_agent.would_accept_chicken_for_paper(
                            self.paper_id, author_list, new_author_list,
                            paper=self, population=population
                        )

                        responses.append((other_id, accepts))
                        if not accepts:
                            all_accept = False
                            break

                ultimatum_result['responses'] = responses

                if all_accept:
                    # Ultimatum accepted by all
                    ultimatum_result['outcome'] = 'accepted'
                    ultimatum_result['position'] = desired_position
                else:
                    # Ultimatum rejected - agent decides to withdraw or maintain
                    withdraws = agent.decide_withdraw_chicken_for_paper(
                        self.paper_id, author_list,
                        paper=self, population=population
                    )

                    if withdraws:
                        # Agent withdraws ultimatum, paper continues
                        ultimatum_result['outcome'] = 'withdrawn'
                    else:
                        # Agent maintains ultimatum, paper is terminated
                        ultimatum_result['outcome'] = 'terminated'
                        ultimatum_result['terminating_agent'] = author_id

                # Record ultimatum in history
                self.ultimatum_history.append(ultimatum_result)

                # ----------------------------
                # DRL transition for action=1 (raised)
                # ----------------------------
                if drl_agent is not None and getattr(agent, "is_strategic", False) is True and state_pre is not None:
                    outcome = ultimatum_result["outcome"]

                    # reward: same simple mapping you currently use in train_drl.py
                    if outcome == "accepted":
                        reward = 10.0
                    elif outcome == "withdrawn":
                        reward = -5.0
                    elif outcome == "terminated":
                        reward = -50.0
                    else:
                        reward = 0.0

                    # next_state: recompute after the ultimatum outcome is applied
                    author_list_post = self.get_author_list()
                    state_post = drl_agent.extract_state_features(
                        agent, self, population, population.network, author_list_post
                    )

                    population._last_drl_decisions.append({
                        "agent_id": author_id,
                        "decision_type": "raise",
                        "state": state_pre,
                        "action": 1,
                        "reward": reward,
                        "next_state": state_post,
                        "done": (outcome == "terminated"),
                        "outcome": outcome
                    })

                return ultimatum_result

        return None

    def _calculate_chicken_contribution(self,
                                        author_list: List[int],
                                        chicken_agent: int,
                                        new_position: int) -> float:
        """
        Calculate contribution adjustment from successful chicken game.

        Args:
            author_list: Current author ordering
            chicken_agent: Agent who played chicken
            new_position: New desired position

        Returns:
            Contribution adjustment value
        """
        current_position = author_list.index(chicken_agent)
        contributions_list = [self.contributions[aid] for aid in author_list]

        # Need to match contribution of author at desired position
        target_contribution = contributions_list[new_position]
        current_contribution = contributions_list[current_position]

        # Return the difference plus small bonus
        return max(0, target_contribution - current_contribution + 1)

    def get_final_results(self) -> Dict:
        """
        Get final results of the paper.

        Returns:
            Dictionary with final author list, utilities, and statistics
        """
        if not (self.is_completed or self.is_terminated):
            return {'status': 'ongoing'}

        author_list = self.get_author_list()

        results = {
            'paper_id': self.paper_id,
            'status': 'completed' if self.is_completed else 'terminated',
            'duration_weeks': self.current_week,
            'author_list': author_list,
            'contributions': self.contributions.copy(),
            'chicken_contributions': self.chicken_contributions.copy(),
            'total_contributions': {
                aid: self.contributions[aid] + self.chicken_contributions[aid]
                for aid in self.author_ids
            },
            'utilities': {},
            'n_ultimatums': len(self.ultimatum_history),
            'ultimatum_history': self.ultimatum_history.copy()
        }

        # Calculate final utilities if completed successfully
        if self.is_completed:
            for author_id in self.author_ids:
                position = author_list.index(author_id)
                utility_data = self.author_utilities[author_id]
                final_utility = utility_data['finish'] * utility_data['positions'][position]
                results['utilities'][author_id] = {
                    'position': position,
                    'utility': final_utility
                }

        return results