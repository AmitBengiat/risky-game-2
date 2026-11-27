# library imports
import random
import numpy as np
from typing import List, Dict, Optional, Set, Tuple

# project imports
from utils import Utils

# ============================================
# GLOBAL CONFIGURATION PARAMETERS
# ============================================
# Modify these values to experiment with different scenarios

# CONTRIBUTION PARAMETERS
CONTRIBUTION_FACTOR = 2.0  # Multiply contribution ranges by this (1-5)
CONTRIBUTION_MEAN_BASE = 8.0  # Base mean contribution willingness
CONTRIBUTION_STD_BASE = 3.0  # Base standard deviation of contribution
# CHICKEN GAME PARAMETERS
MIN_RELATIVE_GAIN_FOR_ULTIMATUM = 0.05   # require at least +10% utility improvement
PROB_CONSIDER_ULTIMATUM_PER_WEEK = 0.01  # 50% chance to even consider an ultimatum each week
GREEDY_CONTRIB_MODE = "raw"              # "raw" effort units (submitted code) | "share" of the paper total (Eq. 2)



# ============================================


class Agent:
    """
    Extended agent class for network-aware co-authorship model.
    Includes exploration parameter and friendship network awareness.
    """

    # CONSTS #
    NO_GAME_VAL = -1

    # END - CONSTS #

    def __init__(self,
                 id: int,
                 contribute_willing_mean: float,
                 contribute_willing_std: float,
                 exploration_rate: float,
                 max_concurrent_papers: int):
        self.papers_destroyed = 0          # papers this agent co-authored that were destroyed
        self.chicken_attempts = 0          # ultimatums this agent raised
        self.ultimatum_destructions = 0    # papers this agent destroyed by insisting
        self.ultimatums_agreed = 0         # ultimatums of others this agent accepted
        self.ultimatums_refused = 0        # ultimatums of others this agent rejected
        self.ultimatums_withdrawn = 0      # own ultimatums withdrawn after rejection
        self.total_utility = 0
        """
        Initialize an agent with extended parameters.

        Args:
            id: Unique identifier for the agent
            contribute_willing_mean: Mean contribution willingness
            contribute_willing_std: Standard deviation of contribution
            exploration_rate: Probability of exploring new collaborators (0-1)
            max_concurrent_papers: Maximum number of papers agent can work on simultaneously
        """
        self._id = id
        self.contribute_willing_mean = contribute_willing_mean
        self.contribute_willing_std = contribute_willing_std
        self.exploration_rate = exploration_rate
        self.max_concurrent_papers = max_concurrent_papers

        # Track current papers
        self.current_papers: Set[int] = set()

        # Track contributions per paper
        self.contributions_by_paper: Dict[int, float] = {}
        self.chicken_contributions_by_paper: Dict[int, float] = {}

        # Track utilities per paper
        self.utilities_by_paper: Dict[int, Dict] = {}

        # Track total utility across all papers
        self.total_utility = 0.0

    @staticmethod
    def random(id: int,
               agent_count: int,
               exploration_rate_mean: float,
               exploration_rate_std: float) -> 'Agent':
        """
        Generate a random agent with extended parameters.

        Args:
            id: Unique identifier for the agent
            agent_count: Total number of agents in the simulation
            exploration_rate_mean: Mean exploration rate
            exploration_rate_std: Standard deviation of exploration rate
        """
        # Use global configuration for contribution parameters
        contribute_willing_mean = random.random() * CONTRIBUTION_MEAN_BASE * CONTRIBUTION_FACTOR
        contribute_willing_std = random.random() * CONTRIBUTION_STD_BASE * CONTRIBUTION_FACTOR

        exploration_rate = np.clip(np.random.normal(exploration_rate_mean, exploration_rate_std), 0, 1)
        max_concurrent_papers = min(10, np.random.poisson(5) + 1)  # At least 1

        agent = Agent(
            id=id,
            contribute_willing_mean=contribute_willing_mean,
            contribute_willing_std=contribute_willing_std,
            exploration_rate=exploration_rate,
            max_concurrent_papers=max_concurrent_papers
        )

        return agent

    def get_id(self) -> int:
        """Get the agent's ID."""
        return self._id

    def can_join_new_paper(self) -> bool:
        """Check if agent has capacity for another paper."""
        return len(self.current_papers) < self.max_concurrent_papers

    def is_idle(self) -> bool:
        """
        Agent is considered idle if they are not currently working
        on any paper. Used when choosing seeds for new cliques.
        """
        return len(self.current_papers) == 0

    def get_active_papers(self) -> List[int]:
        """
        Get list of paper IDs the agent is currently working on.

        Returns:
            List of paper IDs
        """
        # current_papers is the authoritative set (active_paper_ids was never filled)
        return sorted(self.current_papers)

    def join_paper(self, paper_id: int, utility_finish: float, utility_positions: List[float]):
        """
        Join a new paper collaboration.

        Args:
            paper_id: Unique identifier for the paper
            utility_finish: Utility from finishing this paper
            utility_positions: List of utilities for each position
        """
        if not self.can_join_new_paper():
            raise ValueError(f"Agent {self._id} at maximum capacity")

        self.current_papers.add(paper_id)
        self.contributions_by_paper[paper_id] = 0.0
        self.chicken_contributions_by_paper[paper_id] = 0.0
        self.utilities_by_paper[paper_id] = {
            'finish': utility_finish,
            'positions': utility_positions
        }

    def leave_paper(self, paper_id: int):
        """Remove agent from a paper."""
        if paper_id in self.current_papers:
            self.current_papers.remove(paper_id)
            # Keep historical data for analysis

    def contribute_to_paper(self, paper_id: int) -> float:
        """
        Make contribution to a specific paper.

        Uses a normal distribution to model the variability in agent contributions.
        This reflects real-world scenarios where an agent's contribution varies
        around their mean willingness due to factors like time constraints,
        motivation fluctuations, and competing priorities. The standard deviation
        captures the agent's consistency in contributions.

        Returns:
            The contribution amount (non-negative)
        """
        if paper_id not in self.current_papers:
            return 0.0

        contribution = max(0, np.random.normal(self.contribute_willing_mean, self.contribute_willing_std))
        self.contributions_by_paper[paper_id] += contribution
        return contribution

    def eval_chicken_for_paper(self,
                               paper_id: int,
                               author_list: List[int],
                               population) -> int:
        """
        Decide whether to issue an ultimatum, and to which better position.

        IMPORTANT CHANGE:
        - The agent now decides ONLY based on its OWN potential gain.
        - It NO LONGER "pre-checks" whether all other authors would accept.
          Other authors' acceptance is handled later in Paper._handle_ultimatums.
        """

        # Not on this paper â†’ no game
        if paper_id not in self.current_papers:
            return Agent.NO_GAME_VAL

        # Random gate: in many weeks the agent will not even consider a chicken move
        if random.random() > PROB_CONSIDER_ULTIMATUM_PER_WEEK:
            return Agent.NO_GAME_VAL

        my_position = author_list.index(self._id)
        utilities = self.utilities_by_paper[paper_id]
        finish_utility = utilities['finish']
        pos_utils = utilities['positions']

        current_utility = finish_utility * pos_utils[my_position]

        # Look at all better positions (lower index)
        best_position = Agent.NO_GAME_VAL
        best_gain = 0.0

        for better_position in range(my_position):
            new_utility = finish_utility * pos_utils[better_position]
            gain = new_utility - current_utility

            # Skip if no improvement
            if gain <= 0:
                continue

            # Require a MINIMUM relative gain to bother issuing an ultimatum
            # e.g. gain >= 10% of current utility
            if gain < MIN_RELATIVE_GAIN_FOR_ULTIMATUM * current_utility:
                continue

            # Keep the best improving position
            if gain > best_gain:
                best_gain = gain
                best_position = better_position

        return best_position

    def _own_contribution(self, paper_id: int, paper=None) -> float:
        """Contribution used by the greedy rules: raw effort, or share of the paper total (Eq. 2)."""
        c = self.contributions_by_paper[paper_id]
        if GREEDY_CONTRIB_MODE == "share" and paper is not None:
            total = sum(paper.contributions.values())
            return c / total if total > 0 else 0.0
        return c

    def would_accept_chicken_for_paper(self,
                                       paper_id: int,
                                       author_list: List[int],
                                       author_list_after: List[int],
                                       **kwargs) -> bool:
        """
        Evaluate whether to accept another's chicken proposal for a paper.
        Uses the same logic as the original code's agree_to_proposed_chicken.
        """
        if paper_id not in self.current_papers or self._id not in author_list:
            return True  # Not involved

        my_position = author_list.index(self._id)

        try:
            my_new_position = author_list_after.index(self._id)
        except ValueError:
            return False

        if my_new_position == my_position:
            return True  # No change for me

        utilities = self.utilities_by_paper[paper_id]
        contribution = self._own_contribution(paper_id, kwargs.get('paper'))

        # Calculate utility loss vs contribution invested (like original code)
        # Original: (personal_utility[old] - personal_utility[new]) * important_paper > contributed
        utility_loss = (utilities['positions'][my_position] -
                        utilities['positions'][my_new_position]) * utilities['finish']

        return utility_loss > contribution

    def decide_withdraw_chicken_for_paper(self,
                                          paper_id: int,
                                          author_list: List[int],
                                          **kwargs) -> bool:
        """
        Decide whether to withdraw chicken ultimatum or maintain it.

        Returns:
            True to withdraw, False to maintain (terminating paper)
        """
        if paper_id not in self.current_papers:
            return True

        my_position = author_list.index(self._id)
        utilities = self.utilities_by_paper[paper_id]
        contribution = self._own_contribution(paper_id, kwargs.get('paper'))

        # Utility from current position vs losing invested contribution
        current_utility = utilities['positions'][my_position] * utilities['finish']

        return current_utility > contribution

    # Note: This method needs to be added to agent.py
    def get_join_probability(self, load_penalty_factor: float) -> float:
        """
        Calculate probability of joining based on current load.

        Args:
            load_penalty_factor: Factor that determines how much each additional
                                paper reduces join probability (e.g., 0.1 means
                                10% reduction per paper)

        Returns:
            Probability of joining (0.0 to 1.0)
        """
        current_load = len(self.current_papers)
        if current_load >= self.max_concurrent_papers:
            return 0.0
        # Probability decreases - 100% at 0 papers, reduced by load_penalty_factor for each paper
        # For example with factor 0.1: 100% at 0 papers, 90% at 1 paper, 80% at 2 papers, etc.
        return max(0.0, 1.0 - (current_load * load_penalty_factor))

    def update_cumulative_utility(self, paper_id: int, final_position: int, time_elapsed: float, discount_rate: float):
        """
        Update cumulative utility after paper completion.

        Args:
            paper_id: The completed paper
            final_position: Final position in author list (0-indexed)
            time_elapsed: Time elapsed since paper started (e.g., in rounds/steps)
            discount_rate: Annual/period discount rate (e.g., 0.05 for 5% per period)
        """
        if paper_id not in self.utilities_by_paper:
            return

        utilities = self.utilities_by_paper[paper_id]
        paper_utility = utilities['finish'] * utilities['positions'][final_position]

        # Apply time-based discounting: utility / (1 + discount_rate)^time_elapsed
        discounted_utility = paper_utility / ((1 + discount_rate) ** time_elapsed)

        self.total_utility += discounted_utility

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return (f"<Agent #{self._id}: exploration={self.exploration_rate:.2f}, "
                f"capacity={len(self.current_papers)}/{self.max_concurrent_papers}, "
                f"total_utility={self.total_utility:.2f}>")