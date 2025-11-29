# library imports
import random
import numpy as np
from typing import List, Dict, Optional, Set, Tuple

# project imports
from utils import Utils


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
                 exploration_rate: float = 0.5,
                 max_concurrent_papers: int = 3):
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
               exploration_rate_mean: float = 0.5,
               exploration_rate_std: float = 0.2) -> 'Agent':
        """
        Generate a random agent with extended parameters.
        """
        contribute_willing_mean = random.random() * 10
        exploration_rate = np.clip(np.random.normal(exploration_rate_mean, exploration_rate_std), 0, 1)
        max_concurrent_papers = min(10, np.random.poisson(5) + 1)  # At least 1

        agent = Agent(
            id=id,
            contribute_willing_mean=contribute_willing_mean,
            contribute_willing_std=random.random() * 3,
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

        Returns:
            The contribution amount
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
        Decide whether to issue an ultimatum, and to which better position,
        based only on my own potential gain (בהתאם למודל התיאורטי).
        """
        if paper_id not in self.current_papers:
            return Agent.NO_GAME_VAL

        my_position = author_list.index(self._id)
        utilities = self.utilities_by_paper[paper_id]
        finish_utility = utilities['finish']
        pos_utils = utilities['positions']

        current_utility = finish_utility * pos_utils[my_position]

        best_pos = None
        best_gain = 0.0

        # בוחנים את כל המיקומים ה"טובים יותר" (j' < j)
        for better_position in range(my_position):
            new_utility = finish_utility * pos_utils[better_position]
            gain = new_utility - current_utility
            if gain > best_gain:
                best_gain = gain
                best_pos = better_position

        # אין מיקום שנותן רווח → לא מנפיקים אולטימטום
        if best_pos is None or best_gain <= 0:
            return Agent.NO_GAME_VAL

        # אפשר להכניס כאן "סף רווח" כדי לא להנפיק על שיפור זניח
        contribution = self.contributions_by_paper.get(paper_id, 0.0)
        threshold = 1.0 * (contribution + 1e-6)  # סף קטן, אפשר לכוונן
        if best_gain <= threshold:
            return Agent.NO_GAME_VAL

        return best_pos

    def would_accept_chicken_for_paper(self,
                                       paper_id: int,
                                       author_list: List[int],
                                       author_list_after: List[int]) -> bool:
        """
        Evaluate whether to accept another's chicken proposal for a paper.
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
        contribution = self.contributions_by_paper[paper_id]

        # Calculate utility loss vs contribution invested
        utility_loss = (utilities['positions'][my_position] -
                        utilities['positions'][my_new_position]) * utilities['finish']

        return utility_loss <= contribution

    def decide_withdraw_chicken_for_paper(self,
                                          paper_id: int,
                                          author_list: List[int]) -> bool:
        """
        Decide whether to withdraw chicken ultimatum or maintain it.

        Returns:
            True to withdraw, False to maintain (terminating paper)
        """
        if paper_id not in self.current_papers:
            return True

        my_position = author_list.index(self._id)
        utilities = self.utilities_by_paper[paper_id]
        contribution = self.contributions_by_paper[paper_id]

        # Utility from current position vs losing invested contribution
        current_utility = utilities['positions'][my_position] * utilities['finish']

        return current_utility > contribution

    # צריך להוסיף ב-agent.py:
    def get_join_probability(self) -> float:
        """Calculate probability of joining based on current load."""
        current_load = len(self.current_papers)
        if current_load >= self.max_concurrent_papers:
            return 0.0
        # הסתברות יורדת - 100% ב-0 מאמרים, 10% ב-9 מאמרים
        return 1.0 - (current_load * 0.1)

    def can_join_new_paper(self) -> bool:
        """Check if agent has capacity for another paper."""
        return len(self.current_papers) < self.max_concurrent_papers

    def update_cumulative_utility(self, paper_id: int, final_position: int, discount_factor: float = 0.0):
        """
        Update cumulative utility after paper completion.

        Args:
            paper_id: The completed paper
            final_position: Final position in author list (0-indexed)
            discount_factor: Time discount factor
        """
        if paper_id not in self.utilities_by_paper:
            return

        utilities = self.utilities_by_paper[paper_id]
        paper_utility = utilities['finish'] * utilities['positions'][final_position]
        discounted_utility = paper_utility / (1 + discount_factor)

        self.total_utility += discounted_utility

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return (f"<Agent #{self._id}: exploration={self.exploration_rate:.2f}, "
                f"capacity={len(self.current_papers)}/{self.max_concurrent_papers}, "
                f"total_utility={self.total_utility:.2f}>")