# library imports
import numpy as np
from typing import Dict, List, Optional, Tuple
import torch
import random
import pickle

# project imports
from agent_drl import DRLUltimatumAgent, DRLTrainer, DRLNetwork
from agent import Agent
from paper import Paper
from network import Network
from population import Population


class StrategicAgent(Agent):
    """
    Extended Agent class that uses DRL for strategic ultimatum decisions.
    Inherits from the base Agent class but overrides decision methods.
    """

    def __init__(self,
                 id: int,
                 contribute_willing_mean: float,
                 contribute_willing_std: float,
                 exploration_rate: float,
                 max_concurrent_papers: int,
                 drl_agent: Optional[DRLUltimatumAgent] = None):
        """
        Initialize strategic agent with DRL capabilities.

        Args:
            id: Unique identifier for the agent
            contribute_willing_mean: Mean contribution willingness
            contribute_willing_std: Standard deviation of contribution
            exploration_rate: Probability of exploring new collaborators
            max_concurrent_papers: Maximum concurrent papers
            drl_agent: Shared DRL agent for decision making
        """
        super().__init__(id, contribute_willing_mean, contribute_willing_std,
                         exploration_rate, max_concurrent_papers)

        self.drl_agent = drl_agent
        self.is_strategic = drl_agent is not None
        self.training_mode = False

        # Track ultimatum statistics for state features
        self.n_ultimatums_raised = 0
        self.n_ultimatums_agreed = 0
        self.n_ultimatums_refused = 0
        self.n_ultimatums_pulled = 0
        self.n_ultimatums_insisted = 0
        self.n_papers_destroyed = 0

        # Track decision history for analysis
        self.decision_history = []

    def eval_chicken_for_paper(self,
                               paper_id: int,
                               author_list: List[int],
                               population) -> int:
        """
        Strategic decision whether to issue an ultimatum using DRL.

        Args:
            paper_id: Paper identifier
            author_list: Current author ordering
            population: Population object

        Returns:
            Desired position or NO_GAME_VAL if no ultimatum
        """
        if not self.is_strategic or paper_id not in self.current_papers:
            # Fall back to base implementation if not using DRL
            return super().eval_chicken_for_paper(paper_id, author_list, population)

        # Get paper object
        paper = population.active_papers.get(paper_id)
        if not paper:
            return Agent.NO_GAME_VAL

        # Extract state features
        state = self.drl_agent.extract_state_features(
            self, paper, population, population.network, author_list
        )

        # Get DRL decision (0 = don't raise, 1 = raise)
        action = self.drl_agent.select_action(state, 'raise', training=False)

        # Record decision for analysis
        self.decision_history.append({
            'paper_id': paper_id,
            'week': paper.current_week,
            'decision_type': 'raise',
            'action': action,
            'state': state.tolist()
        })

        if action == 0:
            # DRL says don't raise ultimatum
            return Agent.NO_GAME_VAL

        # DRL says raise ultimatum - find best position
        # Use same logic as base implementation to find optimal position
        my_position = author_list.index(self._id)
        utilities = self.utilities_by_paper[paper_id]
        finish_utility = utilities['finish']
        pos_utils = utilities['positions']

        current_utility = finish_utility * pos_utils[my_position]

        best_position = Agent.NO_GAME_VAL
        best_gain = 0.0

        for better_position in range(my_position):
            new_utility = finish_utility * pos_utils[better_position]
            gain = new_utility - current_utility

            if gain > best_gain:
                best_gain = gain
                best_position = better_position

        if best_position != Agent.NO_GAME_VAL:
            self.n_ultimatums_raised += 1

        return best_position

    def would_accept_chicken_for_paper(self,
                                       paper_id: int,
                                       author_list: List[int],
                                       author_list_after: List[int],
                                       population=None,
                                       paper=None) -> bool:
        """
        Strategic decision whether to accept another's ultimatum using DRL.

        Args:
            paper_id: Paper identifier
            author_list: Current author ordering
            author_list_after: Proposed new ordering

        Returns:
            True to accept, False to refuse
        """
        if not self.is_strategic or paper_id not in self.current_papers:
            # Fall back to base implementation
            return super().would_accept_chicken_for_paper(
                paper_id, author_list, author_list_after
            )

        # Prefer explicit context from the caller (Paper.step)
        if paper is None and population is not None:
            paper = population.active_papers.get(paper_id)

        if paper is None or population is None:
            # If we cannot access context, default to accept (safe behavior)
            return True

        # Extract state features
        state = self.drl_agent.extract_state_features(
            self, paper, population, population.network, author_list
        )

        # Get DRL decision (0 = refuse, 1 = accept)
        action = self.drl_agent.select_action(
            state,
            'agree',
            training=self.training_mode
        )

        # Record decision
        self.decision_history.append({
            'paper_id': paper_id,
            'week': paper.current_week,
            'decision_type': 'agree',
            'action': action,
            'state': state.tolist()
        })

        if action == 1:
            self.n_ultimatums_agreed += 1
            return True
        else:
            self.n_ultimatums_refused += 1
            return False

    def decide_withdraw_chicken_for_paper(self,
                                          paper_id: int,
                                          author_list: List[int],
                                          population=None,
                                          paper=None) -> bool:
        """
        Strategic decision whether to withdraw or insist on ultimatum using DRL.

        Args:
            paper_id: Paper identifier
            author_list: Current author ordering

        Returns:
            True to withdraw, False to insist (terminating paper)
        """
        if not self.is_strategic:
            # Fall back to base implementation
            return super().decide_withdraw_chicken_for_paper(paper_id, author_list)

        if paper is None and population is not None:
            paper = population.active_papers.get(paper_id)

        if paper is None or population is None:
            return True  # default withdraw if no context

        # Extract state features
        state = self.drl_agent.extract_state_features(
            self, paper, population, population.network, author_list
        )

        # Get DRL decision (0 = insist/terminate, 1 = withdraw)
        action = self.drl_agent.select_action(state, 'pull', training=False)

        # Record decision
        self.decision_history.append({
            'paper_id': paper_id,
            'week': paper.current_week,
            'decision_type': 'pull',
            'action': action,
            'state': state.tolist()
        })

        if action == 1:
            self.n_ultimatums_pulled += 1
            return True  # Withdraw
        else:
            self.n_ultimatums_insisted += 1
            self.n_papers_destroyed += 1
            return False  # Insist (terminate paper)

    def _get_paper_object(self, paper_id: int) -> Optional[Paper]:
        """
        Helper to get paper object.
        In real implementation, this would access the global simulation state.
        """
        # This is a placeholder - in actual use, you'd pass the paper object
        # or have a reference to the population
        return None

    def _get_population_object(self) -> Optional[Population]:
        """
        Helper to get population object.
        In real implementation, this would access the global simulation state.
        """
        # This is a placeholder - in actual use, you'd have a reference
        return None

    @staticmethod
    def create_strategic_agent(id: int,
                               agent_count: int,
                               exploration_rate_mean: float,
                               exploration_rate_std: float,
                               drl_agent: DRLUltimatumAgent) -> 'StrategicAgent':
        """
        Factory method to create a strategic agent with DRL capabilities.

        Args:
            id: Agent identifier
            agent_count: Total number of agents
            exploration_rate_mean: Mean exploration rate
            exploration_rate_std: Std of exploration rate
            drl_agent: Shared DRL agent

        Returns:
            New strategic agent instance
        """
        # Use same randomization as base Agent
        from agent import CONTRIBUTION_MEAN_BASE, CONTRIBUTION_STD_BASE, CONTRIBUTION_FACTOR

        contribute_willing_mean = random.random() * CONTRIBUTION_MEAN_BASE * CONTRIBUTION_FACTOR
        contribute_willing_std = random.random() * CONTRIBUTION_STD_BASE * CONTRIBUTION_FACTOR
        exploration_rate = np.clip(
            np.random.normal(exploration_rate_mean, exploration_rate_std), 0, 1
        )
        max_concurrent_papers = min(10, np.random.poisson(5) + 1)

        return StrategicAgent(
            id=id,
            contribute_willing_mean=contribute_willing_mean,
            contribute_willing_std=contribute_willing_std,
            exploration_rate=exploration_rate,
            max_concurrent_papers=max_concurrent_papers,
            drl_agent=drl_agent
        )


class DRLSimulationIntegrator:
    """
    Integrates DRL agents into the existing simulation framework.
    Manages training and evaluation of strategic agents.
    """

    def __init__(self,
                 n_agents: int,
                 n_strategic_agents: int,
                 drl_config: Optional[Dict] = None):
        """
        Initialize the integrator.

        Args:
            n_agents: Total number of agents
            n_strategic_agents: Number of agents using DRL
            drl_config: Configuration for DRL agent
        """
        self.n_agents = n_agents
        self.n_strategic_agents = n_strategic_agents

        # Create shared DRL agent (centralized training, decentralized execution)
        drl_config = drl_config or {}
        self.drl_agent = DRLUltimatumAgent(**drl_config)

        # Create trainer
        self.trainer = DRLTrainer(self.drl_agent)

        # Track which agents are strategic
        self.strategic_agent_ids = set()

    def create_mixed_population(self,
                                population: Population,
                                strategic_fraction: float = 0.5):
        """
        Create a population with both strategic and greedy agents.

        Args:
            population: Base population object
            strategic_fraction: Fraction of agents to make strategic

        Returns:
            Modified population with strategic agents
        """
        n_strategic = int(self.n_agents * strategic_fraction)

        # Randomly select agents to be strategic
        all_agent_ids = [agent.get_id() for agent in population.agents]
        strategic_ids = set(random.sample(all_agent_ids, n_strategic))
        self.strategic_agent_ids = strategic_ids

        # Replace selected agents with strategic versions
        for i, agent in enumerate(population.agents):
            if agent.get_id() in strategic_ids:
                # Create strategic version with same basic parameters
                strategic = StrategicAgent(
                    id=agent.get_id(),
                    contribute_willing_mean=agent.contribute_willing_mean,
                    contribute_willing_std=agent.contribute_willing_std,
                    exploration_rate=agent.exploration_rate,
                    max_concurrent_papers=agent.max_concurrent_papers,
                    drl_agent=self.drl_agent
                )

                # Copy existing state
                strategic.current_papers = agent.current_papers.copy()
                strategic.contributions_by_paper = agent.contributions_by_paper.copy()
                strategic.utilities_by_paper = agent.utilities_by_paper.copy()
                strategic.total_utility = agent.total_utility

                population.agents[i] = strategic
                population.agent_dict[strategic.get_id()] = strategic  # חשוב!

        return population

    def collect_training_data(self,
                              simulator,
                              n_episodes: int = 100,
                              save_interval: int = 10):
        """
        Run training episodes to collect experience and train DRL agent.

        Args:
            simulator: Simulator object
            n_episodes: Number of training episodes
            save_interval: Save model every N episodes

        Returns:
            Training statistics
        """
        training_stats = []

        for episode in range(n_episodes):
            print(f"\nTraining Episode {episode + 1}/{n_episodes}")

            # Reset simulator for new episode
            simulator.reset()

            # Make population mixed (strategic + greedy)
            self.create_mixed_population(simulator.population)
            for agent in simulator.population.agents:
                if isinstance(agent, StrategicAgent):
                    agent.training_mode = True

            # Run episode with training
            episode_stats = self.trainer.train_episode(simulator)
            training_stats.append(episode_stats)

            # Print progress
            print(f"  Total Reward: {episode_stats['total_reward']:.2f}")
            print(f"  Completion Rate: {episode_stats['completion_rate']:.2%}")
            print(f"  Epsilon: {episode_stats['epsilon']:.4f}")

            # Save model periodically
            if (episode + 1) % save_interval == 0:
                model_path = f"drl_model_episode_{episode + 1}.pth"
                self.drl_agent.save_model(model_path)
                print(f"  Model saved to {model_path}")

        return training_stats

    def evaluate_strategic_vs_greedy(self,
                                     simulator,
                                     n_episodes: int = 10) -> Dict:
        """
        Evaluate performance of strategic vs greedy agents.

        Args:
            simulator: Simulator object
            n_episodes: Number of evaluation episodes

        Returns:
            Comparative statistics
        """
        # Set to evaluation mode (no exploration)
        original_epsilon = self.drl_agent.epsilon
        self.drl_agent.epsilon = 0.0

        results = {
            'strategic': {'utilities': [], 'papers_completed': [], 'papers_destroyed': []},
            'greedy': {'utilities': [], 'papers_completed': [], 'papers_destroyed': []}
        }

        for episode in range(n_episodes):
            # Reset and run simulation
            simulator.reset()
            self.create_mixed_population(simulator.population, strategic_fraction=0.5)
            for agent in simulator.population.agents:
                if isinstance(agent, StrategicAgent):
                    agent.training_mode = False

            # Run simulation
            sim_results = simulator.run(progress_interval=0)

            # Collect statistics for each agent type
            for agent in simulator.population.agents:
                agent_type = 'strategic' if isinstance(agent, StrategicAgent) else 'greedy'
                results[agent_type]['utilities'].append(agent.total_utility)

                # Count completed papers
                n_completed = len([p for p in simulator.population.completed_papers
                                   if agent.get_id() in p.author_ids])
                results[agent_type]['papers_completed'].append(n_completed)

                # Count destroyed papers (for strategic agents)
                if isinstance(agent, StrategicAgent):
                    results[agent_type]['papers_destroyed'].append(agent.n_papers_destroyed)
                else:
                    results[agent_type]['papers_destroyed'].append(0)

        # Restore original epsilon
        self.drl_agent.epsilon = original_epsilon

        # Calculate summary statistics
        summary = {}
        for agent_type in ['strategic', 'greedy']:
            summary[agent_type] = {
                'avg_utility': np.mean(results[agent_type]['utilities']),
                'std_utility': np.std(results[agent_type]['utilities']),
                'avg_papers_completed': np.mean(results[agent_type]['papers_completed']),
                'avg_papers_destroyed': np.mean(results[agent_type]['papers_destroyed'])
            }

        return summary

    def analyze_learned_policy(self,
                               simulator,
                               n_scenarios: int = 100) -> Dict:
        """
        Analyze what the DRL agent has learned by testing various scenarios.

        Args:
            simulator: Simulator object
            n_scenarios: Number of test scenarios

        Returns:
            Analysis of learned behavior patterns
        """
        analysis = {
            'raise_ultimatum_rate': [],
            'accept_rate': [],
            'withdraw_rate': [],
            'position_effects': {},
            'network_effects': {},
            'timing_effects': {}
        }

        # Set to evaluation mode
        self.drl_agent.epsilon = 0.0

        # Test various scenarios
        for _ in range(n_scenarios):
            # Create test scenarios with different parameters
            # This is a simplified version - you'd want more comprehensive testing

            # Test different positions
            for position in range(5):
                state = self._create_test_state(position=position)
                action = self.drl_agent.select_action(state, 'raise', training=False)

                if position not in analysis['position_effects']:
                    analysis['position_effects'][position] = []
                analysis['position_effects'][position].append(action)

            # Test different network densities
            for density in [0.1, 0.5, 0.9]:
                state = self._create_test_state(network_density=density)
                action = self.drl_agent.select_action(state, 'raise', training=False)

                density_key = f"density_{density}"
                if density_key not in analysis['network_effects']:
                    analysis['network_effects'][density_key] = []
                analysis['network_effects'][density_key].append(action)

        # Calculate summary statistics
        for key in analysis['position_effects']:
            actions = analysis['position_effects'][key]
            analysis['position_effects'][key] = np.mean(actions)

        for key in analysis['network_effects']:
            actions = analysis['network_effects'][key]
            analysis['network_effects'][key] = np.mean(actions)

        return analysis

    def _create_test_state(self,
                           position: int = 2,
                           network_density: float = 0.5,
                           contribution_share: float = 0.25) -> np.ndarray:
        """
        Create a test state vector for analysis.

        Args:
            position: Author position
            network_density: Network density
            contribution_share: Agent's contribution share

        Returns:
            State vector
        """
        # Create synthetic state with specified characteristics
        # Paper features (12 dims)
        paper_features = [
            4,  # clique size
            4 / 15,  # normalized clique size
            contribution_share,  # relative contribution
            0.2,  # gini coefficient
            position,  # current position
            position / 4,  # normalized position
            1.0 if position == 0 else 0.0,  # is first
            1.0 if position == 3 else 0.0,  # is last
            0.5,  # normalized paper utility
            0.5,  # progress
            0.5,  # remaining time
            0.1  # myopic gain
        ]

        # Agent features (8 dims)
        agent_features = [
            0.3,  # cumulative utility (normalized)
            2,  # current workload
            0, 0, 0, 0, 0, 0  # ultimatum history stats
        ]

        # Network features (4 dims)
        network_features = [
            10,  # degree
            5.0,  # weighted degree
            network_density,  # avg coauthor weight
            0.1  # path connectivity
        ]

        state = np.concatenate([paper_features, agent_features, network_features])
        return state.astype(np.float32)