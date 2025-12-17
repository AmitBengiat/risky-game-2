# library imports
import numpy as np
import random
from typing import List, Dict, Set, Tuple, Optional

# project imports
from agent import Agent
from paper import Paper
from network import Network
from integration_drl import StrategicAgent


class PopulationWithDRL:
    """
    Extended Population class that supports both regular and DRL-based strategic agents.
    This is a wrapper/extension of your existing Population class.
    """

    def __init__(self,
                 agents: List[Agent],
                 network: Network,
                 drl_agent=None):
        """
        Initialize population with support for DRL agents.

        Args:
            agents: List of agent objects (can be regular or strategic)
            network: Network object for managing friendships
            drl_agent: Optional shared DRL agent for strategic decision making
        """
        self.agents = agents
        self.network = network
        self.n_agents = len(agents)
        self.drl_agent = drl_agent

        # Track active, completed, and terminated papers
        self.active_papers: Dict[int, Paper] = {}
        self.completed_papers: List[Paper] = []
        self.terminated_papers: List[Paper] = []

        # Track which agents are strategic
        self.strategic_agent_ids: Set[int] = set()
        for agent in agents:
            if isinstance(agent, StrategicAgent):
                self.strategic_agent_ids.add(agent.get_id())

        # Statistics tracking
        self.total_ultimatums = 0
        self.accepted_ultimatums = 0
        self.withdrawn_ultimatums = 0
        self.terminated_ultimatums = 0

    @classmethod
    def create_mixed_population(cls,
                                n_agents: int,
                                n_strategic: int,
                                lambda_friendship: float,
                                exploration_mean: float,
                                exploration_std: float,
                                drl_agent=None,
                                initial_papers: bool = True,
                                lambda_clique: float = 3.0,
                                max_clique_size: int = 5) -> 'PopulationWithDRL':
        """
        Create a population with both strategic and greedy agents.

        Args:
            n_agents: Total number of agents
            n_strategic: Number of strategic agents
            lambda_friendship: Expected number of friends per agent
            exploration_mean: Mean exploration rate
            exploration_std: Std of exploration rate
            drl_agent: Shared DRL agent for strategic decisions
            initial_papers: Whether to form initial cliques
            lambda_clique: Parameter for clique size distribution
            max_clique_size: Maximum clique size

        Returns:
            New PopulationWithDRL instance
        """
        # Create network
        network = Network(n_agents)
        network.initialize_friendship_network(lambda_friendship)

        # Create agents
        agents = []
        strategic_ids = set(random.sample(range(1, n_agents + 1), n_strategic))

        for agent_id in range(1, n_agents + 1):
            if agent_id in strategic_ids and drl_agent is not None:
                # Create strategic agent
                agent = StrategicAgent.create_strategic_agent(
                    id=agent_id,
                    agent_count=n_agents,
                    exploration_rate_mean=exploration_mean,
                    exploration_rate_std=exploration_std,
                    drl_agent=drl_agent
                )
            else:
                # Create regular greedy agent
                agent = Agent.random(
                    id=agent_id,
                    agent_count=n_agents,
                    exploration_rate_mean=exploration_mean,
                    exploration_rate_std=exploration_std
                )

            agents.append(agent)

        # Create population
        population = cls(agents, network, drl_agent)

        # Form initial papers if requested
        if initial_papers:
            population.form_initial_cliques(lambda_clique, max_clique_size)

        return population

    def get_statistics(self) -> Dict:
        """Get current population statistics."""
        return {
            'n_agents': self.n_agents,
            'n_strategic': len(self.strategic_agent_ids),
            'n_active_papers': len(self.active_papers),
            'n_completed_papers': len(self.completed_papers),
            'n_terminated_papers': len(self.terminated_papers),
            'avg_utility': np.mean([a.total_utility for a in self.agents]),
            'network_density': self.network.friendship_graph.number_of_edges() /
                               (self.n_agents * (self.n_agents - 1) / 2) if self.n_agents > 1 else 0
        }