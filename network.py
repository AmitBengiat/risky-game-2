# library imports
import numpy as np
import networkx as nx
from typing import Dict, List, Set, Tuple, Optional
import random


# project imports


class Network:
    """
    Manages both friendship and collaboration networks.
    """

    def __init__(self, n_agents: int):
        """
        Initialize the network structures.

        Args:
            n_agents: Number of agents in the network
        """
        self.n_agents = n_agents
        self.friendship_graph = nx.Graph()
        self.collaboration_cliques: Dict[int, Set[int]] = {}  # paper_id -> set of agent_ids
        self.next_paper_id = 0

        # Network parameters
        self.delta_success = 0.1  # Friendship increase on success
        self.delta_withdraw = 0.05  # Friendship decrease on withdraw
        self.gamma = 0.2  # Base reputation penalty
        self.theta = 0.3  # Damage proportionality coefficient
        self.alpha = 2.0  # Network decay parameter
        self.epsilon = 0.01  # Minimum edge weight threshold

        # Initialize nodes
        self.friendship_graph.add_nodes_from(range(1, n_agents + 1))

    def initialize_friendship_network(self,
                                      lambda_degree: float = 3.0,
                                      mu_weight: float = 0.5,
                                      sigma_weight: float = 0.2):
        """
        Initialize random friendship network with Poisson degree distribution.

        Args:
            lambda_degree: Expected number of friends per agent
            mu_weight: Mean friendship weight
            sigma_weight: Standard deviation of friendship weight
        """
        # For each agent, determine number of friends
        for agent_id in range(1, self.n_agents + 1):
            degree = min(np.random.poisson(lambda_degree), self.n_agents - 1)

            # Select random friends
            possible_friends = [i for i in range(1, self.n_agents + 1) if i != agent_id]
            if degree > 0 and possible_friends:
                friends = random.sample(possible_friends, min(degree, len(possible_friends)))

                for friend_id in friends:
                    if not self.friendship_graph.has_edge(agent_id, friend_id):
                        # Generate weight from truncated normal distribution
                        weight = np.clip(np.random.normal(mu_weight, sigma_weight), 0.01, 1.0)
                        self.friendship_graph.add_edge(agent_id, friend_id, weight=weight)

    def get_friendship_strength(self, agent1: int, agent2: int) -> float:
        """
        Get friendship weight between two agents.

        Args:
            agent1: First agent ID
            agent2: Second agent ID

        Returns:
            Weight if edge exists, 0 otherwise
        """
        if self.friendship_graph.has_edge(agent1, agent2):
            return self.friendship_graph[agent1][agent2]['weight']
        return 0.0

    def get_path_strength(self, agent1: int, agent2: int) -> float:
        """
        Calculate strength along shortest path between agents.

        Args:
            agent1: First agent ID
            agent2: Second agent ID

        Returns:
            Product of weights along shortest path, 0 if no path
        """
        if not nx.has_path(self.friendship_graph, agent1, agent2):
            return 0.0

        try:
            path = nx.shortest_path(self.friendship_graph, agent1, agent2)
            strength = 1.0
            for i in range(len(path) - 1):
                strength *= self.friendship_graph[path[i]][path[i + 1]]['weight']
            return strength
        except:
            return 0.0

    def get_neighbors(self, agent_id: int) -> List[int]:
        """
        Get immediate neighbors of an agent.

        Args:
            agent_id: Agent ID

        Returns:
            List of neighbor IDs
        """
        return list(self.friendship_graph.neighbors(agent_id))

    def get_reachable_agents(self, agent_id: int) -> Dict[int, float]:
        """
        Get all reachable agents with path strengths: for every node reachable from agent_id,
        the product of edge weights along the (fewest-hop) path found by networkx's
        single_source_shortest_path; entries with strength 0 are dropped.

        Implemented as one BFS that carries the strength from each node's discoverer
        (see get_reachable_agents_prefix), which yields the same dict, in the same order,
        with bit-identical values, without building a path list per node.
        """
        return self.get_reachable_agents_prefix(agent_id, len(self.friendship_graph))

    def get_reachable_agents_prefix(self, agent_id: int, limit: int) -> Dict[int, float]:
        """
        Return the first `limit` entries of get_reachable_agents(agent_id), in the same order
        and with bit-identical strengths, without exploring the whole graph.

        get_reachable_agents iterates networkx's single_source_shortest_path, which is a
        level-by-level BFS over G._adj in adjacency order; each node's path extends the path of
        the node that discovered it. This BFS reproduces that order, and computes each strength
        as parent_strength * edge_weight, i.e. the same left-to-right product along that path.
        It stops as soon as `limit` entries (strength > 0, source excluded) have been collected.
        """
        result: Dict[int, float] = {}
        if limit <= 0 or agent_id not in self.friendship_graph:
            return result

        adj = self.friendship_graph._adj
        strength = {agent_id: 1.0}
        nextlevel = [agent_id]
        while nextlevel:
            thislevel = nextlevel
            nextlevel = []
            for v in thislevel:
                sv = strength[v]
                for w in adj[v]:
                    if w not in strength:
                        s = sv * adj[v][w].get('weight', 1.0)
                        strength[w] = s
                        nextlevel.append(w)
                        if s > 0:
                            result[w] = s
                            if len(result) >= limit:
                                return result
        return result

    def create_clique(self, agent_ids: Set[int]) -> int:
        """
        Create a new collaboration clique.

        Args:
            agent_ids: Set of agent IDs in the clique

        Returns:
            Paper ID for the new clique
        """
        paper_id = self.next_paper_id
        self.next_paper_id += 1
        self.collaboration_cliques[paper_id] = set(agent_ids)
        return paper_id

    def remove_clique(self, paper_id: int):
        """
        Remove a collaboration clique.

        Args:
            paper_id: Paper ID to remove
        """
        if paper_id in self.collaboration_cliques:
            del self.collaboration_cliques[paper_id]

    def get_clique_members(self, paper_id: int) -> Set[int]:
        """
        Get members of a collaboration clique.

        Args:
            paper_id: Paper ID

        Returns:
            Set of agent IDs in the clique
        """
        return self.collaboration_cliques.get(paper_id, set())

    def update_friendship_success(self, paper_id: int):
        """
        Update friendship network after successful paper completion.

        Args:
            paper_id: The completed paper ID
        """
        if paper_id not in self.collaboration_cliques:
            return

        members = self.collaboration_cliques[paper_id]

        # Update all pairs in the clique
        for agent1 in members:
            for agent2 in members:
                if agent1 < agent2:  # Avoid duplicate pairs
                    if self.friendship_graph.has_edge(agent1, agent2):
                        # Strengthen existing friendship
                        current_weight = self.friendship_graph[agent1][agent2]['weight']
                        new_weight = min(1.0, current_weight + self.delta_success)
                        self.friendship_graph[agent1][agent2]['weight'] = new_weight
                    else:
                        # Create new friendship
                        new_weight = np.random.uniform(0.01, 1.0)
                        self.friendship_graph.add_edge(agent1, agent2, weight=new_weight)

    def update_friendship_withdraw(self, paper_id: int, withdrawing_agent: int):
        """
        Update friendship network after ultimatum withdrawal.

        Args:
            paper_id: The paper where ultimatum was withdrawn
            withdrawing_agent: Agent who withdrew
        """
        if paper_id not in self.collaboration_cliques:
            return

        members = self.collaboration_cliques[paper_id]

        # Decrease friendship with all co-authors
        for other_agent in members:
            if other_agent != withdrawing_agent:
                if self.friendship_graph.has_edge(withdrawing_agent, other_agent):
                    current_weight = self.friendship_graph[withdrawing_agent][other_agent]['weight']
                    new_weight = max(0, current_weight - self.delta_withdraw)

                    if new_weight <= self.epsilon:
                        # Remove edge if weight too small
                        self.friendship_graph.remove_edge(withdrawing_agent, other_agent)
                    else:
                        self.friendship_graph[withdrawing_agent][other_agent]['weight'] = new_weight

    def update_friendship_termination(self,
                                      paper_id: int,
                                      terminating_agent: int,
                                      contributions: Dict[int, float]):
        """
        Update friendship network after paper termination.

        Args:
            paper_id: The terminated paper ID
            terminating_agent: Agent who caused termination
            contributions: Dictionary of agent_id -> total contribution
        """
        if paper_id not in self.collaboration_cliques:
            return

        members = self.collaboration_cliques[paper_id]

        # Remove all edges between terminating agent and co-authors
        for other_agent in members:
            if other_agent != terminating_agent:
                if self.friendship_graph.has_edge(terminating_agent, other_agent):
                    self.friendship_graph.remove_edge(terminating_agent, other_agent)

        # Calculate max contribution lost
        max_contribution = max(contributions.get(agent_id, 0)
                               for agent_id in members
                               if agent_id != terminating_agent)

        # Update friendships with agents outside the clique
        for agent_id in self.friendship_graph.nodes():
            if agent_id not in members and agent_id != terminating_agent:
                if self.friendship_graph.has_edge(terminating_agent, agent_id):
                    # Calculate network distance to clique
                    min_distance = float('inf')
                    for member in members:
                        if member != terminating_agent:
                            try:
                                distance = nx.shortest_path_length(
                                    self.friendship_graph, agent_id, member
                                )
                                min_distance = min(min_distance, distance)
                            except:
                                pass

                    if min_distance != float('inf'):
                        # Calculate penalty using the recursive update formula
                        phi = (self.gamma + self.theta * max_contribution) * \
                              np.exp(-self.alpha * min_distance)

                        current_weight = self.friendship_graph[terminating_agent][agent_id]['weight']
                        new_weight = (1 - phi) * current_weight

                        if new_weight <= self.epsilon:
                            # Remove edge if below threshold
                            self.friendship_graph.remove_edge(terminating_agent, agent_id)
                        else:
                            self.friendship_graph[terminating_agent][agent_id]['weight'] = new_weight

    def get_network_stats(self) -> Dict:
        """
        Get statistics about the current network state.

        Returns:
            Dictionary with network statistics
        """
        stats = {
            'n_friendship_edges': self.friendship_graph.number_of_edges(),
            'avg_friendship_weight': np.mean([data['weight']
                                              for _, _, data in self.friendship_graph.edges(data=True)])
            if self.friendship_graph.number_of_edges() > 0 else 0,
            'n_active_papers': len(self.collaboration_cliques),
            'avg_clique_size': np.mean([len(clique)
                                        for clique in self.collaboration_cliques.values()])
            if self.collaboration_cliques else 0,
            'network_density': nx.density(self.friendship_graph),
            'avg_clustering': nx.average_clustering(self.friendship_graph, weight='weight'),
            'n_connected_components': nx.number_connected_components(self.friendship_graph)
        }

        # Calculate average shortest path if network is connected
        if self.friendship_graph.number_of_edges() > 0:
            try:
                stats['avg_shortest_path'] = nx.average_shortest_path_length(self.friendship_graph)
            except:
                stats['avg_shortest_path'] = float('inf')  # Graph not connected
        else:
            stats['avg_shortest_path'] = float('inf')

        return stats