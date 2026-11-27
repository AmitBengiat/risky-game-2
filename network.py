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

        # Revision options (defaults = behaviour of the submitted code; see sim_config.SimConfig)
        self.path_mode = "hop"        # "hop" | "maxprod"
        self.spillover = True         # reputation spillover to researchers outside the team
        self.phi_contrib = "raw"      # "raw" | "share"
        self.clip_phi = False
        # Diagnostics for R2#6: number of spillover updates and how many had phi >= 1
        self.phi_count = 0
        self.phi_ge1_count = 0

        # Initialize nodes
        self.friendship_graph.add_nodes_from(range(1, n_agents + 1))

    def configure(self, cfg) -> "Network":
        """Set network parameters from a SimConfig."""
        self.delta_success = cfg.delta_success
        self.delta_withdraw = cfg.delta_withdraw
        self.gamma = cfg.gamma
        self.theta = cfg.theta
        self.alpha = cfg.alpha
        self.epsilon = cfg.epsilon
        self.path_mode = cfg.path_mode
        self.spillover = cfg.spillover
        self.phi_contrib = cfg.phi_contrib
        self.clip_phi = cfg.clip_phi
        return self

    def initialize_lognormal_configuration(self, mean_degree: float, sigma: float,
                                           mu_weight: float = 0.5, sigma_weight: float = 0.2):
        """
        Heterogeneous alternative topology (R2#15): configuration model with a
        log-normal degree sequence of the given mean; self-loops and multi-edges dropped.
        Edge weights are drawn as in initialize_friendship_network.
        """
        mu = np.log(mean_degree) - sigma ** 2 / 2          # E[lognormal] = mean_degree
        degrees = np.maximum(0, np.round(np.random.lognormal(mu, sigma, self.n_agents))).astype(int)
        degrees = np.minimum(degrees, self.n_agents - 1)
        if degrees.sum() % 2 == 1:
            degrees[np.argmax(degrees)] -= 1
        g = nx.configuration_model(degrees.tolist(), seed=int(np.random.randint(0, 2 ** 31 - 1)))
        for u, v in g.edges():
            if u == v:
                continue
            a, b = u + 1, v + 1                               # agent ids start at 1
            if not self.friendship_graph.has_edge(a, b):
                weight = np.clip(np.random.normal(mu_weight, sigma_weight), 0.01, 1.0)
                self.friendship_graph.add_edge(a, b, weight=weight)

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

        With path_mode="maxprod" (robustness check, R2#3) the strength is instead the
        maximum product of weights over all paths (shortest path on -log w).
        """
        if self.path_mode == "maxprod":
            return self._get_reachable_agents_maxprod(agent_id)
        return self.get_reachable_agents_prefix(agent_id, len(self.friendship_graph))

    def _get_reachable_agents_maxprod(self, agent_id: int) -> Dict[int, float]:
        if agent_id not in self.friendship_graph:
            return {}
        dist = nx.single_source_dijkstra_path_length(
            self.friendship_graph, agent_id,
            weight=lambda u, v, d: -np.log(d.get('weight', 1.0)))
        return {w: float(np.exp(-d)) for w, d in dist.items() if w != agent_id and np.exp(-d) > 0}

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
                for w, attr in adj[v].items():          # same order as iterating adj[v]
                    if w not in strength:
                        s = sv * attr.get('weight', 1.0)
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

        if not self.spillover:
            # Ablation: no reputational spillover beyond the team (direct ties are still cut)
            return

        # Calculate max contribution lost
        if self.phi_contrib == "share":
            # Contributions normalized to the paper total, as in Eq. (2) of the manuscript
            total = sum(contributions.get(aid, 0) for aid in members)
            contributions = {aid: (contributions.get(aid, 0) / total if total > 0 else 0.0)
                             for aid in members}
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
                        if self.clip_phi:
                            phi = min(1.0, max(0.0, phi))
                        self.phi_count += 1
                        if phi >= 1.0:
                            self.phi_ge1_count += 1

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