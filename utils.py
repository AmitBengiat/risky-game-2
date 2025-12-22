# library imports
import random
import numpy as np
from typing import List, Dict, Set, Tuple, Optional
import networkx as nx


# project imports


class Utils:
    """
    Extended utility functions for the network co-authorship model.
    """

    def __init__(self):
        pass

    @staticmethod
    def random_pick_order(length: int) -> List[int]:
        """
        Generate random ordering of indices.

        Args:
            length: Number of indices

        Returns:
            Shuffled list of indices
        """
        order = list(range(length))
        random.shuffle(order)
        return order

    @staticmethod
    def author_list_after_chicken(author_list: List[int],
                                  chicken_agent: int,
                                  new_position: int) -> List[int]:
        """
        Calculate new author list after successful ultimatum:
        move chicken_agent to new_position and keep everyone else
        in the same relative order.
        """
        if chicken_agent not in author_list:
            # ×œ× ××ž×•×¨ ×œ×§×¨×•×ª, ××‘×œ ×‘×©×‘×™×œ ×”×‘×˜×™×—×•×ª
            return author_list.copy()

        # ×”×¢×ª×§×” ×›×“×™ ×œ× ×œ×©× ×•×ª ××ª ×”×¨×©×™×ž×” ×”×ž×§×•×¨×™×ª
        new_list = author_list.copy()

        # ×ž×•×¦×™××™× ××ª ×”×¡×•×›×Ÿ ×ž×ž×§×•×ž×• ×”×™×©×Ÿ
        old_index = new_list.index(chicken_agent)
        del new_list[old_index]

        # ×ž×•×•×“××™× ×©×”×ž×™×§×•× ×‘×ª×•×š ×”×˜×•×•×— ×”×—×“×©
        new_position = max(0, min(new_position, len(new_list)))

        # ×•×ž×›× ×™×¡×™× ××•×ª×• ×‘×ž×™×§×•× ×”×—×“×©
        new_list.insert(new_position, chicken_agent)

        return new_list

    @staticmethod
    def calculate_gini_coefficient(values: List[float]) -> float:
        """
        Calculate Gini coefficient for inequality measurement.

        Args:
            values: List of values (e.g., utilities)

        Returns:
            Gini coefficient (0 = perfect equality, 1 = perfect inequality)
        """
        if not values or len(values) == 0:
            return 0.0

        # Convert to numpy array and sort
        sorted_values = np.sort(np.array(values))
        n = len(sorted_values)

        # Calculate Gini using the formula
        cumsum = np.cumsum(sorted_values)
        gini = (2 * np.sum((np.arange(1, n + 1)) * sorted_values)) / (n * cumsum[-1])
        gini = gini - (n + 1) / n

        return float(gini)

    @staticmethod
    def calculate_network_metrics(graph: nx.Graph) -> Dict:
        """
        Calculate various network metrics.

        Args:
            graph: NetworkX graph object

        Returns:
            Dictionary of network metrics
        """
        metrics = {}

        # Basic metrics
        metrics['n_nodes'] = graph.number_of_nodes()
        metrics['n_edges'] = graph.number_of_edges()
        metrics['density'] = nx.density(graph)

        # Degree statistics
        degrees = [d for n, d in graph.degree()]
        if degrees:
            metrics['avg_degree'] = np.mean(degrees)
            metrics['std_degree'] = np.std(degrees)
            metrics['max_degree'] = max(degrees)
            metrics['min_degree'] = min(degrees)

        # Clustering metrics
        try:
            metrics['avg_clustering'] = nx.average_clustering(graph)
            metrics['transitivity'] = nx.transitivity(graph)
        except:
            metrics['avg_clustering'] = 0
            metrics['transitivity'] = 0

        # Connected components
        metrics['n_components'] = nx.number_connected_components(graph)

        # Centrality measures (for largest component)
        if metrics['n_components'] > 0:
            largest_cc = max(nx.connected_components(graph), key=len)
            subgraph = graph.subgraph(largest_cc)

            try:
                # Betweenness centrality
                betweenness = nx.betweenness_centrality(subgraph)
                metrics['avg_betweenness'] = np.mean(list(betweenness.values()))

                # Closeness centrality
                closeness = nx.closeness_centrality(subgraph)
                metrics['avg_closeness'] = np.mean(list(closeness.values()))

                # Average shortest path in largest component
                metrics['avg_shortest_path'] = nx.average_shortest_path_length(subgraph)

                # Diameter of largest component
                metrics['diameter'] = nx.diameter(subgraph)
            except:
                pass

        return metrics

    @staticmethod
    def calculate_collaboration_overlap(cliques: List[Set[int]]) -> float:
        """
        Calculate average overlap between collaboration cliques using Jaccard similarity.

        Args:
            cliques: List of sets of author IDs

        Returns:
            Average Jaccard similarity between cliques
        """
        if len(cliques) < 2:
            return 0.0

        similarities = []
        for i in range(len(cliques)):
            for j in range(i + 1, len(cliques)):
                # Calculate Jaccard similarity
                intersection = len(cliques[i].intersection(cliques[j]))
                union = len(cliques[i].union(cliques[j]))
                if union > 0:
                    similarities.append(intersection / union)

        return np.mean(similarities) if similarities else 0.0

    @staticmethod
    def analyze_ultimatum_patterns(ultimatum_history: List[Dict]) -> Dict:
        """
        Analyze patterns in ultimatum behavior.

        Args:
            ultimatum_history: List of ultimatum events

        Returns:
            Dictionary with pattern analysis
        """
        if not ultimatum_history:
            return {
                'total': 0,
                'by_position': {},
                'by_week': {},
                'success_rate_by_jump': {}
            }

        analysis = {
            'total': len(ultimatum_history),
            'by_outcome': {'accepted': 0, 'withdrawn': 0, 'terminated': 0},
            'by_position': {},
            'by_week': {},
            'success_rate_by_jump': {}
        }

        for ultimatum in ultimatum_history:
            # Count by outcome
            outcome = ultimatum['outcome']
            analysis['by_outcome'][outcome] += 1

            # Analyze by current position
            current_pos = ultimatum.get('current_position', -1)
            if current_pos not in analysis['by_position']:
                analysis['by_position'][current_pos] = {'total': 0, 'accepted': 0}
            analysis['by_position'][current_pos]['total'] += 1
            if outcome == 'accepted':
                analysis['by_position'][current_pos]['accepted'] += 1

            # Analyze by week
            week = ultimatum.get('week', 0)
            if week not in analysis['by_week']:
                analysis['by_week'][week] = 0
            analysis['by_week'][week] += 1

            # Analyze success rate by position jump size
            if 'desired_position' in ultimatum and 'current_position' in ultimatum:
                jump = ultimatum['current_position'] - ultimatum['desired_position']
                if jump not in analysis['success_rate_by_jump']:
                    analysis['success_rate_by_jump'][jump] = {'total': 0, 'accepted': 0}
                analysis['success_rate_by_jump'][jump]['total'] += 1
                if outcome == 'accepted':
                    analysis['success_rate_by_jump'][jump]['accepted'] += 1

        # Calculate success rates
        for pos in analysis['by_position']:
            total = analysis['by_position'][pos]['total']
            accepted = analysis['by_position'][pos]['accepted']
            analysis['by_position'][pos]['success_rate'] = accepted / total if total > 0 else 0

        for jump in analysis['success_rate_by_jump']:
            total = analysis['success_rate_by_jump'][jump]['total']
            accepted = analysis['success_rate_by_jump'][jump]['accepted']
            analysis['success_rate_by_jump'][jump]['rate'] = accepted / total if total > 0 else 0

        return analysis

    @staticmethod
    def export_network_for_visualization(graph: nx.Graph,
                                         filename: str = "network.gexf"):
        """
        Export network in format suitable for visualization tools (e.g., Gephi).

        Args:
            graph: NetworkX graph
            filename: Output filename
        """
        nx.write_gexf(graph, filename)
        print(f"Network exported to {filename}")

    @staticmethod
    def calculate_utility_distribution_stats(utilities: Dict[int, float]) -> Dict:
        """
        Calculate statistics about utility distribution.

        Args:
            utilities: Dictionary mapping agent_id to utility

        Returns:
            Dictionary with distribution statistics
        """
        values = list(utilities.values())

        if not values:
            return {
                'mean': 0,
                'median': 0,
                'std': 0,
                'min': 0,
                'max': 0,
                'gini': 0,
                'top_10_percent_share': 0
            }

        values_array = np.array(values)
        sorted_values = np.sort(values_array)

        # Calculate basic statistics
        stats = {
            'mean': float(np.mean(values_array)),
            'median': float(np.median(values_array)),
            'std': float(np.std(values_array)),
            'min': float(np.min(values_array)),
            'max': float(np.max(values_array)),
            'gini': Utils.calculate_gini_coefficient(values),
            'q1': float(np.percentile(sorted_values, 25)),
            'q3': float(np.percentile(sorted_values, 75))
        }

        # Calculate top 10% share
        n_top = max(1, len(values) // 10)
        top_sum = np.sum(sorted_values[-n_top:])
        total_sum = np.sum(sorted_values)
        stats['top_10_percent_share'] = float(top_sum / total_sum) if total_sum > 0 else 0

        return stats

    @staticmethod
    def chicken_contribute(contributes: list,
                           ids: list,
                           chicken_id: int,
                           wanted_location: int) -> float:
        """
        Calculate contribution needed for successful chicken game.

        Args:
            contributes: List of contributions
            ids: List of agent IDs
            chicken_id: ID of agent playing chicken
            wanted_location: Desired position

        Returns:
            Additional contribution needed
        """
        min_contribute = contributes[wanted_location]
        current_contribute = contributes[ids.index(chicken_id)]
        return 1 + min_contribute - current_contribute