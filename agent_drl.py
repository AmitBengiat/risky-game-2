# library imports
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import deque
import random
from typing import Dict, List, Optional, Tuple
import json

# project imports
from agent import Agent


class MultiHeadDQN(nn.Module):
    """
    Multi-head DQN architecture as described in the paper.
    Three separate heads for different decision types.
    """

    def __init__(self,
                 paper_features_dim: int = 14,
                 agent_features_dim: int = 8,
                 network_features_dim: int = 5,
                 hidden_dim: int = 128):
        super().__init__()

        # Separate encoders for each feature group
        self.paper_encoder = nn.Sequential(
            nn.Linear(paper_features_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )

        self.agent_encoder = nn.Sequential(
            nn.Linear(agent_features_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )

        self.network_encoder = nn.Sequential(
            nn.Linear(network_features_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )

        # Fusion trunk
        fusion_input_dim = 3 * (hidden_dim // 2)
        self.fusion_trunk = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )

        # Multi-head Q-outputs
        self.raise_head = nn.Linear(hidden_dim // 2, 2)  # 0=don't raise, 1=raise
        self.agree_head = nn.Linear(hidden_dim // 2, 2)  # 0=refuse, 1=agree
        self.pull_head = nn.Linear(hidden_dim // 2, 2)  # 0=insist, 1=withdraw

    def forward(self, paper_features, agent_features, network_features, decision_type):
        # Encode each feature group
        h_paper = self.paper_encoder(paper_features)
        h_agent = self.agent_encoder(agent_features)
        h_network = self.network_encoder(network_features)

        # Concatenate and fuse
        h_concat = torch.cat([h_paper, h_agent, h_network], dim=-1)
        z = self.fusion_trunk(h_concat)

        # Select appropriate head based on decision type
        if decision_type == 'raise':
            return self.raise_head(z)
        elif decision_type == 'agree':
            return self.agree_head(z)
        elif decision_type == 'pull':
            return self.pull_head(z)
        else:
            raise ValueError(f"Unknown decision type: {decision_type}")


class StateExtractor:
    """Extract comprehensive state features as described in the paper."""

    @staticmethod
    def extract_paper_features(agent, paper, author_list, population, desired_position=None):
        """Extract paper-level context features."""
        n_authors = len(paper.author_ids)
        agent_id = agent.get_id()
        current_position = author_list.index(agent_id) if agent_id in author_list else -1

        # Calculate contributions
        total_contrib = sum(paper.contributions.values()) + 0.001  # avoid division by zero
        agent_contrib = paper.contributions.get(agent_id, 0)
        rel_contrib = agent_contrib / total_contrib

        # Calculate Gini coefficient
        contribs = list(paper.contributions.values())
        gini = StateExtractor._calculate_gini(contribs)

        # Get utility parameters
        utility_data = paper.author_utilities.get(agent_id, {})
        u0 = utility_data.get('finish', 50) / 100  # normalize
        position_utils = utility_data.get('positions', [1.0] * n_authors)

        # Shape of the agent's position-utility curve: relative loss first->second (eta) and
        # relative credit of the last position (xi); previously xi was a constant 0.1
        if len(position_utils) >= 2:
            eta = max(0, min(1, 1 - position_utils[1] / (position_utils[0] + 0.001)))
            xi = max(0, min(1, position_utils[-1] / (position_utils[0] + 0.001)))
        else:
            eta, xi = 0.0, 1.0

        # Calculate myopic gain
        myopic_gain = StateExtractor._calculate_myopic_gain(
            agent, paper, author_list, current_position, desired_position
        )

        # Temporal status
        progress = paper.current_week / max(1, paper.duration_weeks)
        time_left = 1 - progress

        return np.array([
            n_authors / 10,  # normalized clique size
            n_authors / 10,  # relative clique size (same for simplicity)
            rel_contrib,
            gini,
            current_position / max(1, n_authors),  # normalized position
            current_position / max(1, n_authors),  # relative position
            float(current_position == 0),  # is first author
            float(current_position == n_authors - 1),  # is last author
            u0,  # already normalized
            eta,
            xi,
            progress,
            time_left,
            myopic_gain / 100  # normalized myopic gain
        ], dtype=np.float32)

    @staticmethod
    def extract_agent_features(agent, population, economic_discount=0.05):
        """Extract agent-level history features."""
        # Calculate discounted cumulative utility
        cumulative_utility = agent.total_utility / (1 + economic_discount) / 1000  # normalize

        # Count ultimatum statistics
        n_raise = min(agent.chicken_attempts / 10, 1)  # normalize
        n_agree = min(getattr(agent, 'ultimatums_agreed', 0) / 10, 1)
        n_refuse = min(getattr(agent, 'ultimatums_refused', 0) / 10, 1)
        n_pull = min(getattr(agent, 'ultimatums_withdrawn', 0) / 10, 1)
        n_insist = min(agent.ultimatum_destructions / 10, 1)
        n_destr = min(agent.papers_destroyed / 10, 1)

        # Current workload
        n_active = min(len(agent.get_active_papers()) / 5, 1)  # normalize

        return np.array([
            cumulative_utility,
            n_active,
            n_raise,
            n_agree,
            n_refuse,
            n_pull,
            n_insist,
            n_destr
        ], dtype=np.float32)

    @staticmethod
    def extract_network_features(agent, population, paper=None):
        """Extract network context features (co-author ties refer to `paper` when given)."""
        network = population.network
        agent_id = agent.get_id()

        # Degree and weighted degree
        neighbors = network.get_neighbors(agent_id)
        degree = len(neighbors) / 20  # normalize
        weighted_degree = sum(
            network.get_friendship_strength(agent_id, n)
            for n in neighbors
        ) / 20  # normalize

        # Average weight with co-authors
        avg_coauthor_weight = 0
        if paper is None:
            # legacy behaviour: first active paper of the agent
            for paper_id, p in population.active_papers.items():
                if agent_id in p.author_ids:
                    paper = p
                    break
        if paper is not None:
            coauthors = [aid for aid in paper.author_ids if aid != agent_id]
            if coauthors:
                avg_coauthor_weight = np.mean([network.get_friendship_strength(agent_id, cid)
                                               for cid in coauthors])

        # Path-based connectivity (limited sample for efficiency)
        # Only the first 20 entries and min(count/50, 1) are used, so the first 50 entries
        # (same order and values as get_reachable_agents) give identical features.
        reachable = network.get_reachable_agents_prefix(agent_id, 50)
        avg_path_strength = np.mean(list(reachable.values())[:20]) if reachable else 0
        n_reachable = min(len(reachable) / 50, 1)  # normalize

        return np.array([
            degree,
            weighted_degree,
            avg_coauthor_weight,
            avg_path_strength,
            n_reachable
        ], dtype=np.float32)

    @staticmethod
    def _calculate_gini(values):
        """Calculate Gini coefficient for inequality measurement."""
        if not values or sum(values) == 0:
            return 0
        sorted_values = sorted(values)
        n = len(sorted_values)
        cumsum = np.cumsum(sorted_values)
        return (2 * np.sum((np.arange(1, n + 1)) * sorted_values)) / (n * cumsum[-1]) - (n + 1) / n

    @staticmethod
    def _calculate_myopic_gain(agent, paper, author_list, current_position, desired_position=None):
        """Calculate myopic utility gain from potential ultimatum."""
        if current_position <= 0:
            return 0

        agent_id = agent.get_id()
        utility_data = paper.author_utilities.get(agent_id, {})
        u0 = utility_data.get('finish', 50)
        position_utils = utility_data.get('positions', [1.0] * len(author_list))

        # Use desired position if provided, otherwise calculate best achievable
        if desired_position is not None:
            best_position = desired_position
        else:
            best_position = max(0, current_position - 1)

        if best_position >= len(position_utils):
            return 0

        current_utility = u0 * position_utils[current_position]
        best_utility = u0 * position_utils[best_position]

        return max(0, best_utility - current_utility)


class DRLIntegrator:
    """
    Integrates DRL decision making into the simulation.
    Handles both training and inference modes.
    """

    def __init__(self,
                 model_path: Optional[str] = None,
                 training_mode: bool = True,
                 learning_rate: float = 1e-4,
                 gamma: float = 0.99,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.01,
                 epsilon_decay: float = 0.995,
                 buffer_size: int = 10000,
                 batch_size: int = 32,
                 target_update_freq: int = 100,
                 economic_discount: float = 0.05):

        # Initialize model
        self.model = MultiHeadDQN()
        self.target_model = MultiHeadDQN()

        if model_path:
            checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
            self.model.load_state_dict(checkpoint['model_state_dict'])

        self.target_model.load_state_dict(self.model.state_dict())

        # Training parameters
        self.training_mode = training_mode
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.gamma = gamma
        self.epsilon = epsilon_start if training_mode else 0.05  # small epsilon for inference
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.economic_discount = economic_discount

        # Experience replay
        self.replay_buffer = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.steps = 0

        # Track state for computing rewards
        self.state_tracker = {}

    def select_action(self, agent, paper, population, decision_type, **kwargs):
        """
        Select action for the agent based on current state.

        Args:
            agent: Agent making the decision
            paper: Current paper
            population: Population object
            decision_type: 'raise', 'agree', or 'pull'
            **kwargs: Additional context (author_list, desired_position, etc.)

        Returns:
            0 or 1 representing the action
        """
        # Extract state features
        author_list = kwargs.get('author_list', paper.get_author_list())
        desired_position = kwargs.get('desired_position', None)

        paper_features = StateExtractor.extract_paper_features(
            agent, paper, author_list, population, desired_position
        )
        agent_features = StateExtractor.extract_agent_features(
            agent, population, self.economic_discount
        )
        network_features = StateExtractor.extract_network_features(agent, population)

        state = (paper_features, agent_features, network_features)

        # Store state for later reward calculation
        agent_id = agent.get_id()
        paper_id = paper.paper_id
        self.state_tracker[(agent_id, paper_id, decision_type)] = {
            'state': state,
            'agent_utility_before': agent.total_utility,
            'network_degree_before': len(population.network.get_neighbors(agent_id))
        }

        # Select action
        if self.training_mode and random.random() < self.epsilon:
            action = random.choice([0, 1])
        else:
            with torch.no_grad():
                q_values = self.model(
                    torch.FloatTensor(paper_features).unsqueeze(0),
                    torch.FloatTensor(agent_features).unsqueeze(0),
                    torch.FloatTensor(network_features).unsqueeze(0),
                    decision_type
                )
                action = q_values.argmax().item()

        return action

    def process_outcome(self, agent, paper, population, decision_type, action, outcome):
        """
        Process the outcome of a decision and store experience.

        Args:
            agent: Agent who made the decision
            paper: Paper involved
            population: Population object
            decision_type: Type of decision made
            action: Action taken (0 or 1)
            outcome: Outcome dictionary
        """
        if not self.training_mode:
            return

        agent_id = agent.get_id()
        paper_id = paper.paper_id
        key = (agent_id, paper_id, decision_type)

        if key not in self.state_tracker:
            return

        # Get previous state
        prev_data = self.state_tracker[key]
        prev_state = prev_data['state']

        # Calculate reward based on outcome
        reward = self._calculate_reward(
            agent, paper, population, decision_type, action, outcome, prev_data
        )

        # Get next state
        author_list = paper.get_author_list()
        next_paper_features = StateExtractor.extract_paper_features(
            agent, paper, author_list, population
        )
        next_agent_features = StateExtractor.extract_agent_features(
            agent, population, self.economic_discount
        )
        next_network_features = StateExtractor.extract_network_features(agent, population)
        next_state = (next_paper_features, next_agent_features, next_network_features)

        # Check if episode is done
        done = paper.is_completed or paper.is_terminated

        # Store transition
        self.replay_buffer.append((
            prev_state, action, reward, next_state, done, decision_type
        ))

        # Train if buffer is large enough
        if len(self.replay_buffer) >= self.batch_size:
            self.train_step()

        # Clean up tracker
        del self.state_tracker[key]

    def _calculate_reward(self, agent, paper, population, decision_type, action, outcome, prev_data):
        """Calculate reward based on decision outcome."""
        agent_id = agent.get_id()

        # Base reward from utility change
        utility_change = agent.total_utility - prev_data['agent_utility_before']

        # Apply economic discount
        discounted_utility = utility_change / (1 + self.economic_discount * paper.current_week)

        reward = discounted_utility / 100  # normalize

        # Additional rewards/penalties based on outcome
        if decision_type == 'raise':
            if outcome.get('outcome') == 'accepted':
                reward += 0.5  # bonus for successful ultimatum
            elif outcome.get('outcome') == 'terminated':
                reward -= 10.0  # heavy penalty for destruction

        elif decision_type == 'agree':
            # Small reward for maintaining collaboration
            if action == 1:  # agreed
                reward += 0.1

        elif decision_type == 'pull':
            if action == 1 and outcome.get('outcome') == 'withdrawn':
                # Small penalty for backing down
                reward -= 0.2
            elif action == 0 and outcome.get('outcome') == 'terminated':
                # Heavy penalty for insisting and destroying
                reward -= 2.0

        # Network-based shaping reward (optional)
        network_degree_change = len(population.network.get_neighbors(agent_id)) - prev_data['network_degree_before']
        reward += 0.05 * network_degree_change

        return reward

    def train_step(self):
        """Perform one training step using Double DQN."""
        if len(self.replay_buffer) < self.batch_size:
            return None

        # Sample batch
        batch = random.sample(self.replay_buffer, self.batch_size)

        # Initialize losses for each head
        losses = {'raise': [], 'agree': [], 'pull': []}

        for transition in batch:
            state, action, reward, next_state, done, decision_type = transition
            paper_f, agent_f, network_f = state
            next_paper_f, next_agent_f, next_network_f = next_state

            # Current Q value
            current_q = self.model(
                torch.FloatTensor(paper_f).unsqueeze(0),
                torch.FloatTensor(agent_f).unsqueeze(0),
                torch.FloatTensor(network_f).unsqueeze(0),
                decision_type
            )[0, action]

            # Next Q value (Double DQN)
            if not done:
                # Action selection from main network
                next_action = self.model(
                    torch.FloatTensor(next_paper_f).unsqueeze(0),
                    torch.FloatTensor(next_agent_f).unsqueeze(0),
                    torch.FloatTensor(next_network_f).unsqueeze(0),
                    decision_type
                ).argmax(1).item()

                # Q value from target network
                next_q = self.target_model(
                    torch.FloatTensor(next_paper_f).unsqueeze(0),
                    torch.FloatTensor(next_agent_f).unsqueeze(0),
                    torch.FloatTensor(next_network_f).unsqueeze(0),
                    decision_type
                )[0, next_action]
            else:
                next_q = torch.tensor(0.0)

            # Compute target
            target = reward + self.gamma * next_q * (1 - done)

            # Compute loss for this sample
            loss = F.mse_loss(current_q, target.detach())
            losses[decision_type].append(loss)

        # Combine losses from all heads
        total_loss = torch.tensor(0.0)
        for head_losses in losses.values():
            if head_losses:
                total_loss += torch.stack(head_losses).mean()

        # Optimize
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        # Update target network
        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.target_model.load_state_dict(self.model.state_dict())

        return total_loss.item()

    def decay_epsilon(self):
        if self.training_mode:
            old_epsilon = self.epsilon
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
            print(f"    Epsilon decayed from {old_epsilon:.4f} to {self.epsilon:.4f}")

    def save_model(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps
        }, path)

    def load_model(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=torch.device('cpu'))
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.target_model.load_state_dict(self.model.state_dict())
        if self.training_mode:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.epsilon = checkpoint.get('epsilon', 0.1)
            self.steps = checkpoint.get('steps', 0)


class StrategicAgent(Agent):
    """
    Strategic agent that uses DRL for decision making.
    Extends the base Agent class.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.is_strategic = True
        self.ultimatums_agreed = 0
        self.ultimatums_refused = 0
        self.ultimatums_withdrawn = 0

    @classmethod
    def create_strategic_agent(cls, id: int, agent_count: int,
                               exploration_rate_mean: float = 0.5,
                               exploration_rate_std: float = 0.2):
        """Create a strategic agent with random parameters."""
        agent = cls.random(id, agent_count, exploration_rate_mean, exploration_rate_std)
        agent.is_strategic = True
        return agent