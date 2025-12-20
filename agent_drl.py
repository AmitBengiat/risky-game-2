# library imports
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque, namedtuple
import random
from typing import Dict, List, Tuple, Optional, Any
import pickle
import json

# Define the experience tuple structure
Experience = namedtuple('Experience',
                        ['state', 'decision_type', 'action', 'reward', 'next_state', 'done'])


class DRLNetwork(nn.Module):
    """
    Multi-head Deep Q-Network for ultimatum decision making.
    Implements the architecture described in Section 3.3 of the paper.
    """

    def __init__(self,
                 paper_features_dim: int = 12,
                 agent_features_dim: int = 8,
                 network_features_dim: int = 4,
                 hidden_dim: int = 128,
                 trunk_dim: int = 64):
        """
        Initialize the multi-head DQN architecture.

        Args:
            paper_features_dim: Dimension of paper-level features
            agent_features_dim: Dimension of agent-level features
            network_features_dim: Dimension of network-level features
            hidden_dim: Hidden layer dimension for encoders
            trunk_dim: Dimension of the shared trunk layer
        """
        super(DRLNetwork, self).__init__()

        # Paper encoder (φ_paper)
        self.paper_encoder = nn.Sequential(
            nn.Linear(paper_features_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )

        # Agent encoder (φ_agent)
        self.agent_encoder = nn.Sequential(
            nn.Linear(agent_features_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )

        # Network encoder (φ_network)
        self.network_encoder = nn.Sequential(
            nn.Linear(network_features_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )

        # Fusion trunk (f_trunk)
        fusion_input_dim = 3 * (hidden_dim // 2)
        self.fusion_trunk = nn.Sequential(
            nn.Linear(fusion_input_dim, trunk_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(trunk_dim, trunk_dim),
            nn.ReLU()
        )

        # Multi-head Q-outputs for each decision type
        self.q_raise = nn.Linear(trunk_dim, 2)  # raise/not raise ultimatum
        self.q_agree = nn.Linear(trunk_dim, 2)  # agree/refuse ultimatum
        self.q_pull = nn.Linear(trunk_dim, 2)  # pull back/insist after refusal

    def forward(self, state: torch.Tensor, decision_type: str) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            state: Concatenated state vector [paper_features, agent_features, network_features]
            decision_type: One of 'raise', 'agree', 'pull'

        Returns:
            Q-values for the specific decision type
        """
        # Split state into components (assuming they're concatenated)
        # You'll need to adjust these indices based on actual feature dimensions
        paper_end = 12
        agent_end = paper_end + 8

        paper_features = state[..., :paper_end]
        agent_features = state[..., paper_end:agent_end]
        network_features = state[..., agent_end:]

        # Encode each component
        h_paper = self.paper_encoder(paper_features)
        h_agent = self.agent_encoder(agent_features)
        h_network = self.network_encoder(network_features)

        # Concatenate embeddings
        h_concat = torch.cat([h_paper, h_agent, h_network], dim=-1)

        # Pass through fusion trunk
        z = self.fusion_trunk(h_concat)

        # Select appropriate head based on decision type
        if decision_type == 'raise':
            q_values = self.q_raise(z)
        elif decision_type == 'agree':
            q_values = self.q_agree(z)
        elif decision_type == 'pull':
            q_values = self.q_pull(z)
        else:
            raise ValueError(f"Unknown decision type: {decision_type}")

        return q_values


class ReplayBuffer:
    """
    Experience replay buffer for off-policy learning.
    """

    def __init__(self, capacity: int = 100000):
        """
        Initialize replay buffer.

        Args:
            capacity: Maximum number of experiences to store
        """
        self.buffer = deque(maxlen=capacity)

    def push(self, experience: Experience):
        """Add experience to buffer."""
        self.buffer.append(experience)

    def sample(self, batch_size: int) -> List[Experience]:
        """
        Sample batch of experiences.

        Args:
            batch_size: Number of experiences to sample

        Returns:
            List of sampled experiences
        """
        return random.sample(self.buffer, batch_size)

    def __len__(self) -> int:
        """Get current buffer size."""
        return len(self.buffer)


class DRLUltimatumAgent:
    """
    Deep Reinforcement Learning agent for strategic ultimatum decisions.
    Implements centralized training with decentralized execution.
    """

    def __init__(self,
                 paper_features_dim: int = 12,
                 agent_features_dim: int = 8,
                 network_features_dim: int = 4,
                 learning_rate: float = 1e-4,
                 gamma_rl: float = 0.99,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.01,
                 epsilon_decay: float = 0.995,
                 buffer_capacity: int = 100000,
                 batch_size: int = 32,
                 target_update_freq: int = 100):
        """
        Initialize DRL agent.

        Args:
            paper_features_dim: Dimension of paper-level features
            agent_features_dim: Dimension of agent-level features
            network_features_dim: Dimension of network-level features
            learning_rate: Learning rate for optimizer
            gamma_rl: RL discount factor for future rewards
            epsilon_start: Initial exploration rate
            epsilon_end: Minimum exploration rate
            epsilon_decay: Decay rate for exploration
            buffer_capacity: Maximum replay buffer size
            batch_size: Batch size for training
            target_update_freq: Frequency of target network updates
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Create main and target networks
        self.q_network = DRLNetwork(paper_features_dim, agent_features_dim,
                                    network_features_dim).to(self.device)
        self.target_network = DRLNetwork(paper_features_dim, agent_features_dim,
                                         network_features_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())

        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)

        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

        # Training parameters
        self.gamma_rl = gamma_rl
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        # Tracking
        self.steps_done = 0
        self.episodes_done = 0
        self.training_losses = []

    def extract_state_features(self,
                               agent,
                               paper,
                               population,
                               network,
                               author_list: List[int]) -> np.ndarray:
        """
        Extract state features from current environment.
        Implements the state representation described in Section 3.1.

        Args:
            agent: Agent object making the decision
            paper: Current paper object
            population: Population object containing all agents
            network: Network object with friendship graph
            author_list: Current author ordering

        Returns:
            State vector combining paper, agent, and network features
        """
        agent_id = agent.get_id()

        # Paper-level features (x_paper)
        paper_features = []

        # Clique size features
        clique_size = len(paper.author_ids)
        max_clique_size = 15  # From your config
        paper_features.append(clique_size)
        paper_features.append(clique_size / max_clique_size)

        # Contribution features
        total_contrib = sum(paper.contributions.values())
        if total_contrib > 0:
            rel_contrib = paper.contributions[agent_id] / total_contrib
        else:
            rel_contrib = 1.0 / clique_size
        paper_features.append(rel_contrib)

        # Gini coefficient of contributions
        contribs = list(paper.contributions.values())
        if len(contribs) > 1:
            gini = self._calculate_gini(contribs)
        else:
            gini = 0.0
        paper_features.append(gini)

        # Authorship position features
        current_position = author_list.index(agent_id)
        paper_features.append(current_position)
        paper_features.append(current_position / clique_size)
        paper_features.append(1.0 if current_position == 0 else 0.0)  # Is first author
        paper_features.append(1.0 if current_position == clique_size - 1 else 0.0)  # Is last

        # Paper utility parameters (simplified - using agent's utilities)
        utility_data = agent.utilities_by_paper.get(paper.paper_id, {})
        paper_features.append(utility_data.get('finish', 50.0) / 100.0)  # Normalized

        # Temporal status
        progress = paper.current_week / paper.duration_weeks if paper.duration_weeks > 0 else 0
        paper_features.append(progress)
        paper_features.append(1.0 - progress)

        # Myopic gain from best ultimatum
        best_gain = self._calculate_best_ultimatum_gain(agent, paper, author_list)
        paper_features.append(best_gain / 100.0)  # Normalized

        # Agent-level features (x_agent)
        agent_features = []

        # Cumulative utility (normalized)
        agent_features.append(agent.total_utility / 1000.0)

        # Current workload
        agent_features.append(len(agent.current_papers))

        # Ultimatum history stats (need to track these in agent)
        n_raised = getattr(agent, 'n_ultimatums_raised', 0)
        n_agreed = getattr(agent, 'n_ultimatums_agreed', 0)
        n_refused = getattr(agent, 'n_ultimatums_refused', 0)
        n_pulled = getattr(agent, 'n_ultimatums_pulled', 0)
        n_insisted = getattr(agent, 'n_ultimatums_insisted', 0)
        n_destroyed = getattr(agent, 'n_papers_destroyed', 0)

        agent_features.extend([n_raised, n_agreed, n_refused, n_pulled, n_insisted, n_destroyed])

        # Network features (x_network)
        network_features = []

        # Degree and weighted degree
        degree = len(network.get_neighbors(agent_id))
        network_features.append(degree)

        # Weighted degree
        weighted_degree = sum(network.get_friendship_strength(agent_id, neighbor)
                              for neighbor in network.get_neighbors(agent_id))
        network_features.append(weighted_degree)

        # Average reputation with co-authors
        co_author_ids = [aid for aid in paper.author_ids if aid != agent_id]
        if co_author_ids:
            avg_coauthor_weight = np.mean([network.get_friendship_strength(agent_id, cid)
                                           for cid in co_author_ids])
        else:
            avg_coauthor_weight = 0.5
        network_features.append(avg_coauthor_weight)

        # Path-based connectivity (simplified - using degree as proxy)
        #network_features.append(degree / population.n_agents)
        network_features.append(degree / len(population.agents))

        # Combine all features
        state = np.concatenate([paper_features, agent_features, network_features])
        return state.astype(np.float32)

    def select_action(self,
                      state: np.ndarray,
                      decision_type: str,
                      training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Current state vector
            decision_type: Type of decision ('raise', 'agree', 'pull')
            training: Whether in training mode (use exploration)

        Returns:
            Selected action (0 or 1)
        """
        # Epsilon-greedy action selection
        if training and random.random() < self.epsilon:
            return random.randint(0, 1)

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor, decision_type)
            return q_values.argmax(dim=1).item()

    def store_experience(self,
                         state: np.ndarray,
                         decision_type: str,
                         action: int,
                         reward: float,
                         next_state: np.ndarray,
                         done: bool):
        """
        Store experience in replay buffer.

        Args:
            state: Current state
            decision_type: Type of decision
            action: Action taken
            reward: Reward received
            next_state: Resulting state
            done: Whether episode ended
        """
        experience = Experience(state, decision_type, action, reward, next_state, done)
        self.replay_buffer.push(experience)

    def train_step(self):
        """
        Perform one training step using experience replay.
        Implements Double DQN as described in Section 3.4.
        """
        if len(self.replay_buffer) < self.batch_size:
            return

        # Sample batch
        batch = self.replay_buffer.sample(self.batch_size)

        # Prepare batch tensors (fast + consistent)
        states = torch.from_numpy(np.stack([e.state for e in batch])).float().to(self.device)
        next_states = torch.from_numpy(np.stack([e.next_state for e in batch])).float().to(self.device)

        actions = torch.from_numpy(np.array([e.action for e in batch], dtype=np.int64)).to(self.device)
        rewards = torch.from_numpy(np.array([e.reward for e in batch], dtype=np.float32)).to(self.device)
        dones = torch.from_numpy(np.array([e.done for e in batch], dtype=np.float32)).to(self.device)

        # Group by decision type for efficient forward pass
        decision_types = [e.decision_type for e in batch]

        current_q_values = []
        next_q_values = []
        next_q_values_target = []

        for i, dt in enumerate(decision_types):
            # Current Q-values
            q_vals = self.q_network(states[i:i + 1], dt)
            current_q_values.append(q_vals[0, actions[i]].unsqueeze(0))

            # Next Q-values (for action selection in Double DQN)
            next_q = self.q_network(next_states[i:i + 1], dt)
            next_q_values.append(next_q)

            # Target network Q-values
            next_q_target = self.target_network(next_states[i:i + 1], dt)
            next_q_values_target.append(next_q_target)

        current_q_values = torch.cat(current_q_values)

        # Double DQN targets should NOT backprop through target calculation
        with torch.no_grad():
            target_q_values = rewards.clone()

            for i in range(self.batch_size):
                if dones[i] == 1.0:
                    continue

                best_action = next_q_values[i].argmax(dim=1).item()  # int
                target_value = next_q_values_target[i][0, best_action]
                target_q_values[i] = rewards[i] + self.gamma_rl * target_value

        # Compute loss
        loss = F.mse_loss(current_q_values, target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()

        # Track loss
        self.training_losses.append(loss.item())

        # Update target network
        self.steps_done += 1
        if self.steps_done % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

    def update_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save_model(self, filepath: str):
        """
        Save model weights and training state.

        Args:
            filepath: Path to save the model
        """
        checkpoint = {
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps_done': self.steps_done,
            'episodes_done': self.episodes_done,
            'training_losses': self.training_losses
        }
        torch.save(checkpoint, filepath)

    def load_model(self, filepath: str):
        """
        Load model weights and training state.

        Args:
            filepath: Path to load the model from
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.steps_done = checkpoint['steps_done']
        self.episodes_done = checkpoint['episodes_done']
        self.training_losses = checkpoint.get('training_losses', [])

    def _calculate_gini(self, values: List[float]) -> float:
        """
        Calculate Gini coefficient for inequality measurement.

        Args:
            values: List of values

        Returns:
            Gini coefficient (0 = perfect equality, 1 = perfect inequality)
        """
        if not values or len(values) <= 1:
            return 0.0

        sorted_values = sorted(values)
        n = len(sorted_values)
        cumsum = np.cumsum(sorted_values)

        if n == 0 or cumsum[-1] == 0:
            gini = 0.0
        else:
            gini = (2 * np.sum((np.arange(1, n + 1)) * sorted_values)) / (n * cumsum[-1]) - (n + 1) / n

        gini = gini - (n + 1) / n

        return float(gini)

    def _calculate_best_ultimatum_gain(self, agent, paper, author_list: List[int]) -> float:
        """
        Calculate the best possible gain from issuing an ultimatum.

        Args:
            agent: Agent object
            paper: Paper object
            author_list: Current author ordering

        Returns:
            Maximum possible utility gain
        """
        agent_id = agent.get_id()
        if agent_id not in author_list:
            return 0.0

        current_position = author_list.index(agent_id)
        utilities = agent.utilities_by_paper.get(paper.paper_id, {})

        if not utilities:
            return 0.0

        finish_utility = utilities.get('finish', 0)
        position_utilities = utilities.get('positions', [])

        if not position_utilities or current_position >= len(position_utilities):
            return 0.0

        current_utility = finish_utility * position_utilities[current_position]

        # Find best possible position
        best_gain = 0.0
        for better_pos in range(current_position):
            new_utility = finish_utility * position_utilities[better_pos]
            gain = new_utility - current_utility
            best_gain = max(best_gain, gain)

        return best_gain


class DRLTrainer:
    """
    Trainer class for managing the DRL training process.
    """

    def __init__(self,
                 drl_agent: DRLUltimatumAgent,
                 reward_config: Optional[Dict[str, float]] = None):
        """
        Initialize trainer.

        Args:
            drl_agent: DRL agent to train
            reward_config: Configuration for reward shaping
        """
        self.drl_agent = drl_agent

        # Default reward configuration
        self.reward_config = reward_config or {
            'paper_completion_multiplier': 1.0,
            'destruction_penalty': 10.0,
            'reputation_weight': 0.1,
            'network_preservation_weight': 0.05
        }

        self.training_history = {
            'episode_rewards': [],
            'episode_lengths': [],
            'ultimatum_rates': [],
            'completion_rates': [],
            'network_densities': []
        }

    def calculate_reward(self,
                         agent,
                         paper,
                         network,
                         action_type: str,
                         outcome: str,
                         old_network_state: Dict,
                         new_network_state: Dict,
                         additional_data: Optional[Dict] = None) -> float:
        """
        Calculate reward consistent with regular agent logic.

        Args:
            additional_data: Optional dict with extra info like new_position for ultimatums
        """
        agent_id = agent.get_id()
        reward = 0.0

        # 1. Paper completion - use same logic as regular agent
        if outcome == 'completed':
            author_list = paper.get_author_list()
            if agent_id not in author_list:
                return 0.0

            position = author_list.index(agent_id)
            utilities = agent.utilities_by_paper[paper.paper_id]

            paper_utility = utilities['finish'] * utilities['positions'][position]

            # Apply time discounting
            time_elapsed = paper.current_week
            discount_rate = 0.05
            discounted_utility = paper_utility / ((1 + discount_rate) ** time_elapsed)

            reward = discounted_utility

        # 2. Ultimatum accepted - חישוב הרווח האמיתי
        elif outcome == 'accepted' and action_type == 'raise':
            author_list = paper.get_author_list()
            old_position = author_list.index(agent_id)

            # צריך לקבל את המיקום החדש מ-additional_data
            if additional_data and 'new_position' in additional_data:
                new_position = additional_data['new_position']
            else:
                # אם אין מידע, נניח שעברנו למיקום טוב יותר באחד
                new_position = max(0, old_position - 1)

            utilities = agent.utilities_by_paper[paper.paper_id]
            utility_gain = (utilities['positions'][new_position] -
                            utilities['positions'][old_position]) * utilities['finish']

            # נרמל לזמן הנוכחי
            time_elapsed = paper.current_week
            discount_rate = 0.05
            discounted_gain = utility_gain / ((1 + discount_rate) ** time_elapsed)

            reward = discounted_gain

        # 3. Destruction penalty - based on lost utility AND contribution
        elif outcome == 'terminated' and action_type in ['raise', 'pull']:
            contribution = agent.contributions_by_paper.get(paper.paper_id, 0)
            author_list = paper.get_author_list()

            if agent_id in author_list:
                position = author_list.index(agent_id)
                utilities = agent.utilities_by_paper[paper.paper_id]

                lost_utility = utilities['finish'] * utilities['positions'][position]

                lost_contribution = contribution

                reward = -(lost_utility + 2.0 * lost_contribution)
            else:
                reward = -2.0 * contribution

        # 4. Withdrawn ultimatum - small penalty
        elif outcome == 'withdrawn':
            contribution = agent.contributions_by_paper.get(paper.paper_id, 0)
            reward = -0.1 * contribution

        # 5. Network effects
        if self.reward_config['reputation_weight'] > 0:
            old_degree = old_network_state.get('weighted_degree', 0)
            new_degree = new_network_state.get('weighted_degree', 0)
            degree_change = new_degree - old_degree

            if degree_change < 0:
                reward += self.reward_config['reputation_weight'] * degree_change * 2.0
            else:
                reward += self.reward_config['reputation_weight'] * degree_change

        return reward

    def train_episode(self, simulator) -> Dict:
        """
        Train for one complete episode (career).

        Args:
            simulator: Simulator object for running the environment

        Returns:
            Episode statistics
        """
        episode_rewards = []
        episode_length = 0

        # Run simulation
        for step in range(simulator.n_steps):
            # Let simulation progress
            step_results = simulator._run_single_step()

            # Process any ultimatum decisions
            for paper_result in step_results.get('paper_results', []):
                if 'ultimatum' in paper_result and paper_result['ultimatum']:
                    self._process_ultimatum_decision(
                        simulator, paper_result['ultimatum'], episode_rewards
                    )

            episode_length += 1

            # Periodic training
            if len(self.drl_agent.replay_buffer) >= self.drl_agent.batch_size:
                self.drl_agent.train_step()

        # Update exploration rate
        self.drl_agent.update_epsilon()
        self.drl_agent.episodes_done += 1

        # Calculate episode statistics
        total_reward = sum(episode_rewards)
        completion_rate = len(simulator.population.completed_papers) / max(1,
                                                                           len(simulator.population.completed_papers) + len(
                                                                               simulator.population.terminated_papers))

        # Store episode history
        self.training_history['episode_rewards'].append(total_reward)
        self.training_history['episode_lengths'].append(episode_length)
        self.training_history['completion_rates'].append(completion_rate)

        return {
            'total_reward': total_reward,
            'episode_length': episode_length,
            'completion_rate': completion_rate,
            'epsilon': self.drl_agent.epsilon
        }

    def _process_ultimatum_decision(self, simulator, ultimatum_data: Dict, episode_rewards: List):
        agent_id = ultimatum_data['agent_id']
        agent = simulator.population.get_by_id(agent_id)
        paper_id = ultimatum_data.get('paper_id')
        paper = simulator.population.active_papers.get(paper_id)

        if not paper:
            return

        # Get network state before
        old_network_state = {
            'weighted_degree': simulator.population.network.get_weighted_degree(agent_id),
            'n_neighbors': simulator.population.network.get_neighbor_count(agent_id)
        }

        # Extract state
        state = self.drl_agent.extract_state_features(...)

        # Determine decision type and outcome
        if 'desired_position' in ultimatum_data:
            decision_type = 'raise'
            action = 1
            new_position = ultimatum_data.get('desired_position')
            additional_data = {'new_position': new_position}
        else:
            return

        outcome = ultimatum_data['outcome']

        # Get network state after (if changed)
        new_network_state = {
            'weighted_degree': simulator.population.network.get_weighted_degree(agent_id),
            'n_neighbors': simulator.population.network.get_neighbor_count(agent_id)
        }

        # Calculate reward with all needed data
        reward = self.calculate_reward(
            agent, paper, simulator.population.network,
            action_type=decision_type,
            outcome=outcome,
            old_network_state=old_network_state,
            new_network_state=new_network_state,
            additional_data=additional_data
        )

        episode_rewards.append(reward)

        # Store experience
        done = (outcome == 'terminated')
        self.drl_agent.store_experience(state, decision_type, action, reward, state, done)

    def _calculate_simple_reward(self, agent, paper, outcome: str) -> float:
        """
        Simplified reward calculation for training.

        Args:
            agent: Agent object
            paper: Paper object
            outcome: Ultimatum outcome

        Returns:
            Calculated reward
        """
        if outcome == 'accepted':
            return 10.0  # Positive reward for successful ultimatum
        elif outcome == 'withdrawn':
            return -5.0  # Small penalty for backing down
        elif outcome == 'terminated':
            return -50.0  # Large penalty for destroying paper
        return 0.0

    def save_training_history(self, filepath: str):
        """
        Save training history to file.

        Args:
            filepath: Path to save history
        """
        with open(filepath, 'w') as f:
            json.dump(self.training_history, f, indent=2)