"""
GPU-accelerated Deep Q-Network (DQN) agent for OSPF routing.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import deque, namedtuple
import random
from typing import Tuple, Optional, Dict


# Experience tuple
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class DQNNetwork(nn.Module):
    """Deep Q-Network with GPU optimization."""

    def __init__(self, state_size: int = 160, action_size: int = 40, hidden_sizes: Tuple[int, ...] = (512, 256, 128)):
        """Initialize DQN network.

        Args:
            state_size: Size of state vector
            action_size: Number of possible actions
            hidden_sizes: Sizes of hidden layers
        """
        super(DQNNetwork, self).__init__()

        self.fc1 = nn.Linear(state_size, hidden_sizes[0])
        self.fc2 = nn.Linear(hidden_sizes[0], hidden_sizes[1])
        self.fc3 = nn.Linear(hidden_sizes[1], hidden_sizes[2])
        self.fc4 = nn.Linear(hidden_sizes[2], action_size)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize network weights."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through network.

        Args:
            x: Input state tensor

        Returns:
            Q-values for all actions
        """
        # Ensure proper input shape handling
        if x.dim() == 1:
            x = x.unsqueeze(0)  # Add batch dimension: [D] -> [1, D]
        elif x.dim() > 2:
            x = x.flatten(start_dim=1)  # Flatten: [B, ...] -> [B, D]

        # Validate and reshape if needed
        if x.size(-1) != self.fc1.in_features:
            expected_size = self.fc1.in_features
            actual_size = x.size(-1)
            raise ValueError(
                f"Input feature size mismatch: expected {expected_size}, got {actual_size}. "
                f"Input shape: {x.shape}"
            )

        # Forward pass through layers
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)


class ReplayBuffer:
    """GPU-optimized experience replay buffer."""

    def __init__(self, capacity: int = 200000, device: str = 'cuda'):
        """Initialize replay buffer.

        Args:
            capacity: Maximum buffer size
            device: Device for tensor storage
        """
        self.buffer = deque(maxlen=capacity)
        self.device = device

    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool):
        """Add experience to buffer.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Episode termination flag
        """
        self.buffer.append(Experience(state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Sample batch of experiences.

        Args:
            batch_size: Number of experiences to sample

        Returns:
            Tuple of batched tensors on GPU
        """
        experiences = random.sample(self.buffer, batch_size)

        # Separate and stack experiences with proper shape handling
        # Ensure all states are flattened to 1D before stacking
        states = np.vstack([e.state.flatten() if hasattr(e.state, 'flatten') else np.array(e.state).flatten()
                           for e in experiences])
        actions = np.array([e.action for e in experiences])
        rewards = np.array([e.reward for e in experiences])
        next_states = np.vstack([e.next_state.flatten() if hasattr(e.next_state, 'flatten') else np.array(e.next_state).flatten()
                                for e in experiences])
        dones = np.array([e.done for e in experiences], dtype=np.float32)

        # Convert to GPU tensors with pinned memory for faster transfer
        states_t = torch.FloatTensor(states).to(self.device, non_blocking=True)
        actions_t = torch.LongTensor(actions).to(self.device, non_blocking=True)
        rewards_t = torch.FloatTensor(rewards).to(self.device, non_blocking=True)
        next_states_t = torch.FloatTensor(next_states).to(self.device, non_blocking=True)
        dones_t = torch.FloatTensor(dones).to(self.device, non_blocking=True)

        return states_t, actions_t, rewards_t, next_states_t, dones_t

    def __len__(self) -> int:
        """Get buffer size."""
        return len(self.buffer)


class DQNAgent:
    """GPU-accelerated DQN agent for routing optimization."""

    @staticmethod
    def _prep_obs(obs, device: torch.device) -> torch.Tensor:
        """Preprocess observation to tensor.

        Args:
            obs: Raw observation (may be tuple or array)
            device: Target device

        Returns:
            Preprocessed tensor of shape (1, D)
        """
        # Handle tuple observations (e.g., from gymnasium)
        if isinstance(obs, tuple):
            obs = obs[0]

        # Convert to numpy array if needed
        if isinstance(obs, np.ndarray):
            if obs.dtype == object:
                obs = np.array(obs.tolist(), dtype=np.float32)
            else:
                obs = obs.astype(np.float32)
        else:
            obs = np.array(obs, dtype=np.float32)

        # Flatten to 1D and add batch dimension
        obs_flat = obs.reshape(-1)
        return torch.from_numpy(obs_flat).unsqueeze(0).to(device)

    def __init__(
        self,
        state_size: int = 160,
        action_size: int = 40,
        lr: float = 1e-4,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay_steps: int = 50000,
        batch_size: int = 512,
        buffer_size: int = 200000,
        target_update_freq: int = 1000,
        device: Optional[str] = None
    ):
        """Initialize DQN agent.

        Args:
            state_size: Dimension of state space
            action_size: Dimension of action space
            lr: Learning rate
            gamma: Discount factor
            epsilon: Initial exploration rate
            epsilon_min: Minimum exploration rate
            epsilon_decay_steps: Steps to decay epsilon
            batch_size: Batch size for training
            buffer_size: Replay buffer capacity
            target_update_freq: Target network update frequency
            device: Device for computation
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available! This agent requires GPU.")

        print(f"DQN Agent using device: {self.device}")
        if self.device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name()}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = (epsilon - epsilon_min) / epsilon_decay_steps

        self.q_network = DQNNetwork(state_size, action_size).to(self.device)
        self.target_network = DQNNetwork(state_size, action_size).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.memory = ReplayBuffer(buffer_size, self.device)

        self.steps = 0
        self.episodes = 0

        self.scaler = torch.amp.GradScaler('cuda')
        torch.backends.cudnn.benchmark = True

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Select action using epsilon-greedy policy.

        Args:
            state: Current state
            training: Whether in training mode

        Returns:
            Selected action
        """
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_size)

        state_tensor = torch.as_tensor(state, device=self.device, dtype=torch.float32)
        if state_tensor.dim() == 1:
            state_tensor = state_tensor.unsqueeze(0)

        if training:
            with torch.no_grad():
                q_values = self.q_network(state_tensor)
        else:
            with torch.inference_mode():
                self.q_network.eval()
                q_values = self.q_network(state_tensor)
                self.q_network.train()

        return q_values.argmax().item()

    def store_experience(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool):
        """Store experience in replay buffer.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Episode done flag
        """
        self.memory.push(state, action, reward, next_state, done)
        self.steps += 1

        # Update epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon -= self.epsilon_decay

    def train_step(self) -> Optional[float]:
        """Perform one training step.

        Returns:
            Loss value if training occurred
        """
        if len(self.memory) < self.batch_size:
            return None

        # Sample batch
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        # Use mixed precision for faster training
        with torch.amp.autocast('cuda'):
            # Current Q-values
            current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))

            # Next Q-values from target network
            with torch.no_grad():
                next_q_values = self.target_network(next_states).max(1)[0]
                target_q_values = rewards + (self.gamma * next_q_values * (1 - dones))

            # Compute loss
            loss = F.mse_loss(current_q_values.squeeze(), target_q_values)

        # Backward pass with mixed precision
        self.optimizer.zero_grad(set_to_none=True)  # More efficient than zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        # Update target network
        if self.steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return loss.item()

    def save(self, path: str):
        """Save model checkpoint.

        Args:
            path: Path to save checkpoint
        """
        checkpoint = {
            'q_network_state': self.q_network.state_dict(),
            'target_network_state': self.target_network.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'steps': self.steps,
            'episodes': self.episodes,
            'epsilon': self.epsilon
        }
        torch.save(checkpoint, path)
        print(f"Model saved to {path}")

    def load(self, path: str):
        """Load model checkpoint.

        Args:
            path: Path to load checkpoint
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state'])
        self.target_network.load_state_dict(checkpoint['target_network_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.steps = checkpoint['steps']
        self.episodes = checkpoint['episodes']
        self.epsilon = checkpoint['epsilon']
        print(f"Model loaded from {path}")

    def get_stats(self) -> Dict:
        """Get agent statistics.

        Returns:
            Dictionary of current stats
        """
        return {
            'steps': self.steps,
            'episodes': self.episodes,
            'epsilon': self.epsilon,
            'buffer_size': len(self.memory),
            'gpu_memory_allocated': torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0,
            'gpu_memory_cached': torch.cuda.memory_reserved() / 1e9 if torch.cuda.is_available() else 0
        }