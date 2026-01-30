"""
ULTRA-ROBUST GPU-accelerated Deep Q-Network (DQN) agent for OSPF routing.
Handles all observation types (tuple, dict, numpy, tensor) and Gym/Gymnasium APIs.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import deque, namedtuple
import random
from typing import Tuple, Optional, Dict, Union, Any
import warnings


# Experience tuple
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


def sanitize_observation(obs: Any, expected_size: Optional[int] = None, device: Optional[torch.device] = None) -> torch.Tensor:
    """
    Universal observation sanitizer - handles ALL observation types.

    Supports:
    - Tuples: (obs, info) from Gymnasium
    - Dicts: {key: value} observations
    - NumPy arrays
    - PyTorch tensors
    - Lists
    - Scalars

    Args:
        obs: Observation in any format
        expected_size: Expected flattened feature size (for validation)
        device: Target device for tensor

    Returns:
        Sanitized torch.Tensor of shape [1, features] on target device

    Raises:
        ValueError: If observation cannot be converted or size mismatch detected
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    original_obs = obs
    obs_type = type(obs).__name__

    try:
        # Step 1: Handle tuple observations (Gymnasium API)
        if isinstance(obs, tuple):
            if len(obs) >= 1:
                obs = obs[0]  # Extract observation from (obs, info)
            else:
                raise ValueError(f"Empty tuple observation received: {original_obs}")

        # Step 2: Handle dict observations
        if isinstance(obs, dict):
            # Concatenate all dict values (sorted by keys for consistency)
            obs_list = []
            for key in sorted(obs.keys()):
                val = obs[key]
                if isinstance(val, (np.ndarray, list)):
                    obs_list.append(np.array(val).flatten())
                elif isinstance(val, torch.Tensor):
                    obs_list.append(val.cpu().numpy().flatten())
                else:
                    obs_list.append(np.array([val]))
            obs = np.concatenate(obs_list)

        # Step 3: Convert to numpy array
        if isinstance(obs, torch.Tensor):
            obs = obs.cpu().numpy()
        elif not isinstance(obs, np.ndarray):
            obs = np.array(obs)

        # Step 4: Handle object dtype (nested arrays)
        if obs.dtype == object:
            try:
                obs = np.array(obs.tolist(), dtype=np.float32)
            except (ValueError, TypeError) as e:
                raise ValueError(f"Cannot convert object dtype observation to float32: {e}")

        # Step 5: Ensure float32 dtype
        obs = obs.astype(np.float32)

        # Step 6: Flatten to 1D
        obs_flat = obs.flatten()

        # Step 7: Validate size if expected_size provided
        if expected_size is not None and obs_flat.shape[0] != expected_size:
            raise ValueError(
                f"Observation size mismatch!\n"
                f"  Expected size: {expected_size}\n"
                f"  Actual size: {obs_flat.shape[0]}\n"
                f"  Original obs type: {obs_type}\n"
                f"  Original obs: {original_obs}\n"
                f"  Flattened shape: {obs_flat.shape}\n"
                f"SUGGESTION: Update state_size parameter to {obs_flat.shape[0]} or fix observation generation."
            )

        # Step 8: Convert to PyTorch tensor with batch dimension
        obs_tensor = torch.from_numpy(obs_flat).unsqueeze(0).to(device)

        return obs_tensor

    except Exception as e:
        # Comprehensive error reporting
        print("\n" + "="*80)
        print("OBSERVATION SANITIZATION ERROR")
        print("="*80)
        print(f"Original observation type: {obs_type}")
        print(f"Original observation: {original_obs}")
        if isinstance(obs, np.ndarray):
            print(f"NumPy array shape: {obs.shape}, dtype: {obs.dtype}")
        print(f"Expected size: {expected_size}")
        print(f"Error: {e}")
        print("="*80 + "\n")
        raise


class DQNNetwork(nn.Module):
    """Deep Q-Network with automatic shape handling."""

    def __init__(self, state_size: int = 160, action_size: int = 40, hidden_sizes: Tuple[int, ...] = (512, 256, 128)):
        """Initialize DQN network.

        Args:
            state_size: Size of state vector
            action_size: Number of possible actions
            hidden_sizes: Sizes of hidden layers
        """
        super(DQNNetwork, self).__init__()

        self.state_size = state_size
        self.action_size = action_size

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
        """Forward pass through network with automatic shape fixing.

        Args:
            x: Input state tensor

        Returns:
            Q-values for all actions
        """
        original_shape = x.shape

        try:
            # Automatic shape handling
            if x.dim() == 1:
                x = x.unsqueeze(0)  # [D] -> [1, D]
            elif x.dim() > 2:
                x = x.view(x.size(0), -1)  # [B, ...] -> [B, D]

            # Ensure 2D tensor
            if x.dim() != 2:
                raise ValueError(f"Cannot handle {x.dim()}-dimensional input")

            # Validate feature dimension
            if x.size(-1) != self.fc1.in_features:
                raise ValueError(
                    f"Input feature dimension mismatch in forward pass!\n"
                    f"  Input shape: {original_shape} -> {x.shape}\n"
                    f"  Expected features: {self.fc1.in_features}\n"
                    f"  Actual features: {x.size(-1)}\n"
                    f"  Input dtype: {x.dtype}\n"
                    f"  Input device: {x.device}\n"
                    f"SUGGESTION: Ensure state_size={x.size(-1)} in DQNAgent initialization"
                )

            # Forward pass through layers
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = F.relu(self.fc3(x))
            return self.fc4(x)

        except Exception as e:
            print("\n" + "="*80)
            print("NETWORK FORWARD PASS ERROR")
            print("="*80)
            print(f"Original input shape: {original_shape}")
            print(f"Current shape: {x.shape}")
            print(f"Input dtype: {x.dtype}")
            print(f"Input device: {x.device}")
            print(f"Expected input features: {self.fc1.in_features}")
            print(f"fc1: {self.fc1.in_features} -> {self.fc1.out_features}")
            print(f"fc2: {self.fc2.in_features} -> {self.fc2.out_features}")
            print(f"fc3: {self.fc3.in_features} -> {self.fc3.out_features}")
            print(f"fc4: {self.fc4.in_features} -> {self.fc4.out_features}")
            print(f"Error: {e}")
            print("="*80 + "\n")
            raise


class ReplayBuffer:
    """GPU-optimized experience replay buffer with robust sampling."""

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
        # Ensure states are numpy arrays and flattened
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()
        if isinstance(next_state, torch.Tensor):
            next_state = next_state.cpu().numpy()

        state = np.array(state).flatten()
        next_state = np.array(next_state).flatten()

        self.buffer.append(Experience(state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Sample batch of experiences with robust error handling.

        Args:
            batch_size: Number of experiences to sample

        Returns:
            Tuple of batched tensors on GPU
        """
        experiences = random.sample(self.buffer, batch_size)

        try:
            # Separate and stack experiences with explicit flattening
            states = np.vstack([
                e.state.flatten() if hasattr(e.state, 'flatten') else np.array(e.state).flatten()
                for e in experiences
            ])
            actions = np.array([e.action for e in experiences])
            rewards = np.array([e.reward for e in experiences])
            next_states = np.vstack([
                e.next_state.flatten() if hasattr(e.next_state, 'flatten') else np.array(e.next_state).flatten()
                for e in experiences
            ])
            dones = np.array([e.done for e in experiences], dtype=np.float32)

            # Convert to GPU tensors
            states_t = torch.FloatTensor(states).to(self.device, non_blocking=True)
            actions_t = torch.LongTensor(actions).to(self.device, non_blocking=True)
            rewards_t = torch.FloatTensor(rewards).to(self.device, non_blocking=True)
            next_states_t = torch.FloatTensor(next_states).to(self.device, non_blocking=True)
            dones_t = torch.FloatTensor(dones).to(self.device, non_blocking=True)

            return states_t, actions_t, rewards_t, next_states_t, dones_t

        except Exception as e:
            print("\n" + "="*80)
            print("REPLAY BUFFER SAMPLING ERROR")
            print("="*80)
            print(f"Batch size: {batch_size}")
            print(f"Buffer size: {len(self.buffer)}")
            if len(experiences) > 0:
                print(f"First experience state shape: {experiences[0].state.shape if hasattr(experiences[0].state, 'shape') else 'N/A'}")
                print(f"First experience state type: {type(experiences[0].state)}")
            print(f"Error: {e}")
            print("="*80 + "\n")
            raise

    def __len__(self) -> int:
        """Get buffer size."""
        return len(self.buffer)


class RobustDQNAgent:
    """Ultra-robust GPU-accelerated DQN agent with comprehensive error handling."""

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
            warnings.warn("CUDA not available! Training will be slower on CPU.")

        print(f"Robust DQN Agent using device: {self.device}")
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

        if self.device.type == 'cuda':
            self.scaler = torch.amp.GradScaler('cuda')
            torch.backends.cudnn.benchmark = True
        else:
            self.scaler = None

    def select_action(self, state: Any, training: bool = True) -> int:
        """Select action using epsilon-greedy policy with robust state handling.

        Args:
            state: Current state (any format)
            training: Whether in training mode

        Returns:
            Selected action
        """
        try:
            if training and random.random() < self.epsilon:
                return random.randrange(self.action_size)

            with torch.no_grad():
                # Sanitize observation with validation
                state_tensor = sanitize_observation(state, self.state_size, self.device)
                q_values = self.q_network(state_tensor)
                return q_values.argmax().item()

        except Exception as e:
            print("\n" + "="*80)
            print("ACTION SELECTION ERROR")
            print("="*80)
            print(f"State type: {type(state)}")
            print(f"State: {state}")
            print(f"Training mode: {training}")
            print(f"Error: {e}")
            print("="*80 + "\n")
            raise

    def store_experience(self, state: Any, action: int, reward: float, next_state: Any, done: bool):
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
        """Perform one training step with robust error handling.

        Returns:
            Loss value if training occurred
        """
        if len(self.memory) < self.batch_size:
            return None

        try:
            # Sample batch
            states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

            # Use mixed precision for faster training (if CUDA available)
            if self.scaler is not None:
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
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # CPU training (no mixed precision)
                current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))

                with torch.no_grad():
                    next_q_values = self.target_network(next_states).max(1)[0]
                    target_q_values = rewards + (self.gamma * next_q_values * (1 - dones))

                loss = F.mse_loss(current_q_values.squeeze(), target_q_values)

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()

            # Update target network
            if self.steps % self.target_update_freq == 0:
                self.target_network.load_state_dict(self.q_network.state_dict())

            return loss.item()

        except Exception as e:
            print("\n" + "="*80)
            print("TRAINING STEP ERROR")
            print("="*80)
            print(f"Buffer size: {len(self.memory)}")
            print(f"Batch size: {self.batch_size}")
            print(f"Steps: {self.steps}")
            print(f"Error: {e}")
            print("="*80 + "\n")
            raise

    def save(self, path: str):
        """Save model checkpoint."""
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
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state'])
        self.target_network.load_state_dict(checkpoint['target_network_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.steps = checkpoint['steps']
        self.episodes = checkpoint['episodes']
        self.epsilon = checkpoint['epsilon']
        print(f"Model loaded from {path}")

    def get_stats(self) -> Dict:
        """Get agent statistics."""
        return {
            'steps': self.steps,
            'episodes': self.episodes,
            'epsilon': self.epsilon,
            'buffer_size': len(self.memory),
            'gpu_memory_allocated': torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0,
            'gpu_memory_cached': torch.cuda.memory_reserved() / 1e9 if torch.cuda.is_available() else 0
        }


# Backward compatibility: alias for existing code
DQNAgent = RobustDQNAgent
