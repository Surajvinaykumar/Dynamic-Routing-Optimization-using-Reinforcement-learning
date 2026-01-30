"""
OpenAI Gym environment for OSPF routing with RL.
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import networkx as nx
import torch
from typing import Tuple, Dict, Optional, Any


class OspfRLEnv(gym.Env):
    """OpenAI Gym environment for learning optimal routing in OSPF networks."""

    def __init__(self, network_path: str = 'network_40nodes.gpickle'):
        """Initialize OSPF RL environment.

        Args:
            network_path: Path to saved network graph
        """
        super().__init__()

        # Load network
        import pickle
        with open(network_path, 'rb') as f:
            self.G = pickle.load(f)
        self.num_nodes = self.G.number_of_nodes()

        # Load precomputed OSPF matrices
        self.ospf_next_hop = np.load('next_hop_matrix.npy')
        self.ospf_distances = np.load('distance_matrix.npy')

        # Build adjacency structures
        self.adjacency = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
        self.latency_matrix = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
        self.capacity_matrix = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)

        for u, v, data in self.G.edges(data=True):
            self.adjacency[u, v] = data['link_cost']
            self.adjacency[v, u] = data['link_cost']
            self.latency_matrix[u, v] = data['latency']
            self.latency_matrix[v, u] = data['latency']
            self.capacity_matrix[u, v] = data['capacity']
            self.capacity_matrix[v, u] = data['capacity']

        # Define observation space
        # [one-hot current node (40) + link costs (40) + latencies (40) + throughputs (40)]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(160,), dtype=np.float32
        )

        # Define action space (next hop selection)
        self.action_space = spaces.Discrete(self.num_nodes)

        # Episode state
        self.current_node: Optional[int] = None
        self.source: Optional[int] = None
        self.destination: Optional[int] = None
        self.path_latency: float = 0.0
        self.hop_count: int = 0
        self.max_hops: int = 20
        self.visited_nodes: set = set()

        # Throughput tracking (simulated)
        self.edge_throughput = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)

        # GPU device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def reset(self) -> np.ndarray:
        """Reset environment for new episode.

        Returns:
            Initial observation
        """
        # Random source and destination
        self.source = np.random.randint(0, self.num_nodes)
        self.destination = np.random.randint(0, self.num_nodes)

        while self.source == self.destination:
            self.destination = np.random.randint(0, self.num_nodes)

        self.current_node = self.source
        self.path_latency = 0.0
        self.hop_count = 0
        self.visited_nodes = {self.source}

        # Reset edge throughput
        self.edge_throughput *= 0.95  # Decay old traffic

        return self._get_observation()

    def _get_observation(self) -> np.ndarray:
        """Get current observation vector.

        Returns:
            Observation array of shape (160,)
        """
        obs = np.zeros(160, dtype=np.float32)

        # One-hot encode current node
        obs[self.current_node] = 1.0

        # Link costs to neighbors (0 if not neighbor)
        obs[40:80] = self.adjacency[self.current_node]

        # Latencies to neighbors
        obs[80:120] = self.latency_matrix[self.current_node]

        # Normalized throughput from current node
        current_throughput = self.edge_throughput[self.current_node]
        max_throughput = np.maximum(current_throughput.max(), 1.0)
        obs[120:160] = current_throughput / max_throughput

        return obs

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Execute one step in the environment.

        Args:
            action: Next hop node ID (0-39)

        Returns:
            Tuple of (observation, reward, done, info)
        """
        info = {'valid_action': False, 'reached_destination': False}

        # Check if action is valid (must be a neighbor)
        if action not in self.G.neighbors(self.current_node) and action != self.current_node:
            # Invalid action - no-op
            reward = 0.0
            done = self.hop_count >= self.max_hops
            return self._get_observation(), reward, done, info

        # Valid action
        info['valid_action'] = True
        prev_node = self.current_node

        # Move to next node
        if action != self.current_node:
            self.current_node = action
            self.hop_count += 1

            # Add latency
            step_latency = self.latency_matrix[prev_node, action]
            self.path_latency += step_latency

            # Update throughput
            self.edge_throughput[prev_node, action] += np.random.uniform(10, 50)  # Simulated flow

            # Track visited nodes
            self.visited_nodes.add(action)

        # Check if reached destination
        if self.current_node == self.destination:
            info['reached_destination'] = True
            done = True

            # Calculate OSPF baseline latency for this src-dst pair
            ospf_path = self._get_ospf_path(self.source, self.destination)
            ospf_latency = self._calculate_path_latency(ospf_path)

            # Reward based on latency comparison
            if self.path_latency < ospf_latency * 0.95:  # 5% improvement threshold
                reward = 1.0
            elif self.path_latency > ospf_latency * 1.05:  # 5% worse threshold
                reward = -1.0
            else:
                reward = 0.0

            info['rl_latency'] = self.path_latency
            info['ospf_latency'] = ospf_latency
            info['improvement'] = (ospf_latency - self.path_latency) / ospf_latency * 100

        else:
            # Step reward (small negative to encourage shorter paths)
            reward = -0.01
            done = self.hop_count >= self.max_hops

            # Check for loops
            if action in self.visited_nodes:
                reward -= 0.1  # Penalty for revisiting nodes

        return self._get_observation(), reward, done, info

    def _get_ospf_path(self, src: int, dst: int) -> list:
        """Get OSPF shortest path.

        Args:
            src: Source node
            dst: Destination node

        Returns:
            List of nodes in path
        """
        path = [src]
        current = src

        while current != dst:
            next_hop = int(self.ospf_next_hop[current, dst])
            path.append(next_hop)
            current = next_hop

            if len(path) > self.max_hops:
                break

        return path

    def _calculate_path_latency(self, path: list) -> float:
        """Calculate total latency for a path.

        Args:
            path: List of nodes

        Returns:
            Total path latency in ms
        """
        latency = 0.0
        for i in range(len(path) - 1):
            latency += self.latency_matrix[path[i], path[i + 1]]
        return latency

    def render(self, mode: str = 'human') -> Optional[np.ndarray]:
        """Render environment state.

        Args:
            mode: Rendering mode

        Returns:
            Rendered frame if mode is 'rgb_array'
        """
        if mode == 'human':
            print(f"Current: {self.current_node}, Destination: {self.destination}")
            print(f"Path latency: {self.path_latency:.2f} ms, Hops: {self.hop_count}")
        return None

    def close(self) -> None:
        """Clean up resources."""
        pass


# Register environment
from gymnasium.envs.registration import register
register(
    id='OspfRLEnv-v0',
    entry_point='envs.ospf_rl_env:OspfRLEnv',
    max_episode_steps=20
)