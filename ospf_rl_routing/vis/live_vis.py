"""
Live visualization of DQN routing agent in action.
"""
import os
import sys
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyBboxPatch
import torch
import time
from typing import Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.ospf_rl_env import OspfRLEnv
from agents.dqn_agent import DQNAgent


class LiveVisualizer:
    """Real-time visualization of packet routing."""

    def __init__(self, env: OspfRLEnv, agent: DQNAgent):
        """Initialize visualizer.

        Args:
            env: OSPF RL environment
            agent: Trained DQN agent
        """
        self.env = env
        self.agent = agent
        self.G = env.G

        # Setup figure
        self.fig, self.axes = plt.subplots(2, 2, figsize=(15, 12))
        self.fig.suptitle('DQN Routing Agent - Live Visualization', fontsize=16, fontweight='bold')

        # Position layout
        self.pos = nx.spring_layout(self.G, k=2, iterations=50, seed=42)

        # Visualization state
        self.current_path = []
        self.ospf_path = []
        self.packet_position = None
        self.cumulative_latency = 0
        self.hop_count = 0

    def reset_episode(self):
        """Reset for new routing episode."""
        self.current_path = []
        self.ospf_path = []
        self.cumulative_latency = 0
        self.hop_count = 0
        self.packet_position = None

    def draw_network(self, ax, title: str):
        """Draw network topology.

        Args:
            ax: Matplotlib axis
            title: Subplot title
        """
        ax.clear()
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.axis('off')

        # Draw edges with utilization coloring
        edge_colors = []
        edge_widths = []

        for u, v in self.G.edges():
            utilization = self.env.edge_throughput[u, v] / self.env.capacity_matrix[u, v]
            utilization = min(utilization, 1.0)

            # Color based on utilization
            if utilization < 0.3:
                color = 'green'
            elif utilization < 0.7:
                color = 'orange'
            else:
                color = 'red'

            edge_colors.append(color)
            edge_widths.append(1 + utilization * 3)

        nx.draw_networkx_edges(
            self.G, self.pos, ax=ax,
            edge_color=edge_colors, width=edge_widths,
            alpha=0.6
        )

        # Draw nodes
        node_colors = ['lightblue'] * self.G.number_of_nodes()

        if self.env.source is not None:
            node_colors[self.env.source] = 'green'
        if self.env.destination is not None:
            node_colors[self.env.destination] = 'red'
        if self.packet_position is not None:
            node_colors[self.packet_position] = 'yellow'

        nx.draw_networkx_nodes(
            self.G, self.pos, ax=ax,
            node_color=node_colors, node_size=300,
            edgecolors='black', linewidths=1
        )

        # Draw labels
        nx.draw_networkx_labels(self.G, self.pos, ax=ax, font_size=8)

        # Highlight current path
        if len(self.current_path) > 1:
            path_edges = [(self.current_path[i], self.current_path[i+1])
                         for i in range(len(self.current_path)-1)]
            nx.draw_networkx_edges(
                self.G, self.pos, ax=ax,
                edgelist=path_edges, edge_color='blue',
                width=3, alpha=0.8
            )

    def draw_metrics(self, ax):
        """Draw routing metrics panel.

        Args:
            ax: Matplotlib axis
        """
        ax.clear()
        ax.set_title('Routing Metrics', fontsize=12, fontweight='bold')
        ax.axis('off')

        metrics_text = f"""
        Source Node: {self.env.source if self.env.source is not None else '-'}
        Destination Node: {self.env.destination if self.env.destination is not None else '-'}
        Current Position: {self.packet_position if self.packet_position is not None else '-'}

        Hop Count: {self.hop_count}
        Cumulative Latency: {self.cumulative_latency:.2f} ms

        Agent Epsilon: {self.agent.epsilon:.3f}
        Buffer Size: {len(self.agent.memory)}
        """

        ax.text(0.1, 0.5, metrics_text, fontsize=10, verticalalignment='center',
                family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    def draw_comparison(self, ax):
        """Draw DQN vs OSPF comparison.

        Args:
            ax: Matplotlib axis
        """
        ax.clear()
        ax.set_title('DQN vs OSPF Comparison', fontsize=12, fontweight='bold')

        if self.env.source is not None and self.env.destination is not None:
            # Get OSPF path
            ospf_path = self.env._get_ospf_path(self.env.source, self.env.destination)
            ospf_latency = self.env._calculate_path_latency(ospf_path)

            # Current DQN metrics
            dqn_latency = self.cumulative_latency
            dqn_hops = self.hop_count

            # Bar chart comparison
            categories = ['Latency (ms)', 'Hop Count']
            ospf_values = [ospf_latency, len(ospf_path) - 1]
            dqn_values = [dqn_latency, dqn_hops]

            x = np.arange(len(categories))
            width = 0.35

            ax.bar(x - width/2, ospf_values, width, label='OSPF', color='orange')
            ax.bar(x + width/2, dqn_values, width, label='DQN', color='blue')

            ax.set_xlabel('Metric')
            ax.set_xticks(x)
            ax.set_xticklabels(categories)
            ax.legend()
            ax.grid(True, alpha=0.3)

            # Add improvement percentage
            if ospf_latency > 0:
                improvement = (ospf_latency - dqn_latency) / ospf_latency * 100
                ax.text(0.5, 0.95, f'Latency Improvement: {improvement:.1f}%',
                       transform=ax.transAxes, ha='center', fontsize=10,
                       bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
        else:
            ax.text(0.5, 0.5, 'Waiting for episode...', ha='center', va='center',
                   transform=ax.transAxes, fontsize=12)

    def draw_utilization_heatmap(self, ax):
        """Draw edge utilization heatmap.

        Args:
            ax: Matplotlib axis
        """
        ax.clear()
        ax.set_title('Network Utilization Heatmap', fontsize=12, fontweight='bold')

        # Create utilization matrix
        util_matrix = np.zeros((self.env.num_nodes, self.env.num_nodes))
        for u, v in self.G.edges():
            if self.env.capacity_matrix[u, v] > 0:
                util_matrix[u, v] = self.env.edge_throughput[u, v] / self.env.capacity_matrix[u, v]
                util_matrix[v, u] = util_matrix[u, v]

        im = ax.imshow(util_matrix, cmap='RdYlGn_r', vmin=0, vmax=1, aspect='auto')
        ax.set_xlabel('Node ID')
        ax.set_ylabel('Node ID')

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Utilization', rotation=270, labelpad=15)

    def update_frame(self, frame: int):
        """Update visualization frame.

        Args:
            frame: Frame number
        """
        # Run one step of the environment
        if frame == 0 or self.env.current_node == self.env.destination:
            # Reset for new episode
            self.reset_episode()
            state = self.env.reset()
            self.packet_position = self.env.current_node
            self.current_path = [self.env.current_node]

        # Get action from agent
        state = self.env._get_observation()
        action = self.agent.select_action(state, training=False)

        # Step environment
        next_state, reward, done, info = self.env.step(action)

        # Update visualization state
        if info.get('valid_action', False):
            self.packet_position = self.env.current_node
            self.current_path.append(self.env.current_node)
            self.cumulative_latency = self.env.path_latency
            self.hop_count = self.env.hop_count

        # Draw all panels
        self.draw_network(self.axes[0, 0], 'Network Topology & Packet Position')
        self.draw_metrics(self.axes[0, 1])
        self.draw_comparison(self.axes[1, 0])
        self.draw_utilization_heatmap(self.axes[1, 1])

        plt.tight_layout()

    def run(self, duration_seconds: int = 30):
        """Run live visualization.

        Args:
            duration_seconds: Duration to run visualization
        """
        print(f"Starting live visualization for {duration_seconds} seconds...")
        print("Close the window to stop early.")
        print("The visualization will show the DQN agent making routing decisions in real-time!")

        # Create animation
        frames = duration_seconds * 2  # 2 FPS
        anim = animation.FuncAnimation(
            self.fig, self.update_frame,
            frames=frames, interval=500,  # 500ms = 2 FPS
            repeat=False, blit=False
        )

        plt.show()


def main():
    """Main entry point for visualization."""
    print("\n" + "=" * 60)
    print(" DQN ROUTING AGENT - LIVE VISUALIZATION")
    print("=" * 60)

    # Check if model exists
    model_path = 'dqn_model.pth'
    if not os.path.exists(model_path):
        print("\nERROR: Trained model not found!")
        print("Please run train.py first to train the agent.")
        sys.exit(1)

    # Load environment and agent
    print("\nLoading environment and trained agent...")
    env = OspfRLEnv()

    agent = DQNAgent(
        state_size=160,
        action_size=40,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    agent.load(model_path)
    agent.epsilon = 0  # No exploration during visualization

    # Create and run visualizer
    visualizer = LiveVisualizer(env, agent)
    visualizer.run(duration_seconds=60)

    print("\nVisualization complete!")


if __name__ == "__main__":
    main()