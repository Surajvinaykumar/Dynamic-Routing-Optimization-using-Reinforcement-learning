"""
Real-time visualization of Phase 1 (OSPF) and Phase 2 (DQN) in the IDE.
This creates an interactive matplotlib window showing live routing decisions.
"""
import sys
import os
import time
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from envs.ospf_rl_env import OspfRLEnv
from agents.dqn_agent import DQNAgent

class RealTimeRoutingDemo:
    """Real-time visualization of OSPF vs DQN routing."""

    def __init__(self):
        """Initialize the real-time demo."""
        print("🚀 Starting Real-Time Routing Visualization")
        print("=" * 60)

        # Load Phase 1 data
        self.df = pd.read_parquet('classic_ospf_metrics.parquet')
        with open('network_40nodes.gpickle', 'rb') as f:
            self.G = pickle.load(f)

        # Load Phase 2 agent
        self.env = OspfRLEnv()
        self.agent = DQNAgent(state_size=160, action_size=40)
        self.agent.load('dqn_model.pth')
        self.agent.epsilon = 0  # No exploration

        print(f"✓ Loaded network: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges")
        print(f"✓ Loaded OSPF baseline: {len(self.df)} flows, {self.df['latency_ms'].mean():.1f}ms avg")
        print(f"✓ Loaded DQN agent: Trained model ready")

        # Visualization setup
        self.pos = nx.spring_layout(self.G, k=1.2, iterations=50, seed=42)
        self.current_demo = 0
        self.max_demos = 10

        # Animation state
        self.ospf_path = []
        self.dqn_path = []
        self.current_ospf_step = 0
        self.current_dqn_step = 0
        self.source = None
        self.destination = None
        self.animation_phase = 'setup'  # setup, ospf, dqn, compare

        # Metrics tracking
        self.ospf_latency = 0
        self.dqn_latency = 0
        self.ospf_hops = 0
        self.dqn_hops = 0

    def setup_figure(self):
        """Setup the matplotlib figure for real-time display."""
        # Use interactive backend
        plt.ion()  # Turn on interactive mode

        self.fig, self.axes = plt.subplots(2, 2, figsize=(16, 12))
        self.fig.suptitle('🔴 LIVE: OSPF vs DQN Routing Demonstration\nReal-time Packet Routing Comparison',
                         fontsize=16, fontweight='bold')

        # Configure subplots
        self.ax_network = self.axes[0, 0]  # Main network view
        self.ax_metrics = self.axes[0, 1]  # Performance metrics
        self.ax_progress = self.axes[1, 0]  # Route progress
        self.ax_comparison = self.axes[1, 1]  # Side-by-side comparison

        # Setup network subplot
        self.ax_network.set_title('Network Topology - Live Routing', fontweight='bold')
        self.ax_network.axis('off')

        # Setup metrics subplot
        self.ax_metrics.set_title('Real-time Performance Metrics', fontweight='bold')

        # Setup progress subplot
        self.ax_progress.set_title('Route Progress Tracking', fontweight='bold')

        # Setup comparison subplot
        self.ax_comparison.set_title('OSPF vs DQN Comparison', fontweight='bold')

        plt.tight_layout()

    def start_new_demo(self):
        """Start a new routing demonstration."""
        if self.current_demo >= self.max_demos:
            print("\n🎯 Demo Complete! Closing visualization...")
            plt.close(self.fig)
            return False

        print(f"\n📍 Starting Demo {self.current_demo + 1}/{self.max_demos}")

        # Reset environment
        state = self.env.reset()
        self.source = self.env.source
        self.destination = self.env.destination

        print(f"   Route: Node {self.source} → Node {self.destination}")

        # Get OSPF path
        self.ospf_path = self.env._get_ospf_path(self.source, self.destination)
        self.ospf_latency = self.env._calculate_path_latency(self.ospf_path)
        self.ospf_hops = len(self.ospf_path) - 1

        # Get DQN path
        self.dqn_path = [self.source]
        current = self.source

        for step in range(20):  # Max 20 steps
            action = self.agent.select_action(state, training=False)
            state, reward, done, info = self.env.step(action)

            if info.get('valid_action', False):
                self.dqn_path.append(self.env.current_node)
                current = self.env.current_node

            if done:
                break

        self.dqn_latency = self.env.path_latency
        self.dqn_hops = len(self.dqn_path) - 1

        # Reset animation state
        self.current_ospf_step = 0
        self.current_dqn_step = 0
        self.animation_phase = 'ospf'

        print(f"   OSPF: {self.ospf_hops} hops, {self.ospf_latency:.1f}ms")
        print(f"   DQN:  {self.dqn_hops} hops, {self.dqn_latency:.1f}ms")

        return True

    def update_network_view(self):
        """Update the main network visualization."""
        self.ax_network.clear()
        self.ax_network.set_title(f'Live Demo {self.current_demo + 1}: Node {self.source} → {self.destination}',
                                 fontweight='bold')
        self.ax_network.axis('off')

        # Draw base network
        nx.draw_networkx_edges(self.G, self.pos, ax=self.ax_network,
                              edge_color='lightgray', alpha=0.3, width=0.5)

        # Draw all nodes
        node_colors = ['lightblue'] * self.G.number_of_nodes()
        node_colors[self.source] = 'green'  # Source
        node_colors[self.destination] = 'red'  # Destination

        # Draw OSPF path (orange)
        if len(self.ospf_path) > 1 and self.current_ospf_step > 0:
            ospf_edges = [(self.ospf_path[i], self.ospf_path[i+1])
                         for i in range(min(self.current_ospf_step, len(self.ospf_path)-1))]
            nx.draw_networkx_edges(self.G, self.pos, ax=self.ax_network,
                                  edgelist=ospf_edges, edge_color='orange',
                                  width=4, alpha=0.8, label='OSPF')

        # Draw DQN path (blue)
        if len(self.dqn_path) > 1 and self.current_dqn_step > 0:
            dqn_edges = [(self.dqn_path[i], self.dqn_path[i+1])
                        for i in range(min(self.current_dqn_step, len(self.dqn_path)-1))]
            nx.draw_networkx_edges(self.G, self.pos, ax=self.ax_network,
                                  edgelist=dqn_edges, edge_color='blue',
                                  width=4, alpha=0.8, label='DQN')

        # Highlight current packet positions
        if self.animation_phase == 'ospf' and self.current_ospf_step < len(self.ospf_path):
            current_ospf = self.ospf_path[self.current_ospf_step]
            node_colors[current_ospf] = 'orange'

        if self.animation_phase == 'dqn' and self.current_dqn_step < len(self.dqn_path):
            current_dqn = self.dqn_path[self.current_dqn_step]
            node_colors[current_dqn] = 'yellow'

        nx.draw_networkx_nodes(self.G, self.pos, ax=self.ax_network,
                              node_color=node_colors, node_size=150,
                              edgecolors='black', linewidths=1)

        # Add legend
        legend_elements = [
            plt.Line2D([0], [0], color='green', marker='o', linestyle='None',
                      markersize=10, label='Source'),
            plt.Line2D([0], [0], color='red', marker='o', linestyle='None',
                      markersize=10, label='Destination'),
            plt.Line2D([0], [0], color='orange', lw=3, label='OSPF Route'),
            plt.Line2D([0], [0], color='blue', lw=3, label='DQN Route')
        ]
        self.ax_network.legend(handles=legend_elements, loc='upper right')

    def update_metrics(self):
        """Update real-time performance metrics."""
        self.ax_metrics.clear()
        self.ax_metrics.set_title('Live Performance Metrics', fontweight='bold')

        # Create metrics bars
        categories = ['Latency (ms)', 'Hop Count']
        ospf_values = [self.ospf_latency, self.ospf_hops]
        dqn_values = [self.dqn_latency, self.dqn_hops]

        x = np.arange(len(categories))
        width = 0.35

        bars1 = self.ax_metrics.bar(x - width/2, ospf_values, width,
                                   label='OSPF', color='orange', alpha=0.7)
        bars2 = self.ax_metrics.bar(x + width/2, dqn_values, width,
                                   label='DQN', color='blue', alpha=0.7)

        self.ax_metrics.set_xticks(x)
        self.ax_metrics.set_xticklabels(categories)
        self.ax_metrics.legend()
        self.ax_metrics.grid(True, alpha=0.3)

        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                self.ax_metrics.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                                   f'{height:.1f}', ha='center', va='bottom', fontweight='bold')

        # Calculate and display improvement
        if self.ospf_latency > 0:
            improvement = (self.ospf_latency - self.dqn_latency) / self.ospf_latency * 100
            color = 'green' if improvement > 0 else 'red'
            self.ax_metrics.text(0.5, 0.95, f'DQN Improvement: {improvement:+.1f}%',
                               transform=self.ax_metrics.transAxes, ha='center', va='top',
                               fontsize=12, fontweight='bold', color=color,
                               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    def update_progress(self):
        """Update route progress tracking."""
        self.ax_progress.clear()
        self.ax_progress.set_title('Route Progress', fontweight='bold')

        # Show step-by-step progress
        steps = max(len(self.ospf_path), len(self.dqn_path))

        if steps > 0:
            ospf_progress = [1 if i < self.current_ospf_step else 0 for i in range(steps)]
            dqn_progress = [1 if i < self.current_dqn_step else 0 for i in range(steps)]

            x = np.arange(steps)

            self.ax_progress.bar(x - 0.2, ospf_progress, 0.4, label='OSPF',
                               color='orange', alpha=0.7)
            self.ax_progress.bar(x + 0.2, dqn_progress, 0.4, label='DQN',
                               color='blue', alpha=0.7)

            self.ax_progress.set_xlabel('Routing Steps')
            self.ax_progress.set_ylabel('Progress')
            self.ax_progress.set_ylim(0, 1.2)
            self.ax_progress.legend()
            self.ax_progress.grid(True, alpha=0.3)

    def update_comparison(self):
        """Update algorithm comparison."""
        self.ax_comparison.clear()
        self.ax_comparison.set_title('Real-time Algorithm Status', fontweight='bold')
        self.ax_comparison.axis('off')

        # Show current phase and status
        status_text = f"""
        ROUTING DEMONSTRATION STATUS:

        Demo: {self.current_demo + 1}/{self.max_demos}
        Phase: {self.animation_phase.upper()}

        OSPF (Classic Routing):
        • Algorithm: Dijkstra shortest path
        • Steps completed: {self.current_ospf_step}/{len(self.ospf_path)}
        • Total latency: {self.ospf_latency:.1f} ms
        • Total hops: {self.ospf_hops}

        DQN (AI Routing):
        • Algorithm: Deep Q-Network
        • Steps completed: {self.current_dqn_step}/{len(self.dqn_path)}
        • Total latency: {self.dqn_latency:.1f} ms
        • Total hops: {self.dqn_hops}

        Current Route: {self.source} → {self.destination}
        """

        self.ax_comparison.text(0.05, 0.5, status_text, fontsize=10,
                              verticalalignment='center', family='monospace',
                              bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))

    def animate_frame(self, frame):
        """Animation frame update function."""
        # Update animation state
        if self.animation_phase == 'ospf':
            if self.current_ospf_step < len(self.ospf_path):
                self.current_ospf_step += 1
            else:
                self.animation_phase = 'dqn'
                time.sleep(0.5)  # Pause between phases

        elif self.animation_phase == 'dqn':
            if self.current_dqn_step < len(self.dqn_path):
                self.current_dqn_step += 1
            else:
                self.animation_phase = 'compare'
                time.sleep(1.0)  # Pause to show final result

        elif self.animation_phase == 'compare':
            # Move to next demo
            self.current_demo += 1
            if not self.start_new_demo():
                return  # End animation

        # Update all subplots
        self.update_network_view()
        self.update_metrics()
        self.update_progress()
        self.update_comparison()

        # Force redraw
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def run_live_demo(self):
        """Run the live demonstration."""
        print("\n🎬 Starting Live Visualization...")
        print("💡 This will show real-time routing decisions in a matplotlib window")
        print("⏱️  Each demo shows OSPF routing followed by DQN routing")
        print("🔄 Running 10 different routing scenarios...")

        # Setup figure
        self.setup_figure()

        # Start first demo
        if not self.start_new_demo():
            return

        # Create animation
        self.anim = animation.FuncAnimation(
            self.fig, self.animate_frame,
            interval=800,  # 800ms between frames
            repeat=False, blit=False
        )

        # Show the plot
        plt.show()

        print("\n✅ Live demonstration complete!")
        print("📊 You've seen real-time comparison of OSPF vs DQN routing")

def main():
    """Main entry point for real-time demo."""
    print("🚀 DQN vs OSPF: Real-Time Routing Demonstration")
    print("=" * 60)
    print("This will open an interactive matplotlib window showing:")
    print("• Live network topology with packet movement")
    print("• Real-time performance metrics")
    print("• Step-by-step routing progress")
    print("• Algorithm comparison and status")
    print()

    try:
        demo = RealTimeRoutingDemo()
        demo.run_live_demo()
    except KeyboardInterrupt:
        print("\n⏹️  Demo stopped by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure the training is complete and all files are available")

if __name__ == "__main__":
    main()