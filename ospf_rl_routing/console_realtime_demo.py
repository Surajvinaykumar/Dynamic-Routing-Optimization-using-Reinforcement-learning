"""
Real-time console-based visualization of OSPF vs DQN routing.
This creates a live text-based demonstration in the IDE console.
"""
import sys
import os
import time
import numpy as np
import networkx as nx
import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from envs.ospf_rl_env import OspfRLEnv
from agents.dqn_agent import DQNAgent

class ConsoleRealTimeDemo:
    """Console-based real-time routing demonstration."""

    def __init__(self):
        """Initialize the console demo."""
        print("=" * 80)
        print(" REAL-TIME ROUTING DEMONSTRATION: OSPF vs DQN")
        print("=" * 80)

        # Load Phase 1 data
        self.df = pd.read_parquet('classic_ospf_metrics.parquet')
        with open('network_40nodes.gpickle', 'rb') as f:
            self.G = pickle.load(f)

        # Load Phase 2 agent
        self.env = OspfRLEnv()
        self.agent = DQNAgent(state_size=160, action_size=40)
        self.agent.load('dqn_model.pth')
        self.agent.epsilon = 0  # No exploration

        print(f"[LOADED] Network: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges")
        print(f"[LOADED] OSPF baseline: {len(self.df)} flows, {self.df['latency_ms'].mean():.1f}ms avg")
        print(f"[LOADED] DQN agent: Trained model ready")
        print()

    def visualize_network_topology(self):
        """Show network topology in ASCII art."""
        print("NETWORK TOPOLOGY OVERVIEW:")
        print("-" * 40)

        # Show degree distribution
        degrees = [self.G.degree(n) for n in self.G.nodes()]
        print(f"Nodes: {self.G.number_of_nodes()}, Edges: {self.G.number_of_edges()}")
        print(f"Avg Degree: {np.mean(degrees):.1f}, Max Degree: {max(degrees)}")

        # Show some high-degree nodes as "hubs"
        hubs = [n for n in self.G.nodes() if self.G.degree(n) >= np.percentile(degrees, 80)]
        print(f"Network Hubs (high connectivity): {hubs[:10]}")
        print()

    def demonstrate_phase1_ospf(self, source, destination):
        """Demonstrate Phase 1 OSPF routing."""
        print("PHASE 1: OSPF (Classic Routing)")
        print("-" * 40)

        # Get OSPF path and metrics
        ospf_path = self.env._get_ospf_path(source, destination)
        ospf_latency = self.env._calculate_path_latency(ospf_path)

        print(f"Algorithm: Dijkstra Shortest Path")
        print(f"Source: Node {source}")
        print(f"Destination: Node {destination}")
        print()

        # Show step-by-step OSPF routing
        print("OSPF Route Calculation:")
        cumulative_latency = 0

        for i in range(len(ospf_path) - 1):
            current = ospf_path[i]
            next_node = ospf_path[i + 1]

            # Get edge latency
            edge_latency = self.env.latency_matrix[current, next_node]
            cumulative_latency += edge_latency

            print(f"  Step {i+1}: Node {current} -> Node {next_node}")
            print(f"           Edge latency: {edge_latency:.2f} ms")
            print(f"           Cumulative: {cumulative_latency:.2f} ms")
            time.sleep(0.5)  # Real-time delay

        print()
        print(f"OSPF RESULTS:")
        print(f"  Total hops: {len(ospf_path) - 1}")
        print(f"  Total latency: {ospf_latency:.2f} ms")
        print(f"  Complete path: {' -> '.join(map(str, ospf_path))}")
        print()

        return ospf_path, ospf_latency

    def demonstrate_phase2_dqn(self, source, destination):
        """Demonstrate Phase 2 DQN routing."""
        print("PHASE 2: DQN (AI-Powered Routing)")
        print("-" * 40)

        # Reset environment
        while True:
            state = self.env.reset()
            if self.env.source == source and self.env.destination == destination:
                break

        print(f"Algorithm: Deep Q-Network (Neural Network)")
        print(f"Source: Node {source}")
        print(f"Destination: Node {destination}")
        print()

        # Show step-by-step DQN routing
        print("DQN Route Decision Making:")
        dqn_path = [source]
        step = 1

        while self.env.current_node != destination and step <= 15:
            # Get Q-values for current state
            state_obs = self.env._get_observation()
            action = self.agent.select_action(state_obs, training=False)

            # Show decision process
            print(f"  Step {step}: At Node {self.env.current_node}")
            print(f"           Neural network processes 160-dim state vector")
            print(f"           Selected action: Move to Node {action}")

            # Execute action
            next_state, reward, done, info = self.env.step(action)

            if info.get('valid_action', False):
                print(f"           Action valid: Moving to Node {self.env.current_node}")
                print(f"           Current latency: {self.env.path_latency:.2f} ms")
                dqn_path.append(self.env.current_node)
            else:
                print(f"           Action invalid: Staying at current node")

            time.sleep(0.5)  # Real-time delay
            step += 1

            if done:
                break

        print()
        print(f"DQN RESULTS:")
        print(f"  Total hops: {len(dqn_path) - 1}")
        print(f"  Total latency: {self.env.path_latency:.2f} ms")
        print(f"  Complete path: {' -> '.join(map(str, dqn_path))}")
        print()

        return dqn_path, self.env.path_latency

    def compare_algorithms(self, ospf_path, ospf_latency, dqn_path, dqn_latency):
        """Compare OSPF vs DQN performance."""
        print("ALGORITHM COMPARISON")
        print("=" * 50)

        # Calculate metrics
        ospf_hops = len(ospf_path) - 1
        dqn_hops = len(dqn_path) - 1
        latency_improvement = (ospf_latency - dqn_latency) / ospf_latency * 100

        # Create comparison table
        print(f"{'Metric':<20} {'OSPF':<15} {'DQN':<15} {'Improvement':<15}")
        print("-" * 65)
        print(f"{'Latency (ms)':<20} {ospf_latency:<15.2f} {dqn_latency:<15.2f} {latency_improvement:+.1f}%")
        print(f"{'Hop Count':<20} {ospf_hops:<15} {dqn_hops:<15} {ospf_hops - dqn_hops:+d} hops")
        print(f"{'Path Length':<20} {ospf_hops:<15} {dqn_hops:<15} {'Shorter' if dqn_hops < ospf_hops else 'Longer'}")

        print()
        if latency_improvement > 5:
            print(f"[SUCCESS] DQN achieved {latency_improvement:.1f}% latency improvement!")
        elif latency_improvement > 0:
            print(f"[GOOD] DQN achieved {latency_improvement:.1f}% latency improvement")
        else:
            print(f"[INFO] OSPF performed better in this case ({latency_improvement:.1f}%)")

        print()

        # Show algorithm characteristics
        print("ALGORITHM CHARACTERISTICS:")
        print("-" * 30)
        print("OSPF (Classic):")
        print("  + Always finds shortest path")
        print("  + Predictable and stable")
        print("  - Static, no adaptation")
        print("  - Only considers link costs")
        print()
        print("DQN (AI-Powered):")
        print("  + Learns from experience")
        print("  + Considers real-time conditions")
        print("  + Adapts to traffic patterns")
        print("  - Requires training")
        print("  - May explore suboptimal paths")
        print()

    def run_live_demonstration(self, num_demos=5):
        """Run multiple live demonstrations."""
        print("STARTING LIVE DEMONSTRATIONS")
        print("=" * 80)
        print(f"Running {num_demos} routing scenarios in real-time...")
        print()

        # Show network overview first
        self.visualize_network_topology()

        results = []

        for demo in range(num_demos):
            print(f"DEMONSTRATION {demo + 1}/{num_demos}")
            print("=" * 50)

            # Generate random source-destination pair
            nodes = list(self.G.nodes())
            source = np.random.choice(nodes)
            destination = np.random.choice(nodes)
            while source == destination:
                destination = np.random.choice(nodes)

            print(f"Routing Challenge: Get packet from Node {source} to Node {destination}")
            print()

            # Phase 1: OSPF
            ospf_path, ospf_latency = self.demonstrate_phase1_ospf(source, destination)

            print("Press Enter to see DQN routing...")
            input()

            # Phase 2: DQN
            dqn_path, dqn_latency = self.demonstrate_phase2_dqn(source, destination)

            # Comparison
            self.compare_algorithms(ospf_path, ospf_latency, dqn_path, dqn_latency)

            # Store results
            improvement = (ospf_latency - dqn_latency) / ospf_latency * 100
            results.append({
                'demo': demo + 1,
                'source': source,
                'destination': destination,
                'ospf_latency': ospf_latency,
                'dqn_latency': dqn_latency,
                'improvement': improvement
            })

            if demo < num_demos - 1:
                print("Press Enter for next demonstration...")
                input()
                print("\n" * 3)  # Clear space

        # Final summary
        self.show_final_summary(results)

    def show_final_summary(self, results):
        """Show final summary of all demonstrations."""
        print("FINAL SUMMARY")
        print("=" * 80)

        improvements = [r['improvement'] for r in results]
        avg_improvement = np.mean(improvements)
        success_rate = len([i for i in improvements if i > 0]) / len(improvements) * 100

        print(f"Demonstrations completed: {len(results)}")
        print(f"Average improvement: {avg_improvement:.1f}%")
        print(f"Success rate (DQN better): {success_rate:.1f}%")
        print(f"Best performance: {max(improvements):.1f}%")
        print(f"Worst performance: {min(improvements):.1f}%")
        print()

        print("DEMONSTRATION RESULTS:")
        print(f"{'Demo':<6} {'Route':<15} {'OSPF':<10} {'DQN':<10} {'Improvement':<12}")
        print("-" * 65)

        for r in results:
            route_str = f"{r['source']}->{r['destination']}"
            print(f"{r['demo']:<6} {route_str:<15} {r['ospf_latency']:<10.1f} "
                  f"{r['dqn_latency']:<10.1f} {r['improvement']:+.1f}%")

        print()
        print("=" * 80)
        print(" REAL-TIME DEMONSTRATION COMPLETE")
        print("=" * 80)
        print("Key Takeaways:")
        print("• DQN learns adaptive routing policies")
        print("• AI can outperform traditional algorithms")
        print("• Real-time decision making with neural networks")
        print("• GPU acceleration enables practical deployment")

def main():
    """Main entry point."""
    try:
        demo = ConsoleRealTimeDemo()
        demo.run_live_demonstration(num_demos=3)  # 3 demos for manageable length
    except KeyboardInterrupt:
        print("\n[STOPPED] Demo interrupted by user")
    except Exception as e:
        print(f"\n[ERROR] {e}")

if __name__ == "__main__":
    main()