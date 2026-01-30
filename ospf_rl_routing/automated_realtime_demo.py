"""
Automated real-time demonstration of OSPF vs DQN routing.
Shows live routing decisions without requiring user input.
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

def clear_console():
    """Clear console screen."""
    os.system('cls' if os.name == 'nt' else 'clear')

def animated_print(text, delay=0.03):
    """Print text with typing animation."""
    for char in text:
        print(char, end='', flush=True)
        time.sleep(delay)
    print()

class AutomatedRealTimeDemo:
    """Automated real-time routing demonstration."""

    def __init__(self):
        """Initialize the automated demo."""
        clear_console()
        animated_print("="*80)
        animated_print(" LIVE ROUTING DEMONSTRATION: OSPF vs DQN AI")
        animated_print("="*80)
        time.sleep(1)

        # Load components
        self.df = pd.read_parquet('classic_ospf_metrics.parquet')
        with open('network_40nodes.gpickle', 'rb') as f:
            self.G = pickle.load(f)

        self.env = OspfRLEnv()
        self.agent = DQNAgent(state_size=160, action_size=40)
        self.agent.load('dqn_model.pth')
        self.agent.epsilon = 0

        animated_print(f"[SYSTEM] Network loaded: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges")
        animated_print(f"[SYSTEM] OSPF baseline: {len(self.df)} flows, {self.df['latency_ms'].mean():.1f}ms average")
        animated_print(f"[SYSTEM] DQN agent loaded: GPU-accelerated neural network ready")
        time.sleep(2)

    def show_network_status(self):
        """Show current network status."""
        print()
        animated_print("NETWORK STATUS:")
        animated_print("-" * 40)
        degrees = [self.G.degree(n) for n in self.G.nodes()]
        animated_print(f"Topology: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges")
        animated_print(f"Connectivity: Average {np.mean(degrees):.1f} connections per node")
        animated_print(f"Traffic: {len(self.df)} flows analyzed")
        time.sleep(1)

    def demonstrate_routing_live(self, demo_num, source, destination):
        """Demonstrate live routing for one scenario."""
        print("\n" + "="*60)
        animated_print(f" LIVE DEMO {demo_num}: NODE {source} --> NODE {destination}")
        print("="*60)
        time.sleep(1)

        # Phase 1: OSPF
        print()
        animated_print("PHASE 1: CLASSIC OSPF ROUTING")
        animated_print("-" * 35)
        time.sleep(0.5)

        ospf_path = self.env._get_ospf_path(source, destination)
        ospf_latency = self.env._calculate_path_latency(ospf_path)

        animated_print(f"[OSPF] Calculating shortest path from {source} to {destination}...")
        time.sleep(1)

        # Show OSPF step by step
        cumulative = 0
        for i in range(len(ospf_path) - 1):
            current = ospf_path[i]
            next_node = ospf_path[i + 1]
            edge_latency = self.env.latency_matrix[current, next_node]
            cumulative += edge_latency

            animated_print(f"[OSPF] Step {i+1}: {current} -> {next_node} ({edge_latency:.1f}ms)")
            time.sleep(0.8)

        animated_print(f"[OSPF] COMPLETE: {len(ospf_path)-1} hops, {ospf_latency:.1f}ms total")
        time.sleep(1.5)

        # Phase 2: DQN
        print()
        animated_print("PHASE 2: AI-POWERED DQN ROUTING")
        animated_print("-" * 35)
        time.sleep(0.5)

        # Reset environment for DQN
        while True:
            state = self.env.reset()
            if self.env.source == source and self.env.destination == destination:
                break

        animated_print(f"[DQN] Neural network analyzing network state...")
        time.sleep(1)

        dqn_path = [source]
        step = 1

        while self.env.current_node != destination and step <= 10:
            state_obs = self.env._get_observation()
            action = self.agent.select_action(state_obs, training=False)

            animated_print(f"[DQN] Step {step}: At node {self.env.current_node}")
            animated_print(f"      Neural network decision: Move to {action}")

            next_state, reward, done, info = self.env.step(action)

            if info.get('valid_action', False):
                dqn_path.append(self.env.current_node)
                animated_print(f"      Success: Now at node {self.env.current_node}")
                animated_print(f"      Cumulative latency: {self.env.path_latency:.1f}ms")
            else:
                animated_print(f"      Invalid move - staying at {self.env.current_node}")

            time.sleep(1)
            step += 1

            if done:
                break

        dqn_latency = self.env.path_latency
        animated_print(f"[DQN] COMPLETE: {len(dqn_path)-1} hops, {dqn_latency:.1f}ms total")
        time.sleep(1.5)

        # Comparison
        self.show_live_comparison(ospf_path, ospf_latency, dqn_path, dqn_latency)
        return ospf_latency, dqn_latency

    def show_live_comparison(self, ospf_path, ospf_latency, dqn_path, dqn_latency):
        """Show live performance comparison."""
        print()
        animated_print("LIVE PERFORMANCE COMPARISON")
        animated_print("=" * 40)

        improvement = (ospf_latency - dqn_latency) / ospf_latency * 100

        # Create visual comparison
        print()
        animated_print(f"OSPF Route:  {' -> '.join(map(str, ospf_path))}")
        animated_print(f"DQN Route:   {' -> '.join(map(str, dqn_path))}")
        print()

        animated_print(f"OSPF Latency:    {ospf_latency:8.1f} ms")
        animated_print(f"DQN Latency:     {dqn_latency:8.1f} ms")
        animated_print(f"Improvement:     {improvement:+8.1f} %")
        print()

        if improvement > 10:
            animated_print("[SUCCESS] DQN significantly outperformed OSPF!")
        elif improvement > 0:
            animated_print("[GOOD] DQN achieved better performance than OSPF")
        else:
            animated_print("[INFO] OSPF performed better in this scenario")

        time.sleep(2)

    def run_live_demonstration(self):
        """Run the complete live demonstration."""
        self.show_network_status()

        # Run 3 live demonstrations
        results = []
        scenarios = [
            (23, 12),  # Medium distance
            (5, 35),   # Long distance
            (18, 21)   # Short distance
        ]

        for i, (source, dest) in enumerate(scenarios, 1):
            ospf_lat, dqn_lat = self.demonstrate_routing_live(i, source, dest)
            improvement = (ospf_lat - dqn_lat) / ospf_lat * 100
            results.append({
                'demo': i,
                'ospf': ospf_lat,
                'dqn': dqn_lat,
                'improvement': improvement
            })

            if i < len(scenarios):
                print("\n" + "-"*60)
                animated_print("Preparing next demonstration...")
                time.sleep(2)

        # Final summary
        self.show_final_results(results)

    def show_final_results(self, results):
        """Show final summary of all demonstrations."""
        print("\n" + "="*80)
        animated_print(" LIVE DEMONSTRATION SUMMARY")
        print("="*80)

        improvements = [r['improvement'] for r in results]
        avg_improvement = np.mean(improvements)
        successes = len([i for i in improvements if i > 0])

        print()
        animated_print("REAL-TIME RESULTS SUMMARY:")
        animated_print("-" * 30)
        animated_print(f"Demonstrations completed: {len(results)}")
        animated_print(f"Average improvement: {avg_improvement:.1f}%")
        animated_print(f"DQN wins: {successes}/{len(results)}")
        animated_print(f"Best performance: {max(improvements):.1f}%")
        print()

        # Results table
        animated_print("DETAILED RESULTS:")
        print("-" * 50)
        print(f"{'Demo':<6} {'OSPF (ms)':<12} {'DQN (ms)':<12} {'Improvement':<12}")
        print("-" * 50)

        for r in results:
            print(f"{r['demo']:<6} {r['ospf']:<12.1f} {r['dqn']:<12.1f} {r['improvement']:+.1f}%")

        print()
        animated_print("KEY INSIGHTS:")
        animated_print("• DQN learns adaptive routing strategies")
        animated_print("• AI considers real-time network conditions")
        animated_print("• Neural networks enable dynamic path optimization")
        animated_print("• GPU acceleration makes real-time decisions feasible")

        print()
        animated_print("="*80)
        animated_print(" LIVE DEMONSTRATION COMPLETE")
        animated_print("="*80)

def main():
    """Main entry point."""
    try:
        demo = AutomatedRealTimeDemo()
        demo.run_live_demonstration()
    except KeyboardInterrupt:
        print("\n[STOPPED] Demo interrupted")
    except Exception as e:
        print(f"\n[ERROR] {e}")

if __name__ == "__main__":
    main()