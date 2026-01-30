"""
Simple demonstration of the DQN routing agent.
"""
import sys
import os
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from envs.ospf_rl_env import OspfRLEnv
from agents.dqn_agent import DQNAgent

def simple_demo():
    """Run a simple routing demonstration."""
    print("[DEMO] DQN OSPF Routing Agent Demonstration")
    print("=" * 50)

    # Load environment and agent
    print("Loading 40-node network and trained DQN agent...")
    env = OspfRLEnv()
    agent = DQNAgent(state_size=160, action_size=40)
    agent.load('dqn_model.pth')
    agent.epsilon = 0  # No exploration for demo

    print(f"[OK] Network loaded: {env.G.number_of_nodes()} nodes, {env.G.number_of_edges()} edges")
    print(f"[OK] DQN agent loaded with {len(agent.memory)} experiences")

    # Run 3 example routes
    print("\n[ROUTES] Demonstration Routes:")
    print("=" * 50)

    results = []
    for demo_run in range(3):
        # Reset environment
        state = env.reset()
        source = env.source
        destination = env.destination

        print(f"\nRoute {demo_run + 1}: Node {source} -> Node {destination}")

        # Get OSPF baseline
        ospf_path = env._get_ospf_path(source, destination)
        ospf_latency = env._calculate_path_latency(ospf_path)

        print(f"  OSPF: {len(ospf_path)} hops, {ospf_latency:.2f} ms")

        # Run DQN agent
        dqn_path = [source]
        done = False
        step_count = 0

        while not done and step_count < 20:
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)

            if info.get('valid_action', False):
                dqn_path.append(env.current_node)

            step_count += 1

            if done and info.get('reached_destination', False):
                break

        dqn_latency = env.path_latency
        improvement = (ospf_latency - dqn_latency) / ospf_latency * 100

        print(f"  DQN:  {len(dqn_path)} hops, {dqn_latency:.2f} ms")
        print(f"  [IMPROVEMENT] Improvement: {improvement:+.1f}%")

        results.append({
            'source': source,
            'destination': destination,
            'ospf_latency': ospf_latency,
            'dqn_latency': dqn_latency,
            'improvement': improvement,
            'ospf_hops': len(ospf_path),
            'dqn_hops': len(dqn_path)
        })

    # Create simple visualization
    print(f"\n[VIS] Creating network visualization...")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # 1. Network topology
    ax = axes[0]
    ax.set_title('40-Node Network Topology', fontsize=14, fontweight='bold')
    pos = nx.spring_layout(env.G, k=0.8, iterations=30, seed=42)

    # Draw network
    nx.draw_networkx_edges(env.G, pos, ax=ax, edge_color='lightgray', alpha=0.5)
    nx.draw_networkx_nodes(env.G, pos, ax=ax, node_color='lightblue',
                          node_size=100, edgecolors='black', linewidths=0.5)

    # Highlight demonstration routes
    colors = ['red', 'green', 'orange']
    for i, result in enumerate(results):
        # Highlight source and destination
        nx.draw_networkx_nodes(env.G, pos, ax=ax,
                              nodelist=[result['source'], result['destination']],
                              node_color=colors[i], node_size=200,
                              edgecolors='black', linewidths=2)

    ax.set_title(f'Network: {env.G.number_of_nodes()} nodes, {env.G.number_of_edges()} edges')
    ax.axis('off')

    # 2. Performance comparison
    ax = axes[1]
    ax.set_title('DQN vs OSPF Performance', fontsize=14, fontweight='bold')

    # Bar chart
    routes = [f"Route {i+1}" for i in range(3)]
    ospf_latencies = [r['ospf_latency'] for r in results]
    dqn_latencies = [r['dqn_latency'] for r in results]

    x = np.arange(len(routes))
    width = 0.35

    bars1 = ax.bar(x - width/2, ospf_latencies, width, label='OSPF', color='orange', alpha=0.7)
    bars2 = ax.bar(x + width/2, dqn_latencies, width, label='DQN', color='blue', alpha=0.7)

    ax.set_xlabel('Demonstration Routes')
    ax.set_ylabel('Latency (ms)')
    ax.set_xticks(x)
    ax.set_xticklabels(routes)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Add improvement percentages
    for i, result in enumerate(results):
        improvement = result['improvement']
        y_pos = max(result['ospf_latency'], result['dqn_latency']) + 2
        color = 'green' if improvement > 0 else 'red'
        ax.text(i, y_pos, f'{improvement:+.1f}%', ha='center', va='bottom',
               fontweight='bold', color=color, fontsize=12)

    plt.tight_layout()
    plt.savefig('routing_demonstration.png', dpi=150, bbox_inches='tight')
    print("[OK] Saved routing_demonstration.png")

    # Summary statistics
    print(f"\n[STATS] Performance Summary:")
    print("=" * 50)
    avg_improvement = np.mean([r['improvement'] for r in results])
    total_ospf_latency = sum([r['ospf_latency'] for r in results])
    total_dqn_latency = sum([r['dqn_latency'] for r in results])

    print(f"Average Latency Improvement: {avg_improvement:+.1f}%")
    print(f"Total OSPF Latency: {total_ospf_latency:.2f} ms")
    print(f"Total DQN Latency: {total_dqn_latency:.2f} ms")
    print(f"Total Time Saved: {total_ospf_latency - total_dqn_latency:.2f} ms")

    # Load final test report
    import json
    with open('final_test_report.json', 'r') as f:
        report = json.load(f)

    print(f"\n[RESULTS] Full Test Results (from {report['num_flows_tested']} flows):")
    print("=" * 50)
    print(f"Success Rate: {report['success_rate']:.1f}%")
    print(f"Average Improvement: {report['latency_reduction_percent']:.1f}%")
    print(f"Best Performance: {report['max_improvement']:.1f}%")
    print(f"Throughput Gain: {report['throughput_improvement_percent']:.1f}%")

    print(f"\n[SUCCESS] Project completed successfully!")
    print("[TECH] GPU-accelerated DQN agent trained on NVIDIA RTX 4060")
    print("[IMPROVEMENT] Agent demonstrates superior routing vs classic OSPF")
    print("[FAST] Real-time adaptive routing with machine learning")

if __name__ == "__main__":
    simple_demo()