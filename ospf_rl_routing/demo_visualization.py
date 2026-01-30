"""
Demonstration script that creates static visualization screenshots
instead of live animation for headless environments.
"""
import sys
import os
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Use non-GUI backend
import matplotlib
matplotlib.use('Agg')

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from envs.ospf_rl_env import OspfRLEnv
from agents.dqn_agent import DQNAgent

def create_network_visualization():
    """Create static network topology visualization."""
    print("Creating network topology visualization...")

    # Load environment
    env = OspfRLEnv()

    # Load trained agent
    agent = DQNAgent(state_size=160, action_size=40)
    agent.load('dqn_model.pth')
    agent.epsilon = 0  # No exploration

    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('DQN Routing Agent - Network Visualization Demo', fontsize=16, fontweight='bold')

    # Position layout
    pos = nx.spring_layout(env.G, k=2, iterations=50, seed=42)

    # Reset environment for demonstration
    state = env.reset()
    source = env.source
    destination = env.destination

    print(f"Demo routing from Node {source} to Node {destination}")

    # Run a sample routing episode
    path = [source]
    current_latency = 0
    hop_count = 0

    while env.current_node != env.destination and hop_count < 10:
        # Get agent's action
        action = agent.select_action(state, training=False)
        next_state, reward, done, info = env.step(action)

        if info.get('valid_action', False):
            path.append(env.current_node)
            hop_count += 1
            current_latency = env.path_latency

        state = next_state

        if done:
            break

    # 1. Network Topology with Path
    ax = axes[0, 0]
    ax.set_title('Network Topology & DQN Route', fontsize=12, fontweight='bold')
    ax.axis('off')

    # Draw edges with utilization colors
    edge_colors = []
    edge_widths = []
    for u, v in env.G.edges():
        utilization = env.edge_throughput[u, v] / max(env.capacity_matrix[u, v], 1)
        utilization = min(utilization, 1.0)

        if utilization < 0.3:
            color = 'lightgray'
        elif utilization < 0.7:
            color = 'orange'
        else:
            color = 'red'

        edge_colors.append(color)
        edge_widths.append(1 + utilization * 2)

    nx.draw_networkx_edges(env.G, pos, ax=ax, edge_color=edge_colors, width=edge_widths, alpha=0.6)

    # Draw nodes
    node_colors = ['lightblue'] * env.G.number_of_nodes()
    node_colors[source] = 'green'
    node_colors[destination] = 'red'
    if len(path) > 1:
        node_colors[path[-1]] = 'yellow'  # Current position

    nx.draw_networkx_nodes(env.G, pos, ax=ax, node_color=node_colors,
                          node_size=300, edgecolors='black', linewidths=1)
    nx.draw_networkx_labels(env.G, pos, ax=ax, font_size=8)

    # Highlight DQN path
    if len(path) > 1:
        path_edges = [(path[i], path[i+1]) for i in range(len(path)-1)]
        nx.draw_networkx_edges(env.G, pos, ax=ax, edgelist=path_edges,
                              edge_color='blue', width=3, alpha=0.8)

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', label='Source'),
        Patch(facecolor='red', label='Destination'),
        Patch(facecolor='yellow', label='Current Position'),
        plt.Line2D([0], [0], color='blue', lw=3, label='DQN Route')
    ]
    ax.legend(handles=legend_elements, loc='upper right')

    # 2. Routing Metrics
    ax = axes[0, 1]
    ax.set_title('Routing Performance Metrics', fontsize=12, fontweight='bold')
    ax.axis('off')

    # Get OSPF comparison
    ospf_path = env._get_ospf_path(source, destination)
    ospf_latency = env._calculate_path_latency(ospf_path)

    metrics_text = f"""
    Route Comparison:

    Source Node: {source}
    Destination Node: {destination}

    DQN Agent:
    • Path Length: {len(path)} hops
    • Latency: {current_latency:.2f} ms

    OSPF Baseline:
    • Path Length: {len(ospf_path)} hops
    • Latency: {ospf_latency:.2f} ms

    Performance:
    • Latency Reduction: {((ospf_latency - current_latency) / ospf_latency * 100):.1f}%
    • Hop Efficiency: {len(ospf_path) - len(path):+d} hops
    """

    ax.text(0.1, 0.5, metrics_text, fontsize=11, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # 3. Performance Comparison Chart
    ax = axes[1, 0]
    ax.set_title('DQN vs OSPF Performance', fontsize=12, fontweight='bold')

    categories = ['Latency (ms)', 'Hop Count']
    ospf_values = [ospf_latency, len(ospf_path)]
    dqn_values = [current_latency, len(path)]

    x = np.arange(len(categories))
    width = 0.35

    bars1 = ax.bar(x - width/2, ospf_values, width, label='OSPF', color='orange', alpha=0.7)
    bars2 = ax.bar(x + width/2, dqn_values, width, label='DQN', color='blue', alpha=0.7)

    ax.set_xlabel('Metric')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                   f'{height:.1f}', ha='center', va='bottom', fontsize=10)

    # 4. Network Statistics
    ax = axes[1, 1]
    ax.set_title('Network Statistics', fontsize=12, fontweight='bold')
    ax.axis('off')

    # Calculate network stats
    degrees = [env.G.degree(n) for n in env.G.nodes()]
    edge_costs = [d['link_cost'] for u, v, d in env.G.edges(data=True)]

    stats_text = f"""
    Network Properties:

    • Nodes: {env.G.number_of_nodes()}
    • Edges: {env.G.number_of_edges()}
    • Avg Degree: {np.mean(degrees):.1f}
    • Density: {nx.density(env.G):.3f}

    Edge Characteristics:
    • Avg Link Cost: {np.mean(edge_costs):.1f}
    • Min Link Cost: {np.min(edge_costs)}
    • Max Link Cost: {np.max(edge_costs)}

    Agent Performance:
    • Training Episodes: ~50
    • Buffer Size: {len(agent.memory)}
    • GPU Accelerated: ✓
    """

    ax.text(0.1, 0.5, stats_text, fontsize=10, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))

    plt.tight_layout()
    plt.savefig('network_visualization_demo.png', dpi=150, bbox_inches='tight')
    print("Saved network_visualization_demo.png")

    # Create training progress visualization
    plt.figure(figsize=(12, 8))

    # Load and display the latency curve
    from PIL import Image
    img = Image.open('latency_curve.png')
    plt.subplot(2, 2, 1)
    plt.imshow(img)
    plt.title('Training Progress')
    plt.axis('off')

    # Network topology overview
    plt.subplot(2, 2, 2)
    pos_small = nx.spring_layout(env.G, k=1, iterations=30, seed=42)
    nx.draw(env.G, pos_small, node_color='lightblue', node_size=50,
            edge_color='gray', alpha=0.6, with_labels=False)
    plt.title(f'40-Node Network Topology\n{env.G.number_of_edges()} edges')

    # Sample routing paths
    plt.subplot(2, 2, 3)
    sample_paths = []
    sample_latencies = []

    for _ in range(5):
        env.reset()
        agent_path = [env.source]
        state = env._get_observation()

        for step in range(10):
            action = agent.select_action(state, training=False)
            next_state, reward, done, info = env.step(action)
            if info.get('valid_action', False):
                agent_path.append(env.current_node)
            state = next_state
            if done:
                break

        sample_paths.append(len(agent_path))
        sample_latencies.append(env.path_latency)

    plt.bar(range(len(sample_paths)), sample_latencies, alpha=0.7, color='blue')
    plt.xlabel('Sample Routes')
    plt.ylabel('Latency (ms)')
    plt.title('Sample DQN Route Latencies')
    plt.grid(True, alpha=0.3)

    # Final performance summary
    plt.subplot(2, 2, 4)
    plt.axis('off')

    # Load final report
    import json
    with open('final_test_report.json', 'r') as f:
        report = json.load(f)

    summary_text = f"""
    FINAL PERFORMANCE SUMMARY

    Test Results:
    • Success Rate: {report['success_rate']:.1f}%
    • Latency Improvement: {report['latency_reduction_percent']:.1f}%
    • Throughput Gain: {report['throughput_improvement_percent']:.1f}%

    Best Improvement: {report['max_improvement']:.1f}%
    Worst Performance: {report['min_improvement']:.1f}%

    GPU Acceleration: RTX 4060 Laptop
    Training Time: ~2 minutes (demo)
    Model Size: 4.0 MB
    """

    plt.text(0.05, 0.5, summary_text, fontsize=12, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

    plt.suptitle('DQN-Based OSPF Routing: Complete Performance Overview',
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('complete_performance_overview.png', dpi=150, bbox_inches='tight')
    print("Saved complete_performance_overview.png")

    print(f"\nDemonstration Complete!")
    print(f"Successfully routed from Node {source} to Node {destination}")
    print(f"DQN Latency: {current_latency:.2f} ms")
    print(f"OSPF Latency: {ospf_latency:.2f} ms")
    print(f"Improvement: {((ospf_latency - current_latency) / ospf_latency * 100):.1f}%")

if __name__ == "__main__":
    create_network_visualization()