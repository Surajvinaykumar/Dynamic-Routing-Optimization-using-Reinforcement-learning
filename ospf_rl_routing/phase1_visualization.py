"""
Create comprehensive Phase 1 OSPF simulation visualization.
"""
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import pickle
import json

def create_phase1_visualization():
    """Create comprehensive Phase 1 OSPF simulation visualization."""
    print("Creating Phase 1 OSPF Simulation Visualization...")

    # Load Phase 1 data
    df = pd.read_parquet('classic_ospf_metrics.parquet')

    # Load network
    with open('network_40nodes.gpickle', 'rb') as f:
        G = pickle.load(f)

    # Load matrices
    next_hop_matrix = np.load('next_hop_matrix.npy')
    distance_matrix = np.load('distance_matrix.npy')

    print(f"Loaded network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"Loaded {len(df)} traffic flows")

    # Create comprehensive visualization
    fig = plt.figure(figsize=(20, 16))
    fig.suptitle('Phase 1: GPU-Accelerated OSPF Baseline Simulation\n40-Node Network Analysis & Performance Metrics',
                fontsize=20, fontweight='bold', y=0.95)

    # Create grid layout (4x3)
    gs = fig.add_gridspec(4, 3, hspace=0.4, wspace=0.3)

    # 1. Network Topology (spans 2x2)
    ax_network = fig.add_subplot(gs[0:2, 0:2])
    create_network_topology(ax_network, G, df)

    # 2. Latency Distribution
    ax_latency = fig.add_subplot(gs[0, 2])
    create_latency_distribution(ax_latency, df)

    # 3. Network Statistics
    ax_stats = fig.add_subplot(gs[1, 2])
    create_network_statistics(ax_stats, G)

    # 4. Traffic Flow Analysis
    ax_traffic = fig.add_subplot(gs[2, 0])
    create_traffic_analysis(ax_traffic, df)

    # 5. Distance Matrix Heatmap
    ax_distance = fig.add_subplot(gs[2, 1])
    create_distance_heatmap(ax_distance, distance_matrix)

    # 6. Performance Metrics
    ax_perf = fig.add_subplot(gs[2, 2])
    create_performance_metrics(ax_perf, df)

    # 7. GPU Performance Analysis (spans full bottom row)
    ax_gpu = fig.add_subplot(gs[3, :])
    create_gpu_analysis(ax_gpu, df)

    plt.savefig('phase1_ospf_visualization.png', dpi=200, bbox_inches='tight')
    print("Saved: phase1_ospf_visualization.png")

def create_network_topology(ax, G, df):
    """Create network topology visualization with traffic flows."""
    ax.set_title('40-Node Network Topology with OSPF Traffic Flows', fontsize=16, fontweight='bold')

    # Create layout
    pos = nx.spring_layout(G, k=1.5, iterations=50, seed=42)

    # Calculate edge utilization from traffic data
    edge_traffic = {}
    for _, row in df.head(100).iterrows():  # Sample first 100 flows
        src, dst = int(row['source']), int(row['destination'])

        # Get OSPF path (simplified - use direct connection if exists)
        if G.has_edge(src, dst):
            edge_key = tuple(sorted([src, dst]))
            edge_traffic[edge_key] = edge_traffic.get(edge_key, 0) + row['demand_mbps']

    # Draw edges with traffic-based coloring
    edge_colors = []
    edge_widths = []
    max_traffic = max(edge_traffic.values()) if edge_traffic else 1

    for u, v in G.edges():
        edge_key = tuple(sorted([u, v]))
        traffic = edge_traffic.get(edge_key, 0)

        # Color based on traffic
        if traffic == 0:
            color = 'lightgray'
            width = 0.5
        else:
            intensity = traffic / max_traffic
            if intensity < 0.3:
                color = 'lightblue'
            elif intensity < 0.7:
                color = 'orange'
            else:
                color = 'red'
            width = 0.5 + intensity * 2

        edge_colors.append(color)
        edge_widths.append(width)

    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=edge_colors, width=edge_widths, alpha=0.7)

    # Draw nodes with degree-based sizing
    degrees = [G.degree(n) for n in G.nodes()]
    node_sizes = [50 + d * 20 for d in degrees]

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color='lightblue',
                          node_size=node_sizes, edgecolors='black', linewidths=1)

    # Add labels for high-degree nodes
    high_degree_nodes = [n for n in G.nodes() if G.degree(n) >= np.percentile(degrees, 90)]
    high_degree_pos = {n: pos[n] for n in high_degree_nodes}
    nx.draw_networkx_labels(G, high_degree_pos, ax=ax, font_size=8)

    # Add legend
    legend_elements = [
        plt.Line2D([0], [0], color='lightgray', lw=2, label='No Traffic'),
        plt.Line2D([0], [0], color='lightblue', lw=2, label='Low Traffic'),
        plt.Line2D([0], [0], color='orange', lw=2, label='Medium Traffic'),
        plt.Line2D([0], [0], color='red', lw=2, label='High Traffic')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    ax.axis('off')

def create_latency_distribution(ax, df):
    """Create latency distribution histogram."""
    ax.set_title('OSPF Latency Distribution', fontsize=14, fontweight='bold')

    latencies = df['latency_ms']
    ax.hist(latencies, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    ax.axvline(latencies.mean(), color='red', linestyle='--', linewidth=2,
              label=f'Mean: {latencies.mean():.1f} ms')
    ax.axvline(latencies.median(), color='green', linestyle='--', linewidth=2,
              label=f'Median: {latencies.median():.1f} ms')

    ax.set_xlabel('Latency (ms)')
    ax.set_ylabel('Frequency')
    ax.legend()
    ax.grid(True, alpha=0.3)

def create_network_statistics(ax, G):
    """Create network statistics display."""
    ax.set_title('Network Properties', fontsize=14, fontweight='bold')
    ax.axis('off')

    # Calculate statistics
    degrees = [G.degree(n) for n in G.nodes()]
    edge_costs = [d['link_cost'] for u, v, d in G.edges(data=True)]
    edge_latencies = [d['latency'] for u, v, d in G.edges(data=True)]
    edge_capacities = [d['capacity'] for u, v, d in G.edges(data=True)]

    stats_text = f"""
    NETWORK TOPOLOGY:
    • Nodes: {G.number_of_nodes()}
    • Edges: {G.number_of_edges()}
    • Density: {nx.density(G):.3f}
    • Connected: {nx.is_connected(G)}
    • Diameter: {nx.diameter(G)}

    NODE CHARACTERISTICS:
    • Avg Degree: {np.mean(degrees):.1f}
    • Max Degree: {np.max(degrees)}
    • Min Degree: {np.min(degrees)}

    EDGE ATTRIBUTES:
    • Link Costs: {np.min(edge_costs)}-{np.max(edge_costs)}
    • Latencies: {np.min(edge_latencies):.1f}-{np.max(edge_latencies):.1f} ms
    • Capacities: {np.min(edge_capacities):.0f}-{np.max(edge_capacities):.0f} Mbps
    """

    ax.text(0.05, 0.5, stats_text, fontsize=11, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8),
            family='monospace')

def create_traffic_analysis(ax, df):
    """Create traffic demand analysis."""
    ax.set_title('Traffic Demand Analysis', fontsize=14, fontweight='bold')

    demands = df['demand_mbps']
    ax.hist(demands, bins=25, alpha=0.7, color='lightcoral', edgecolor='black')
    ax.axvline(demands.mean(), color='blue', linestyle='--', linewidth=2,
              label=f'Mean: {demands.mean():.1f} Mbps')

    ax.set_xlabel('Demand (Mbps)')
    ax.set_ylabel('Number of Flows')
    ax.legend()
    ax.grid(True, alpha=0.3)

def create_distance_heatmap(ax, distance_matrix):
    """Create distance matrix heatmap."""
    ax.set_title('OSPF Distance Matrix', fontsize=14, fontweight='bold')

    # Sample a subset for visualization
    sample_size = 20
    sample_indices = np.random.choice(distance_matrix.shape[0], sample_size, replace=False)
    sample_matrix = distance_matrix[np.ix_(sample_indices, sample_indices)]

    im = ax.imshow(sample_matrix, cmap='viridis', aspect='auto')
    ax.set_xlabel('Node ID (sample)')
    ax.set_ylabel('Node ID (sample)')

    # Add colorbar
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='OSPF Distance')

def create_performance_metrics(ax, df):
    """Create performance metrics summary."""
    ax.set_title('OSPF Performance Summary', fontsize=14, fontweight='bold')
    ax.axis('off')

    # Calculate metrics
    avg_latency = df['latency_ms'].mean()
    avg_demand = df['demand_mbps'].mean()
    total_traffic = df['demand_mbps'].sum()
    avg_utilization = df['avg_edge_utilization'].mean()
    max_utilization = df['max_edge_utilization'].mean()

    metrics_text = f"""
    OSPF PERFORMANCE METRICS:

    Traffic Characteristics:
    • Total Flows: {len(df):,}
    • Avg Demand: {avg_demand:.1f} Mbps
    • Total Traffic: {total_traffic:.0f} Mbps

    Latency Performance:
    • Average: {avg_latency:.2f} ms
    • Minimum: {df['latency_ms'].min():.2f} ms
    • Maximum: {df['latency_ms'].max():.2f} ms
    • Std Dev: {df['latency_ms'].std():.2f} ms

    Network Utilization:
    • Avg Edge Util: {avg_utilization:.1%}
    • Max Edge Util: {max_utilization:.1%}

    GPU Acceleration:
    • Speedup: {df['gpu_speedup'].iloc[0]:.1f}x
    """

    ax.text(0.05, 0.5, metrics_text, fontsize=10, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8),
            family='monospace')

def create_gpu_analysis(ax, df):
    """Create GPU performance analysis."""
    ax.set_title('GPU Acceleration Performance Analysis', fontsize=16, fontweight='bold')
    ax.axis('off')

    speedup = df['gpu_speedup'].iloc[0]

    # Create sub-plots for GPU analysis
    # Left: Speedup comparison
    ax_left = plt.subplot2grid((1, 3), (0, 0))
    methods = ['CPU\nBaseline', 'GPU\nAccelerated']
    times = [1.0, 1.0/speedup if speedup > 0 else 1.0]
    colors = ['orange', 'green']

    bars = ax_left.bar(methods, times, color=colors, alpha=0.7)
    ax_left.set_ylabel('Relative Computation Time')
    ax_left.set_title('CPU vs GPU Performance')
    ax_left.grid(True, alpha=0.3)

    # Add speedup label
    for bar, time in zip(bars, times):
        height = bar.get_height()
        ax_left.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    f'{1/time:.1f}x' if time < 1 else '1.0x',
                    ha='center', va='bottom', fontweight='bold')

    # Middle: Technology stack
    ax_middle = plt.subplot2grid((1, 3), (0, 1))
    ax_middle.axis('off')
    ax_middle.set_title('GPU Technology Stack')

    tech_text = """
    HARDWARE:
    • NVIDIA RTX 4060 Laptop GPU
    • 8.59 GB GPU Memory
    • CUDA 12.1 Support

    SOFTWARE STACK:
    • CuPy: GPU array operations
    • PyTorch: Neural network training
    • CUDA Kernels: Matrix operations
    • Mixed Precision: FP16/FP32

    ACCELERATION TARGETS:
    • Floyd-Warshall Algorithm
    • Traffic Matrix Computation
    • Utilization Calculations
    • Path Finding Operations
    """

    ax_middle.text(0.05, 0.5, tech_text, fontsize=10, verticalalignment='center',
                  bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8),
                  family='monospace')

    # Right: Performance implications
    ax_right = plt.subplot2grid((1, 3), (0, 2))
    ax_right.axis('off')
    ax_right.set_title('Performance Impact')

    impact_text = f"""
    SIMULATION RESULTS:

    Baseline Performance:
    • 1000 flows simulated
    • {df['latency_ms'].mean():.1f} ms avg latency
    • {G.number_of_nodes()} nodes processed
    • {G.number_of_edges()} edges analyzed

    GPU Acceleration Benefits:
    • {speedup:.1f}x faster computation
    • Parallel matrix operations
    • Efficient memory management
    • Scalable to larger networks

    Real-world Impact:
    • Faster network planning
    • Real-time optimization
    • Large-scale simulations
    • Reduced computation costs
    """

    ax_right.text(0.05, 0.5, impact_text, fontsize=10, verticalalignment='center',
                 bbox=dict(boxstyle='round', facecolor='lightpink', alpha=0.8),
                 family='monospace')

if __name__ == "__main__":
    create_phase1_visualization()