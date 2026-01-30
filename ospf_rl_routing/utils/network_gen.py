"""
GPU-accelerated 40-node network generator and OSPF simulator.
"""
import numpy as np
import networkx as nx
import pandas as pd
from typing import Dict, Tuple, List, Optional
import torch
import cupy as cp
import time

# Verify CuPy GPU availability
assert cp.is_available(), "CuPy not available - install cupy-cuda12x"
assert cp.cuda.runtime.getDeviceCount() > 0, "No CUDA device visible to CuPy"
print(f"CuPy device count: {cp.cuda.runtime.getDeviceCount()}")
print(f"CuPy device: {cp.cuda.Device().attributes}")

# Set up memory pool for efficient allocation
mpool = cp.cuda.MemoryPool()
cp.cuda.set_allocator(mpool.malloc)
print("CuPy memory pool configured")


class NetworkGenerator:
    """Generates and manages a 40-node network with GPU-accelerated computations."""

    def __init__(self, num_nodes: int = 40, seed: Optional[int] = 42):
        """Initialize network generator.

        Args:
            num_nodes: Number of nodes in the network
            seed: Random seed for reproducibility
        """
        self.num_nodes = num_nodes
        self.seed = seed
        np.random.seed(seed)
        cp.random.seed(seed)
        torch.manual_seed(seed)

        self.G: Optional[nx.Graph] = None
        self.edge_attributes: Dict = {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available! This project requires an RTX GPU.")

    def generate_connected_graph(self) -> nx.Graph:
        """Generate a connected 40-node weighted graph.

        Returns:
            Connected NetworkX graph with edge attributes
        """
        while True:
            # Create random graph with edge probability 0.15 for sparse connectivity
            self.G = nx.erdos_renyi_graph(self.num_nodes, 0.15, seed=self.seed)

            # Check if connected
            if nx.is_connected(self.G):
                break

            # If not connected, add edges to connect components
            components = list(nx.connected_components(self.G))
            for i in range(len(components) - 1):
                node1 = np.random.choice(list(components[i]))
                node2 = np.random.choice(list(components[i + 1]))
                self.G.add_edge(node1, node2)

        # Add edge attributes
        for u, v in self.G.edges():
            self.G[u][v]['link_cost'] = np.random.randint(1, 101)  # OSPF metric
            self.G[u][v]['latency'] = np.random.uniform(1, 50)     # ms
            self.G[u][v]['capacity'] = np.random.uniform(10, 1000)  # Mbps

        return self.G

    def compute_shortest_paths_gpu(self) -> cp.ndarray:
        """Compute all-pairs shortest paths using GPU-accelerated Floyd-Warshall.

        Returns:
            Distance matrix on GPU
        """
        # Convert graph to adjacency matrix
        adj_matrix = nx.adjacency_matrix(self.G, weight='link_cost').todense()

        # Transfer to GPU
        dist_gpu = cp.asarray(adj_matrix, dtype=cp.float32)
        dist_gpu[dist_gpu == 0] = cp.inf
        cp.fill_diagonal(dist_gpu, 0)

        # Floyd-Warshall on GPU
        for k in range(self.num_nodes):
            dist_gpu = cp.minimum(dist_gpu,
                                 dist_gpu[:, k:k+1] + dist_gpu[k:k+1, :])

        return dist_gpu

    def get_next_hop_matrix(self, dist_matrix: cp.ndarray) -> cp.ndarray:
        """Compute next-hop matrix from distance matrix.

        Args:
            dist_matrix: All-pairs shortest path distances

        Returns:
            Next-hop matrix
        """
        next_hop = cp.full((self.num_nodes, self.num_nodes), -1, dtype=cp.int32)

        # Get adjacency matrix with link costs
        adj_matrix = nx.adjacency_matrix(self.G, weight='link_cost').todense()
        adj_gpu = cp.asarray(adj_matrix, dtype=cp.float32)
        adj_gpu[adj_gpu == 0] = cp.inf

        for src in range(self.num_nodes):
            for dst in range(self.num_nodes):
                if src == dst:
                    next_hop[src, dst] = dst
                    continue

                # Find neighbor with minimum distance to destination
                neighbor_dists = adj_gpu[src, :] + dist_matrix[:, dst]
                next_hop[src, dst] = cp.argmin(neighbor_dists)

        return next_hop


class OSPFSimulator:
    """Simulates OSPF routing with GPU acceleration."""

    def __init__(self, network_gen: NetworkGenerator):
        """Initialize OSPF simulator.

        Args:
            network_gen: Network generator instance
        """
        self.network_gen = network_gen
        self.G = network_gen.G
        self.device = network_gen.device

        # Precompute routing tables
        self.dist_matrix = network_gen.compute_shortest_paths_gpu()
        self.next_hop_matrix = network_gen.get_next_hop_matrix(self.dist_matrix)

    def generate_traffic_matrix(self, num_flows: int = 1000) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        """Generate random traffic flows.

        Args:
            num_flows: Number of traffic flows

        Returns:
            Tuple of (sources, destinations, demands) on GPU
        """
        sources = cp.random.randint(0, self.network_gen.num_nodes, num_flows)
        destinations = cp.random.randint(0, self.network_gen.num_nodes, num_flows)

        # Ensure src != dst
        mask = sources == destinations
        while cp.any(mask):
            num_to_replace = int(cp.sum(mask))
            destinations[mask] = cp.random.randint(0, self.network_gen.num_nodes, num_to_replace)
            mask = sources == destinations

        demands = cp.random.uniform(1, 100, num_flows).astype(cp.float32)  # Mbps

        return sources, destinations, demands

    def simulate_ospf_gpu(self, traffic_matrix: Tuple[cp.ndarray, cp.ndarray, cp.ndarray]) -> Dict:
        """Run OSPF simulation with GPU acceleration.

        Args:
            traffic_matrix: Tuple of (sources, destinations, demands)

        Returns:
            Dictionary with simulation metrics
        """
        sources, destinations, demands = traffic_matrix
        num_flows = len(sources)

        # Initialize metrics on GPU
        flow_latencies = cp.zeros(num_flows, dtype=cp.float32)
        edge_throughput = cp.zeros((self.network_gen.num_nodes, self.network_gen.num_nodes), dtype=cp.float32)

        # Get edge attributes as GPU arrays
        edge_latencies = cp.zeros((self.network_gen.num_nodes, self.network_gen.num_nodes), dtype=cp.float32)
        edge_capacities = cp.zeros((self.network_gen.num_nodes, self.network_gen.num_nodes), dtype=cp.float32)

        for u, v, data in self.G.edges(data=True):
            edge_latencies[u, v] = data['latency']
            edge_latencies[v, u] = data['latency']
            edge_capacities[u, v] = data['capacity']
            edge_capacities[v, u] = data['capacity']

        # Simulate each flow
        for i in range(num_flows):
            src = int(sources[i])
            dst = int(destinations[i])
            demand = demands[i]

            # Trace path and accumulate metrics
            current = src
            path_latency = 0.0

            while current != dst:
                next_node = int(self.next_hop_matrix[current, dst])

                # Accumulate latency
                path_latency += edge_latencies[current, next_node]

                # Add throughput
                edge_throughput[current, next_node] += demand

                current = next_node

            flow_latencies[i] = path_latency

        # Calculate utilization
        edge_utilization = cp.zeros_like(edge_throughput)
        mask = edge_capacities != 0
        edge_utilization[mask] = edge_throughput[mask] / edge_capacities[mask]

        # Convert results to CPU for saving
        results = {
            'flow_latencies': cp.asnumpy(flow_latencies),
            'edge_throughput': cp.asnumpy(edge_throughput),
            'edge_utilization': cp.asnumpy(edge_utilization),
            'next_hop_matrix': cp.asnumpy(self.next_hop_matrix),
            'distance_matrix': cp.asnumpy(self.dist_matrix)
        }

        return results

    def benchmark_gpu_speedup(self, num_flows: int = 1000) -> Dict:
        """Benchmark GPU speedup vs CPU implementation.

        Args:
            num_flows: Number of flows to simulate

        Returns:
            Speedup metrics
        """
        traffic = self.generate_traffic_matrix(num_flows)

        # GPU timing
        torch.cuda.synchronize()
        start_gpu = time.time()
        _ = self.simulate_ospf_gpu(traffic)
        torch.cuda.synchronize()
        gpu_time = time.time() - start_gpu

        # CPU timing (simplified version)
        sources_cpu = cp.asnumpy(traffic[0])
        destinations_cpu = cp.asnumpy(traffic[1])
        demands_cpu = cp.asnumpy(traffic[2])

        start_cpu = time.time()
        for i in range(len(sources_cpu)):
            # Simulate CPU shortest path computation
            path = nx.shortest_path(self.G, sources_cpu[i], destinations_cpu[i], weight='link_cost')
        cpu_time = time.time() - start_cpu

        speedup = cpu_time / gpu_time

        return {
            'gpu_time': gpu_time,
            'cpu_time': cpu_time,
            'speedup': speedup,
            'num_flows': num_flows
        }


def run_phase1_simulation() -> pd.DataFrame:
    """Execute Phase 1: OSPF simulation with GPU acceleration.

    Returns:
        DataFrame with classic OSPF metrics
    """
    print("Phase 1: OSPF Simulation Starting...")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU Device: {torch.cuda.get_device_name()}")

    # Generate network
    net_gen = NetworkGenerator(num_nodes=40)
    G = net_gen.generate_connected_graph()
    print(f"Generated connected graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")

    # Initialize OSPF simulator
    ospf_sim = OSPFSimulator(net_gen)

    # Generate traffic matrix
    traffic = ospf_sim.generate_traffic_matrix(num_flows=1000)
    print("Generated 1000 traffic flows")

    # Run simulation
    results = ospf_sim.simulate_ospf_gpu(traffic)
    print("OSPF simulation complete")

    # Benchmark GPU speedup
    speedup_metrics = ospf_sim.benchmark_gpu_speedup(num_flows=1000)
    print(f"GPU Speedup: {speedup_metrics['speedup']:.2f}x")
    print(f"GPU Time: {speedup_metrics['gpu_time']:.4f}s")
    print(f"CPU Time: {speedup_metrics['cpu_time']:.4f}s")

    # Create DataFrame
    sources_cpu = cp.asnumpy(traffic[0])
    destinations_cpu = cp.asnumpy(traffic[1])
    demands_cpu = cp.asnumpy(traffic[2])

    df_data = {
        'flow_id': list(range(1000)),
        'source': sources_cpu,
        'destination': destinations_cpu,
        'demand_mbps': demands_cpu,
        'latency_ms': results['flow_latencies'],
        'gpu_speedup': [speedup_metrics['speedup']] * 1000
    }

    # Add edge utilization stats
    edge_util_flat = results['edge_utilization'].flatten()
    edge_util_nonzero = edge_util_flat[edge_util_flat > 0]

    df_data['avg_edge_utilization'] = [np.mean(edge_util_nonzero)] * 1000
    df_data['max_edge_utilization'] = [np.max(edge_util_nonzero)] * 1000

    df = pd.DataFrame(df_data)

    # Save network for later use
    import pickle
    with open('network_40nodes.gpickle', 'wb') as f:
        pickle.dump(G, f)
    np.save('next_hop_matrix.npy', results['next_hop_matrix'])
    np.save('distance_matrix.npy', results['distance_matrix'])

    return df


if __name__ == "__main__":
    df = run_phase1_simulation()
    df.to_parquet('classic_ospf_metrics.parquet')
    print("\nPhase 1 Complete! Saved classic_ospf_metrics.parquet")
    print(f"Average latency: {df['latency_ms'].mean():.2f} ms")
    print(f"GPU achieved {df['gpu_speedup'].iloc[0]:.1f}x speedup")