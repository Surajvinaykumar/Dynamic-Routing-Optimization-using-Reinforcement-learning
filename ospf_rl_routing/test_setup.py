"""
Quick test script to verify project setup.
"""
import sys
import torch
import warnings
warnings.filterwarnings('ignore')

def test_cuda():
    """Test CUDA availability."""
    print("=" * 60)
    print("TESTING CUDA/GPU SETUP")
    print("=" * 60)

    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")

    if cuda_available:
        print(f"GPU Device: {torch.cuda.get_device_name()}")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"PyTorch Version: {torch.__version__}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

        # Test basic GPU operation
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()
        z = torch.matmul(x, y)
        torch.cuda.synchronize()
        print("[OK] Basic GPU operations working")
    else:
        print("[WARNING] CUDA not available - project requires GPU!")
        return False

    return True

def test_imports():
    """Test all module imports."""
    print("\n" + "=" * 60)
    print("TESTING MODULE IMPORTS")
    print("=" * 60)

    try:
        import numpy as np
        print("[OK] NumPy imported")

        import pandas as pd
        print("[OK] Pandas imported")

        import networkx as nx
        print("[OK] NetworkX imported")

        import matplotlib.pyplot as plt
        print("[OK] Matplotlib imported")

        import gymnasium as gym
        print("[OK] Gymnasium imported")

        try:
            import cupy as cp
            print("[OK] CuPy imported")
        except ImportError:
            print("[WARNING] CuPy not installed - will affect Phase 1 GPU speedup")
            print("  Install with: pip install cupy-cuda11x")

        # Test local imports
        sys.path.insert(0, 'C:\\Users\\srjvn\\Desktop\\295b\\ospf_rl_routing')

        from utils.network_gen import NetworkGenerator, OSPFSimulator
        print("[OK] Network generator imported")

        from agents.dqn_agent import DQNAgent
        print("[OK] DQN agent imported")

        from envs.ospf_rl_env import OspfRLEnv
        print("[OK] Environment imported")

        from vis.live_vis import LiveVisualizer
        print("[OK] Visualizer imported")

        return True

    except ImportError as e:
        print(f"[ERROR] Import error: {e}")
        return False

def test_network_creation():
    """Test basic network creation."""
    print("\n" + "=" * 60)
    print("TESTING NETWORK CREATION")
    print("=" * 60)

    try:
        from utils.network_gen import NetworkGenerator
        import networkx as nx

        net_gen = NetworkGenerator(num_nodes=40)
        G = net_gen.generate_connected_graph()

        print(f"[OK] Created network with {G.number_of_nodes()} nodes")
        print(f"[OK] Network has {G.number_of_edges()} edges")
        print(f"[OK] Network is connected: {nx.is_connected(G)}")

        # Check edge attributes
        edge = list(G.edges(data=True))[0]
        required_attrs = ['link_cost', 'latency', 'capacity']
        for attr in required_attrs:
            if attr in edge[2]:
                print(f"[OK] Edge has '{attr}' attribute")
            else:
                print(f"[ERROR] Edge missing '{attr}' attribute")
                return False

        return True

    except Exception as e:
        print(f"[ERROR] Network creation error: {e}")
        return False

def test_dqn_initialization():
    """Test DQN agent initialization."""
    print("\n" + "=" * 60)
    print("TESTING DQN AGENT")
    print("=" * 60)

    try:
        from agents.dqn_agent import DQNAgent
        import numpy as np

        agent = DQNAgent(
            state_size=160,
            action_size=40,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )

        print(f"[OK] DQN agent created")
        print(f"[OK] Using device: {agent.device}")

        # Test forward pass
        state = torch.randn(1, 160).to(agent.device)
        with torch.no_grad():
            q_values = agent.q_network(state)

        print(f"[OK] Forward pass successful, Q-values shape: {q_values.shape}")

        # Test memory
        dummy_state = np.random.randn(160)
        agent.store_experience(dummy_state, 0, 1.0, dummy_state, False)
        print(f"[OK] Experience stored, buffer size: {len(agent.memory)}")

        return True

    except Exception as e:
        print(f"[ERROR] DQN initialization error: {e}")
        return False

def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print(" DQN-OSPF PROJECT SETUP TEST")
    print("=" * 60)

    all_passed = True

    # Run tests
    if not test_cuda():
        all_passed = False

    if not test_imports():
        all_passed = False

    import networkx as nx
    if not test_network_creation():
        all_passed = False

    if torch.cuda.is_available():
        if not test_dqn_initialization():
            all_passed = False

    # Summary
    print("\n" + "=" * 60)
    if all_passed:
        print(" [OK] ALL TESTS PASSED - READY TO TRAIN!")
        print("=" * 60)
        print("\nNext steps:")
        print("1. Run training: python ospf_rl_routing/train.py")
        print("2. After training, visualize: python ospf_rl_routing/vis/live_vis.py")
    else:
        print(" [WARNING] SOME TESTS FAILED - CHECK SETUP")
        print("=" * 60)
        print("\nTroubleshooting:")
        print("1. Ensure CUDA is installed: nvidia-smi")
        print("2. Install missing packages: pip install -r ospf_rl_routing/requirements.txt")
        print("3. For CuPy: pip install cupy-cuda11x")

    return all_passed

if __name__ == "__main__":
    success = main()