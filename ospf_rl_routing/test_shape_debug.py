"""
Diagnostic script to identify tensor shape mismatches in DQN training.
"""
import sys
import os
import numpy as np
import torch

# Fix encoding for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from envs.ospf_rl_env import OspfRLEnv
from agents.dqn_agent import DQNAgent, DQNNetwork

def test_environment_states():
    """Test environment state generation."""
    print("=" * 60)
    print("TEST 1: Environment State Generation")
    print("=" * 60)

    try:
        env = OspfRLEnv()
        print("✓ Environment created successfully")

        # Test reset
        state = env.reset()
        print(f"✓ Environment reset successful")
        print(f"  State type: {type(state)}")
        print(f"  State shape: {state.shape if hasattr(state, 'shape') else 'N/A'}")
        print(f"  State dtype: {state.dtype if hasattr(state, 'dtype') else 'N/A'}")

        if hasattr(state, 'shape'):
            assert state.shape == (160,), f"Expected (160,), got {state.shape}"
            print(f"✓ State shape is correct: {state.shape}")

        # Test step
        action = env.action_space.sample()
        step_result = env.step(action)
        next_state = step_result[0]
        print(f"✓ Environment step successful")
        print(f"  Next state shape: {next_state.shape if hasattr(next_state, 'shape') else 'N/A'}")

        return True
    except Exception as e:
        print(f"✗ Environment test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_network_forward():
    """Test DQN network forward pass with various input shapes."""
    print("\n" + "=" * 60)
    print("TEST 2: DQN Network Forward Pass")
    print("=" * 60)

    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")

        network = DQNNetwork(state_size=160, action_size=40).to(device)
        print("✓ Network created successfully")
        print(f"  fc1: {network.fc1.in_features} -> {network.fc1.out_features}")
        print(f"  fc2: {network.fc2.in_features} -> {network.fc2.out_features}")
        print(f"  fc3: {network.fc3.in_features} -> {network.fc3.out_features}")
        print(f"  fc4: {network.fc4.in_features} -> {network.fc4.out_features}")

        # Test with single sample
        print("\n  Testing single sample input [160]...")
        single_input = torch.randn(160).to(device)
        print(f"    Input shape: {single_input.shape}")
        output = network(single_input)
        print(f"    Output shape: {output.shape}")
        print(f"  ✓ Single sample forward pass successful")

        # Test with batch
        print("\n  Testing batch input [32, 160]...")
        batch_input = torch.randn(32, 160).to(device)
        print(f"    Input shape: {batch_input.shape}")
        output = network(batch_input)
        print(f"    Output shape: {output.shape}")
        print(f"  ✓ Batch forward pass successful")

        return True
    except Exception as e:
        print(f"✗ Network forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_agent_select_action():
    """Test agent action selection."""
    print("\n" + "=" * 60)
    print("TEST 3: Agent Action Selection")
    print("=" * 60)

    try:
        env = OspfRLEnv()
        agent = DQNAgent(state_size=160, action_size=40)
        print("✓ Agent created successfully")

        state = env.reset()
        print(f"  State from env: shape={state.shape}, dtype={state.dtype}")

        action = agent.select_action(state, training=False)
        print(f"✓ Action selection successful: action={action}")

        return True
    except Exception as e:
        print(f"✗ Agent action selection failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_replay_buffer():
    """Test replay buffer storage and sampling."""
    print("\n" + "=" * 60)
    print("TEST 4: Replay Buffer")
    print("=" * 60)

    try:
        env = OspfRLEnv()
        agent = DQNAgent(state_size=160, action_size=40, batch_size=32)
        print("✓ Agent and environment created")

        # Collect experiences
        print("  Collecting experiences...")
        for i in range(100):
            state = env.reset()
            action = env.action_space.sample()
            step_result = env.step(action)
            next_state, reward, done = step_result[0], step_result[1], step_result[2] if len(step_result) == 4 else step_result[2] or step_result[3]

            agent.store_experience(state, action, reward, next_state, done)

            if i == 0:
                print(f"    First state shape: {state.shape}")
                print(f"    First next_state shape: {next_state.shape}")

        print(f"✓ Stored 100 experiences, buffer size: {len(agent.memory)}")

        # Test sampling
        print("  Testing batch sampling...")
        states, actions, rewards, next_states, dones = agent.memory.sample(32)
        print(f"✓ Sampling successful")
        print(f"    states shape: {states.shape}")
        print(f"    next_states shape: {next_states.shape}")

        return True
    except Exception as e:
        print(f"✗ Replay buffer test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_training_step():
    """Test complete training step."""
    print("\n" + "=" * 60)
    print("TEST 5: Complete Training Step")
    print("=" * 60)

    try:
        env = OspfRLEnv()
        agent = DQNAgent(state_size=160, action_size=40, batch_size=32)
        print("✓ Setup complete")

        # Collect enough experiences
        print("  Collecting 100 experiences...")
        for i in range(100):
            state = env.reset()
            done = False
            step_count = 0
            while not done and step_count < 20:
                action = agent.select_action(state, training=True)
                step_result = env.step(action)

                if len(step_result) == 5:
                    next_state, reward, terminated, truncated, info = step_result
                    done = terminated or truncated
                else:
                    next_state, reward, done, info = step_result

                agent.store_experience(state, action, reward, next_state, done)
                state = next_state
                step_count += 1

        print(f"✓ Buffer filled with {len(agent.memory)} experiences")

        # Perform training step
        print("  Performing training step...")
        loss = agent.train_step()
        print(f"✓ Training step successful, loss: {loss:.4f}")

        return True
    except Exception as e:
        print(f"✗ Training step failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all diagnostic tests."""
    print("\n" + "=" * 60)
    print(" DIAGNOSTIC TEST SUITE FOR DQN TRAINING")
    print("=" * 60 + "\n")

    tests = [
        ("Environment States", test_environment_states),
        ("Network Forward Pass", test_network_forward),
        ("Agent Action Selection", test_agent_select_action),
        ("Replay Buffer", test_replay_buffer),
        ("Training Step", test_training_step),
    ]

    results = []
    for test_name, test_func in tests:
        passed = test_func()
        results.append((test_name, passed))

    # Summary
    print("\n" + "=" * 60)
    print(" TEST SUMMARY")
    print("=" * 60)
    for test_name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{status}: {test_name}")

    all_passed = all(passed for _, passed in results)
    print("\n" + "=" * 60)
    if all_passed:
        print("✓ ALL TESTS PASSED - Ready for training!")
    else:
        print("✗ SOME TESTS FAILED - Fixes needed")
    print("=" * 60 + "\n")

    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
