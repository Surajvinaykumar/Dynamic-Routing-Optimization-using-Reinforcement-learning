# Quick Start Guide

## 1. Install Dependencies
```bash
cd C:\Users\srjvn\Desktop\295b\ospf_rl_routing
pip install -r requirements.txt
```

## 2. Test Setup
```bash
python test_setup.py
```

## 3. Train the DQN Agent
```bash
python train.py
```

This will:
- Generate a 40-node network
- Run OSPF baseline with GPU acceleration
- Train DQN for 100k steps (~30 minutes on RTX)
- Save model and metrics

## 4. View Results
After training completes, you'll have:
- `classic_ospf_metrics.parquet` - Baseline OSPF performance
- `dqn_model.pth` - Trained DQN weights
- `latency_curve.png` - Training progress visualization
- `final_test_report.json` - Final evaluation metrics

## 5. Run Live Visualization
```bash
python vis/live_vis.py
```

Watch the trained agent route packets in real-time for 60 seconds!

## Expected Output

### Training
```
GPU Device: NVIDIA GeForce RTX 3080
Phase 1: OSPF Simulation Starting...
GPU Speedup: 7.3x
Phase 2: Training DQN Agent
Training for 100000 steps...
Steps: 100000, Avg Improvement: 15.2%
Training completed in 28.3 minutes
```

### Final Results
```json
{
  "latency_reduction_percent": 15.04,
  "throughput_improvement_percent": 12.3,
  "success_rate": 98.5
}
```

## VS Code Integration

Use the provided launch configurations:
1. Press `F5` to run
2. Select configuration:
   - "Test Setup" - Verify installation
   - "Train DQN Agent" - Full training
   - "Run Live Visualizer" - Watch agent in action

## Troubleshooting

### CUDA Not Available
```bash
# Check NVIDIA driver
nvidia-smi

# Reinstall PyTorch with CUDA
pip uninstall torch
pip install torch==2.1.0+cu118 -f https://download.pytorch.org/whl/torch_stable.html
```

### CuPy Not Installed
```bash
pip install cupy-cuda11x
```

### Out of GPU Memory
Reduce batch size in train.py:
```python
agent = DQNAgent(batch_size=256)  # Instead of 512
```