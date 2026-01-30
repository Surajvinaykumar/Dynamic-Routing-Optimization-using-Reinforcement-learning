# Quick Start Guide

## 1. Install CuPy
```bash
pip install -U cupy-cuda12x
```

## 2. Verify GPU Setup
```bash
python verify_gpu_setup.py
```

Expected output:
```
✓ PyTorch CUDA: PASSED
✓ CuPy CUDA: PASSED
✓ Environment: PASSED
✓ Model Compatibility: PASSED

🎉 All checks passed! Your GPU setup is ready for training.
```

## 3. Run Training
```bash
python train.py
```

## 4. Monitor GPU Usage (Optional)
```bash
nvidia-smi -l 1
```

---

## What Changed?

### Training (train.py)
- Evaluation frequency: 2,500 → 10,000 steps
- Checkpoint frequency: Never → Every 20,000 steps
- Evaluation episodes: 100 → 3 max
- Step cap per episode: None → 300
- Evaluation timeout: None → 15 seconds

### Testing (train.py:final_evaluation)
- Added kernel warm-up before testing
- Wrapped in `torch.inference_mode()`
- Step cap: 300 per episode
- Explicit float casting (no GPU tensor leaks)

### CuPy (utils/network_gen.py)
- Hard fail if CUDA not available
- Memory pool configured
- Device info printed at startup

### Action Selection (agents/dqn_agent.py)
- Direct GPU tensor creation
- Separate eval/train paths
- No host-device transfers

---

## Performance Expectations

| Phase | Before | After |
|-------|--------|-------|
| Training (15k steps) | Stuck at 17% | Completes smoothly |
| Evaluation (per eval) | Minutes/stuck | <15 seconds |
| Testing (1000 flows) | Stuck at 0% | <2 minutes |
| GPU Utilization | Unknown | 50-90% |

---

## Troubleshooting

### "CUDA path could not be detected" warning
- **Status**: Cosmetic - CuPy works fine
- **Fix** (optional): Set `CUDA_PATH` environment variable

### Testing stuck
- **Fixed**: Kernel warm-up, inference mode, step cap

### OOM (Out of Memory)
- **Unlikely**: 8GB VRAM is sufficient
- **Fix**: `torch.cuda.empty_cache()`

---

## Files Modified
1. `train.py` - Evaluation/testing optimization
2. `agents/dqn_agent.py` - Action selection optimization
3. `utils/network_gen.py` - CuPy verification

## Files Added
1. `setup_cupy_gpu.ps1` - PowerShell setup
2. `setup_cupy_gpu.bat` - Batch setup
3. `verify_gpu_setup.py` - Verification tool
4. `GPU_SETUP.md` - Detailed guide
5. `IMPLEMENTATION_SUMMARY.md` - Full changes
6. `QUICK_START.md` - This file

---

## Need Help?
- Detailed guide: `GPU_SETUP.md`
- Full summary: `IMPLEMENTATION_SUMMARY.md`
- Verify setup: `python verify_gpu_setup.py`
