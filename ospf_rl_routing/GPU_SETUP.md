# GPU Setup Guide for CuPy Acceleration

This guide ensures CuPy runs on your NVIDIA GPU (not CPU) for maximum performance.

## Prerequisites

- Windows OS
- NVIDIA RTX GPU with 32 GB VRAM
- CUDA 12.1 installed
- PyTorch 2.5.1+cu121 installed
- Python 3.8+

## Quick Setup (Recommended)

Run the PowerShell setup script as administrator or current user:

```powershell
# Run in PowerShell (Admin recommended for system-wide setup)
cd C:\Users\srjvn\Desktop\295b\ospf_rl_routing
.\setup_cupy_gpu.ps1
```

This script will:
1. Install `cupy-cuda12x`
2. Set `CUDA_PATH` environment variable
3. Add CUDA to system PATH
4. Verify CuPy can access your GPU
5. Configure memory pool for efficient allocation

## Manual Setup

If you prefer to set up manually, follow these steps:

### Step 1: Install CuPy

```bash
pip install -U cupy-cuda12x
```

### Step 2: Set Environment Variables

**In PowerShell (for current session):**
```powershell
$env:CUDA_PATH="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1"
$env:PATH+=";C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\libnvvp"
```

**To persist permanently:**
1. Open System Properties → Advanced → Environment Variables
2. Add User Variable:
   - Name: `CUDA_PATH`
   - Value: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1`
3. Edit User Variable `PATH`, add:
   - `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin`
   - `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\libnvvp`

### Step 3: Verify Installation

```python
import cupy as cp

# Check CuPy is available
assert cp.is_available(), "CuPy not available"
assert cp.cuda.runtime.getDeviceCount() > 0, "No CUDA device visible to CuPy"

# Print device info
print(f"Device count: {cp.cuda.runtime.getDeviceCount()}")
print(f"Device: {cp.cuda.Device().attributes}")

# Test computation
a = cp.array([1, 2, 3])
b = a * 2
print("GPU test passed!")
```

## Troubleshooting

### Issue: "CuPy not available" or "CUDA path could not be detected"

**Solution:**
1. Verify CUDA is installed:
   ```powershell
   Test-Path "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1"
   ```
2. Check CUDA version:
   ```bash
   nvcc --version
   ```
3. Ensure `CUDA_PATH` is set correctly
4. Restart your terminal/IDE after setting environment variables

### Issue: "No CUDA device visible to CuPy"

**Solution:**
1. Verify GPU driver is installed:
   ```bash
   nvidia-smi
   ```
2. Check PyTorch can see CUDA:
   ```python
   import torch
   print(torch.cuda.is_available())
   print(torch.cuda.get_device_name())
   ```
3. Reinstall cupy-cuda12x:
   ```bash
   pip uninstall cupy-cuda12x
   pip install cupy-cuda12x
   ```

### Issue: Testing stuck at 0%

**Causes:**
- CuPy falling back to CPU
- Missing kernel warm-up
- Host-device transfers in tight loops
- No inference mode during testing

**Solution:**
The updated code now includes:
- GPU verification at startup (fails fast if CUDA missing)
- Kernel warm-up before testing loop
- `torch.inference_mode()` wrapper
- Memory pool for efficient allocation
- Step cap (300 max) to prevent infinite loops

### Issue: Out of Memory (OOM)

**Solution:**
The testing loop processes flows sequentially (not batched) to avoid OOM. Each flow uses minimal memory (~160 floats per state). With 32 GB VRAM, this should never OOM.

If you still encounter OOM:
1. Check GPU memory usage: `nvidia-smi`
2. Clear CUDA cache:
   ```python
   import torch
   torch.cuda.empty_cache()
   ```

## Performance Expectations

After proper setup:
- **Training**: Progress bar moves smoothly, evaluations complete in seconds
- **Testing (1000 flows)**: Should complete in under 2 minutes
- **GPU Utilization**: 50-90% during training/testing (check with `nvidia-smi`)

## Code Changes Made

### 1. GPU Verification (network_gen.py)
```python
# Hard fail if CUDA not detected
assert cp.is_available(), "CuPy not available"
assert cp.cuda.runtime.getDeviceCount() > 0, "No CUDA device visible"
```

### 2. Memory Pool (network_gen.py)
```python
# Efficient allocation, prevents frequent malloc
mpool = cp.cuda.MemoryPool()
cp.cuda.set_allocator(mpool.malloc)
```

### 3. Kernel Warm-up (train.py:final_evaluation)
```python
# Compile kernels before timing starts
agent.q_network.eval()
with torch.inference_mode():
    _ = agent.q_network(torch.zeros(1, 160, device='cuda'))
torch.cuda.synchronize()
```

### 4. Optimized Testing Loop (train.py:final_evaluation)
```python
# Keep model in eval mode, use inference_mode for entire loop
agent.q_network.eval()
with torch.inference_mode():
    for i in tqdm(range(num_flows)):
        # ... testing code ...
```

### 5. Step Cap (train.py:final_evaluation)
```python
# Prevent infinite loops
max_steps = 300
while not done and step_count < max_steps:
    # ... step code ...
```

## Verification Checklist

- [ ] `cupy-cuda12x` installed
- [ ] `CUDA_PATH` environment variable set
- [ ] CUDA bin directories in PATH
- [ ] CuPy prints device info at startup
- [ ] No "CUDA path could not be detected" warning
- [ ] `cp.cuda.runtime.getDeviceCount() >= 1`
- [ ] Testing progress bar starts immediately
- [ ] Training completes without long pauses
- [ ] GPU utilization >50% during training (check `nvidia-smi`)

## Additional Resources

- [CuPy Installation Guide](https://docs.cupy.dev/en/stable/install.html)
- [CUDA Toolkit Download](https://developer.nvidia.com/cuda-downloads)
- [PyTorch CUDA Support](https://pytorch.org/get-started/locally/)
