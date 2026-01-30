"""
Verification script to check GPU setup for CuPy and PyTorch.
Run this before training to ensure everything is configured correctly.
"""
import sys
import os

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    os.system('chcp 65001 > nul')
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

def check_pytorch():
    """Check PyTorch CUDA availability."""
    print("=" * 60)
    print("1. Checking PyTorch CUDA Setup...")
    print("=" * 60)
    try:
        import torch
        print(f"✓ PyTorch version: {torch.__version__}")

        if torch.cuda.is_available():
            print(f"✓ CUDA available: Yes")
            print(f"✓ CUDA version: {torch.version.cuda}")
            print(f"✓ Device count: {torch.cuda.device_count()}")
            print(f"✓ Current device: {torch.cuda.current_device()}")
            print(f"✓ Device name: {torch.cuda.get_device_name()}")

            # Memory info
            props = torch.cuda.get_device_properties(0)
            total_mem = props.total_memory / (1024**3)
            print(f"✓ Total GPU memory: {total_mem:.1f} GB")

            # Quick computation test
            x = torch.randn(100, 100, device='cuda')
            y = torch.matmul(x, x)
            torch.cuda.synchronize()
            print(f"✓ PyTorch GPU computation test: PASSED")
            return True
        else:
            print("✗ CUDA not available to PyTorch")
            return False

    except Exception as e:
        print(f"✗ PyTorch error: {e}")
        return False


def check_cupy():
    """Check CuPy CUDA availability."""
    print("\n" + "=" * 60)
    print("2. Checking CuPy CUDA Setup...")
    print("=" * 60)
    try:
        import cupy as cp

        # Check availability
        if not cp.is_available():
            print("✗ CuPy is not available")
            print("  Install with: pip install cupy-cuda12x")
            return False

        print(f"✓ CuPy is available")

        # Check device count
        device_count = cp.cuda.runtime.getDeviceCount()
        if device_count == 0:
            print("✗ No CUDA device visible to CuPy")
            print("  Check CUDA_PATH environment variable")
            return False

        print(f"✓ Device count: {device_count}")

        # Get device info
        device = cp.cuda.Device()
        try:
            attrs = device.attributes
            if 'name' in attrs:
                print(f"✓ Device name: {attrs['name'].decode()}")
            else:
                # Alternative way to get device name
                import torch
                if torch.cuda.is_available():
                    print(f"✓ Device name: {torch.cuda.get_device_name(0)}")

            if 'ComputeCapabilityMajor' in attrs and 'ComputeCapabilityMinor' in attrs:
                print(f"✓ Compute capability: {attrs['ComputeCapabilityMajor']}.{attrs['ComputeCapabilityMinor']}")
            else:
                compute_cap = device.compute_capability
                print(f"✓ Compute capability: {compute_cap}")
        except Exception as e:
            # Fallback: just verify basic functionality
            import torch
            if torch.cuda.is_available():
                print(f"✓ Device name: {torch.cuda.get_device_name(0)}")
            print(f"✓ Device detected (detailed info unavailable)")

        # Memory info
        free_mem, total_mem = cp.cuda.runtime.memGetInfo()
        print(f"✓ Total memory: {total_mem / (1024**3):.1f} GB")
        print(f"✓ Free memory: {free_mem / (1024**3):.1f} GB")

        # Test memory pool
        mpool = cp.cuda.MemoryPool()
        cp.cuda.set_allocator(mpool.malloc)
        print(f"✓ Memory pool configured")

        # Quick computation test
        a = cp.array([1, 2, 3, 4, 5])
        b = a * 2
        c = cp.sum(b)
        result = cp.asnumpy(c)
        assert result == 30, f"Expected 30, got {result}"
        print(f"✓ CuPy GPU computation test: PASSED")

        return True

    except ImportError:
        print("✗ CuPy not installed")
        print("  Install with: pip install cupy-cuda12x")
        return False
    except Exception as e:
        print(f"✗ CuPy error: {e}")
        return False


def check_environment():
    """Check environment variables."""
    print("\n" + "=" * 60)
    print("3. Checking Environment Variables...")
    print("=" * 60)
    import os

    cuda_path = os.environ.get('CUDA_PATH')
    if cuda_path:
        print(f"✓ CUDA_PATH: {cuda_path}")

        # Check if path exists
        if os.path.exists(cuda_path):
            print(f"✓ CUDA path exists")

            # Check for bin directory
            bin_path = os.path.join(cuda_path, 'bin')
            if os.path.exists(bin_path):
                print(f"✓ CUDA bin directory found")

                # Check for nvcc
                nvcc_path = os.path.join(bin_path, 'nvcc.exe')
                if os.path.exists(nvcc_path):
                    print(f"✓ nvcc compiler found")
                else:
                    print(f"⚠ nvcc not found (may not be critical)")
            else:
                print(f"⚠ CUDA bin directory not found")
        else:
            print(f"✗ CUDA path does not exist")
            return False
    else:
        print("⚠ CUDA_PATH not set (CuPy may still work)")
        print("  Set with: $env:CUDA_PATH='C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.1'")

    # Check PATH
    path_env = os.environ.get('PATH', '')
    if 'CUDA' in path_env:
        print("✓ CUDA found in PATH")
    else:
        print("⚠ CUDA not in PATH (may cause issues)")

    return True


def check_model_compatibility():
    """Check if model can run on GPU."""
    print("\n" + "=" * 60)
    print("4. Checking Model Compatibility...")
    print("=" * 60)
    try:
        import torch
        import torch.nn as nn

        # Create a simple model similar to DQN
        class TestModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(160, 512)
                self.fc2 = nn.Linear(512, 256)
                self.fc3 = nn.Linear(256, 40)

            def forward(self, x):
                x = torch.relu(self.fc1(x))
                x = torch.relu(self.fc2(x))
                return self.fc3(x)

        model = TestModel().cuda()
        print("✓ Model created on GPU")

        # Test forward pass
        x = torch.randn(64, 160, device='cuda')
        with torch.inference_mode():
            y = model(x)
        torch.cuda.synchronize()
        print("✓ Forward pass test: PASSED")

        # Test inference mode
        model.eval()
        with torch.inference_mode():
            y = model(x)
        torch.cuda.synchronize()
        print("✓ Inference mode test: PASSED")

        # Check mixed precision
        try:
            with torch.amp.autocast('cuda'):
                y = model(x)
            torch.cuda.synchronize()
            print("✓ Mixed precision (AMP) test: PASSED")
        except Exception as e:
            print(f"⚠ Mixed precision test failed (may not be critical): {e}")

        return True

    except Exception as e:
        print(f"✗ Model compatibility error: {e}")
        return False


def main():
    """Run all checks."""
    print("\n" + "=" * 60)
    print("  GPU Setup Verification for DQN Training")
    print("=" * 60)

    results = []
    results.append(("PyTorch CUDA", check_pytorch()))
    results.append(("CuPy CUDA", check_cupy()))
    results.append(("Environment", check_environment()))
    results.append(("Model Compatibility", check_model_compatibility()))

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    all_passed = True
    for name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        color = "\033[92m" if passed else "\033[91m"
        reset = "\033[0m"
        print(f"{name}: {color}{status}{reset}")
        if not passed:
            all_passed = False

    print("=" * 60)

    if all_passed:
        print("\n🎉 All checks passed! Your GPU setup is ready for training.")
        print("\nYou can now run:")
        print("  python train.py")
        return 0
    else:
        print("\n❌ Some checks failed. Please review the errors above.")
        print("\nCommon fixes:")
        print("  1. Install CuPy: pip install cupy-cuda12x")
        print("  2. Set CUDA_PATH environment variable")
        print("  3. Update GPU drivers")
        print("  4. Verify CUDA 12.1 is installed")
        print("\nFor detailed help, see GPU_SETUP.md")
        return 1


if __name__ == "__main__":
    sys.exit(main())
