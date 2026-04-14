"""
Quick GPU Test for Federated Learning
Verifies that PyTorch can use GPU and tests basic operations
"""

import torch
import sys

print("=" * 60)
print("GPU Availability Test")
print("=" * 60)

# Check CUDA (NVIDIA GPU)
cuda_available = torch.cuda.is_available()
print(f"\nCUDA Available: {cuda_available}")

if cuda_available:
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        props = torch.cuda.get_device_properties(i)
        print(f"    Memory: {props.total_memory / 1024**3:.1f} GB")
else:
    print("  No CUDA GPU detected")

# Check MPS (Apple Silicon)
mps_available = torch.backends.mps.is_available()
print(f"\nMPS (Apple Silicon) Available: {mps_available}")

# Determine device
if cuda_available:
    device = "cuda"
elif mps_available:
    device = "mps"
else:
    device = "cpu"

print(f"\nSelected Device: {device}")

# Test tensor operations
print("\n" + "=" * 60)
print("Testing Tensor Operations on Device")
print("=" * 60)

try:
    # Create tensors on device
    print(f"\nCreating tensors on {device}...")
    x = torch.randn(1000, 1000).to(device)
    y = torch.randn(1000, 1000).to(device)

    # Matrix multiplication
    print("Performing matrix multiplication...")
    z = torch.matmul(x, y)

    print(f"✓ Tensor operations successful on {device}")
    print(f"  Result tensor shape: {z.shape}")
    print(f"  Result tensor device: {z.device}")

except Exception as e:
    print(f"✗ Error: {e}")
    sys.exit(1)

# Test model on device
print("\n" + "=" * 60)
print("Testing Model on Device")
print("=" * 60)

try:
    from models.model import create_model

    print(f"\nCreating CNN model...")
    model = create_model("CNN", num_classes=10, input_channels=1)

    print(f"Moving model to {device}...")
    model = model.to(device)

    print("Creating dummy input...")
    dummy_input = torch.randn(4, 1, 28, 28).to(device)

    print("Running forward pass...")
    output = model(dummy_input)

    print(f"✓ Model operations successful on {device}")
    print(f"  Input shape: {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Output device: {output.device}")

except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("All Tests Passed!")
print("=" * 60)
print(f"\nYour system is ready to run federated learning on {device.upper()}")

# Estimate memory usage
if device == "cuda":
    print("\nGPU Memory Info:")
    print(f"  Allocated: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")
    print(f"  Cached: {torch.cuda.memory_reserved() / 1024**2:.1f} MB")
    print(f"  Free: {(torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_reserved()) / 1024**2:.1f} MB")

print("\n" + "=" * 60)
