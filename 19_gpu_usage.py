"""
File: 19_gpu_usage.py
This file demonstrates GPU usage in PyTorch.
"""

import torch
import torch.nn as nn

print("=" * 60)
print("GPU AVAILABILITY")
print("=" * 60)

# Check if CUDA is available
cuda_available = torch.cuda.is_available()
print(f"CUDA available: {cuda_available}")

if cuda_available:
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    print(f"Current GPU: {torch.cuda.current_device()}")
    print(f"GPU name: {torch.cuda.get_device_name(0)}\n")
else:
    print("CUDA not available. Using CPU.\n")

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}\n")

print("=" * 60)
print("CREATING TENSORS ON GPU")
print("=" * 60)

# Method 1: Create directly on GPU
if cuda_available:
    x_gpu = torch.randn(3, 4, device='cuda')
    print(f"Tensor created on GPU: {x_gpu.device}")
    print(f"Tensor shape: {x_gpu.shape}\n")
else:
    print("GPU not available, skipping GPU tensor creation\n")

# Method 2: Create on CPU and move to GPU
x_cpu = torch.randn(3, 4)
print(f"Tensor on CPU: {x_cpu.device}")

if cuda_available:
    x_moved = x_cpu.to('cuda')
    print(f"Tensor moved to GPU: {x_moved.device}\n")
else:
    print("GPU not available\n")

# Method 3: Using device object
x_device = torch.randn(3, 4, device=device)
print(f"Tensor on device: {x_device.device}\n")

print("=" * 60)
print("MOVING MODELS TO GPU")
print("=" * 60)

# Create a simple model
model = nn.Sequential(
    nn.Linear(10, 50),
    nn.ReLU(),
    nn.Linear(50, 1)
)

print(f"Model on CPU: {next(model.parameters()).device}")

# Move model to GPU
if cuda_available:
    model = model.to('cuda')
    print(f"Model moved to GPU: {next(model.parameters()).device}\n")
else:
    print("GPU not available, model stays on CPU\n")

print("=" * 60)
print("TRAINING ON GPU")
print("=" * 60)

# Complete training example
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}\n")

model = nn.Sequential(
    nn.Linear(10, 20),
    nn.ReLU(),
    nn.Linear(20, 1)
).to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Generate data
x = torch.randn(32, 10).to(device)
y = torch.randn(32, 1).to(device)

print("Training step:")
model.train()
optimizer.zero_grad()
output = model(x)
loss = criterion(output, y)
loss.backward()
optimizer.step()

print(f"Loss: {loss.item():.4f}")
print(f"All tensors on device: {device}")

# Memory management
if cuda_available:
    print("\n" + "=" * 60)
    print("GPU MEMORY MANAGEMENT")
    print("=" * 60)
    print(f"Allocated memory: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
    print(f"Cached memory: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")
    
    # Clear cache
    torch.cuda.empty_cache()
    print("GPU cache cleared")
