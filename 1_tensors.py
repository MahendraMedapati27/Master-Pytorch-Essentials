"""
File: 1_tensors.py
This file demonstrates fundamental tensor operations in PyTorch.

Tensors are the core data structure in PyTorch - multi-dimensional arrays
that can run on CPUs or GPUs and support automatic differentiation.
"""

import torch
import numpy as np

print("=" * 60)
print("1. CREATING TENSORS")
print("=" * 60)

# Method 1: Create tensor from a Python list
x = torch.tensor([1, 2, 3])
print(f"Tensor from list: {x}")
print(f"Tensor dtype: {x.dtype}")
print(f"Tensor shape: {x.shape}")
print(f"Tensor device: {x.device}\n")

# Method 2: Create tensor from NumPy array
np_array = np.array([4, 5, 6])
x_from_numpy = torch.from_numpy(np_array)
print(f"Tensor from NumPy: {x_from_numpy}")
print(f"Note: Changes to NumPy array affect tensor (shared memory)\n")

# Method 3: Create uninitialized tensor (contains garbage values)
# Useful when you'll fill it immediately - faster than zeros/ones
x_uninit = torch.empty(3, 2)
print(f"Uninitialized tensor (3x2):\n{x_uninit}\n")

# Method 4: Create tensor with zeros
x_zeros = torch.zeros(3, 2)
print(f"Zeros tensor (3x2):\n{x_zeros}\n")

# Method 5: Create tensor with ones
x_ones = torch.ones(3, 2)
print(f"Ones tensor (3x2):\n{x_ones}\n")

# Method 6: Create tensor with random values (uniform distribution [0, 1))
x_rand = torch.rand(2, 2)
print(f"Random tensor (uniform, 2x2):\n{x_rand}\n")

# Method 7: Create tensor with random values (normal distribution, mean=0, std=1)
x_randn = torch.randn(2, 2)
print(f"Random tensor (normal, 2x2):\n{x_randn}\n")

# Method 8: Create tensor with specific mean and std
x_normal = torch.normal(mean=5.0, std=2.0, size=(2, 2))
print(f"Normal tensor (mean=5, std=2, 2x2):\n{x_normal}\n")

# Method 9: Create tensor with arange (evenly spaced values)
x_arange = torch.arange(0, 10, 2)
print(f"Arange tensor (0 to 10, step 2): {x_arange}\n")

# Method 10: Create tensor with linspace (evenly spaced values in range)
x_linspace = torch.linspace(0, 1, 5)
print(f"Linspace tensor (0 to 1, 5 points): {x_linspace}\n")

# Method 11: Create tensor with eye (identity matrix)
x_eye = torch.eye(3)
print(f"Identity matrix (3x3):\n{x_eye}\n")

# Method 12: Create tensor with full (fill with specific value)
x_full = torch.full((2, 3), 7.0)
print(f"Full tensor (2x3, filled with 7.0):\n{x_full}\n")

print("=" * 60)
print("2. TENSOR PROPERTIES")
print("=" * 60)

# Check tensor properties
tensor = torch.randn(3, 4)
print(f"Tensor shape: {tensor.shape}")
print(f"Tensor size: {tensor.size()}")  # Same as shape
print(f"Tensor dtype: {tensor.dtype}")
print(f"Tensor device: {tensor.device}")
print(f"Number of elements: {tensor.numel()}")
print(f"Tensor requires grad: {tensor.requires_grad}")
print(f"Tensor is leaf: {tensor.is_leaf}")  # True if created directly
print(f"Tensor is contiguous: {tensor.is_contiguous()}\n")

# Get tensor statistics
print("Tensor statistics:")
print(f"  Mean: {tensor.mean().item():.4f}")
print(f"  Std: {tensor.std().item():.4f}")
print(f"  Min: {tensor.min().item():.4f}")
print(f"  Max: {tensor.max().item():.4f}\n")

print("=" * 60)
print("3. TENSOR DATA TYPES")
print("=" * 60)

# Different data types
x_int = torch.tensor([1, 2, 3], dtype=torch.int32)
x_float = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
x_double = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
x_long = torch.tensor([1, 2, 3], dtype=torch.int64)

print(f"Integer tensor (int32): {x_int}, dtype: {x_int.dtype}")
print(f"Float32 tensor: {x_float}, dtype: {x_float.dtype}")
print(f"Float64 tensor: {x_double}, dtype: {x_double.dtype}")
print(f"Long tensor (int64): {x_long}, dtype: {x_long.dtype}\n")

# Convert between types
x_converted = x_int.float()
print(f"Converted to float: {x_converted}, dtype: {x_converted.dtype}")

# Type conversion methods
print("\nType conversion methods:")
print(f"  .float() - Convert to float32")
print(f"  .double() - Convert to float64")
print(f"  .int() - Convert to int32")
print(f"  .long() - Convert to int64")
print(f"  .to(dtype) - Convert to specific dtype\n")

print("=" * 60)
print("4. TENSOR OPERATIONS - BASICS")
print("=" * 60)

# Basic operations
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

print(f"Tensor a: {a}")
print(f"Tensor b: {b}")
print(f"a + b: {a + b}")
print(f"a - b: {a - b}")
print(f"a * b: {a * b}")
print(f"a / b: {a / b}")
print(f"a ** 2: {a ** 2}")
print(f"torch.sqrt(a): {torch.sqrt(a)}")
print(f"torch.exp(a): {torch.exp(a)}\n")

print("=" * 60)
print("5. TENSOR INDEXING AND SLICING")
print("=" * 60)

# Create a 2D tensor
matrix = torch.randn(4, 5)
print(f"Matrix (4x5):\n{matrix}\n")

print("Indexing examples:")
print(f"  First row: {matrix[0]}")
print(f"  First column: {matrix[:, 0]}")
print(f"  Element at (2, 3): {matrix[2, 3].item():.4f}")
print(f"  First 2 rows: \n{matrix[:2]}")
print(f"  Last 2 columns: \n{matrix[:, -2:]}\n")

print("=" * 60)
print("6. TENSOR MEMORY AND PERFORMANCE TIPS")
print("=" * 60)

# Check if tensors share memory
a = torch.tensor([1, 2, 3])
b = a  # Same memory
c = a.clone()  # Different memory

print(f"a and b share memory: {a.data_ptr() == b.data_ptr()}")
print(f"a and c share memory: {a.data_ptr() == c.data_ptr()}\n")

# Performance tip: Use contiguous tensors
print("Performance tips:")
print("  - Use .contiguous() if tensor becomes non-contiguous")
print("  - Use .clone() to create independent copy")
print("  - Use .detach() to remove from computation graph")
print("  - Use in-place operations (_ suffix) carefully\n")
