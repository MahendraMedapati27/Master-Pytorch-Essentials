"""
File: 3_broadcasting.py
This file demonstrates broadcasting in PyTorch.
"""

import torch

print("=" * 60)
print("BROADCASTING IN PYTORCH")
print("=" * 60)

# Example 1: Scalar broadcasting
print("Example 1: Scalar Broadcasting")
a = torch.tensor([1, 2, 3])
scalar = 10
result = a + scalar
print(f"Tensor a: {a}")
print(f"Scalar: {scalar}")
print(f"Result (a + scalar): {result}\n")

# Example 2: 1D tensor broadcasting
print("Example 2: 1D Tensor Broadcasting")
a = torch.tensor([1, 2, 3])
b = torch.tensor([10])
print(f"Tensor a: {a}, shape: {a.shape}")
print(f"Tensor b: {b}, shape: {b.shape}")

# Without broadcasting (manual)
b_repeated = b.repeat(3)
result_manual = a + b_repeated
print(f"Manual (b.repeat(3)): {b_repeated}")
print(f"Result manual: {result_manual}")

# With broadcasting (automatic)
result_auto = a + b
print(f"Automatic broadcasting result: {result_auto}\n")

# Example 3: 2D broadcasting
print("Example 3: 2D Broadcasting")
matrix = torch.tensor([[1, 2, 3], [4, 5, 6]])
vector = torch.tensor([10, 20, 30])

print(f"Matrix (2x3):\n{matrix}")
print(f"Vector (3,): {vector}")

result_2d = matrix + vector
print(f"Result after broadcasting:\n{result_2d}\n")

# Example 4: Complex broadcasting
print("Example 4: Complex Broadcasting")
a = torch.randn(5, 1, 4, 1)
b = torch.randn(3, 1, 1)

print(f"Tensor a shape: {a.shape}")
print(f"Tensor b shape: {b.shape}")

result_complex = a + b
print(f"Result shape after broadcasting: {result_complex.shape}\n")

# Broadcasting rules explanation
print("=" * 60)
print("BROADCASTING RULES")
print("=" * 60)
print("1. Start from the trailing dimensions")
print("2. Two dimensions are compatible if:")
print("   - They are equal, or")
print("   - One of them is 1")
print("3. Broadcasting happens automatically when shapes are compatible")
