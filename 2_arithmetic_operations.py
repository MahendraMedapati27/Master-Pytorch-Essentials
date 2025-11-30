"""
File: 2_arithmetic_operations.py
This file demonstrates arithmetic operations on tensors.
"""

import torch

print("=" * 60)
print("ARITHMETIC OPERATIONS ON TENSORS")
print("=" * 60)

# Create tensors
x = torch.tensor([3, 2, 1], dtype=torch.float32)
y = torch.tensor([1, 2, 3], dtype=torch.float32)

print(f"Tensor x: {x}")
print(f"Tensor y: {y}\n")

# Element-wise operations (create new tensors)
add_result = x + y
subtract_result = x - y
multiply_result = x * y
divide_result = x / y

print("Element-wise operations (out-of-place):")
print(f"Addition (x + y): {add_result}")
print(f"Subtraction (x - y): {subtract_result}")
print(f"Multiplication (x * y): {multiply_result}")
print(f"Division (x / y): {divide_result}\n")

# In-place operations (modify original tensor)
print("In-place operations (modify original tensor):")
x_inplace = torch.tensor([10.0, 20.0, 30.0])
print(f"Original x: {x_inplace}")

x_inplace.add_(2)
print(f"After add_(2): {x_inplace}")

x_inplace.sub_(3)
print(f"After sub_(3): {x_inplace}")

x_inplace.mul_(5)
print(f"After mul_(5): {x_inplace}")

x_inplace.div_(2)
print(f"After div_(2): {x_inplace}\n")

# Matrix operations
print("=" * 60)
print("MATRIX OPERATIONS")
print("=" * 60)

a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])

print(f"Matrix a:\n{a}\n")
print(f"Matrix b:\n{b}\n")

# Matrix multiplication
matmul_result = torch.matmul(a, b)
print(f"Matrix multiplication (a @ b):\n{matmul_result}\n")

# Alternative syntax
matmul_result2 = a @ b
print(f"Matrix multiplication (a @ b) - alternative:\n{matmul_result2}\n")

# Element-wise power
power_result = a ** 2
print(f"Element-wise power (a ** 2):\n{power_result}\n")
