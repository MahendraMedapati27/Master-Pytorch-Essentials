"""
File: 5_autograd.py
This file demonstrates PyTorch's automatic differentiation (autograd).

Autograd is PyTorch's automatic differentiation engine that computes gradients
automatically. This is the foundation of training neural networks.
"""

import torch
import torch.nn as nn

print("=" * 60)
print("AUTOGRAD - AUTOMATIC DIFFERENTIATION")
print("=" * 60)

# Basic autograd example
print("Example 1: Basic Autograd")
x = torch.tensor(2.0, requires_grad=True)
print(f"Input x: {x}")
print(f"Requires grad: {x.requires_grad}")
print(f"Is leaf: {x.is_leaf}\n")

# Define a function: y = x^2 + 2x + 2
y = x**2 + 2*x + 2
print(f"Function: y = x^2 + 2x + 2")
print(f"Output y: {y}")
print(f"y.requires_grad: {y.requires_grad}")
print(f"y.grad_fn: {y.grad_fn}")
print(f"y.is_leaf: {y.is_leaf}\n")

# Compute gradient
y.backward()
print(f"After backward(), x.grad: {x.grad}")
print(f"Expected: dy/dx = 2x + 2 = 2(2) + 2 = 6")
print(f"✓ Gradient computation successful!\n")

# Multiple variables
print("=" * 60)
print("Example 2: Multiple Variables")
print("=" * 60)
x1 = torch.tensor(1.0, requires_grad=True)
x2 = torch.tensor(2.0, requires_grad=True)

# Function: z = x1^2 + x2^2
z = x1**2 + x2**2
print(f"Function: z = x1^2 + x2^2")
print(f"z: {z}\n")

# Compute gradients
z.backward()
print(f"dz/dx1 = {x1.grad}")
print(f"dz/dx2 = {x2.grad}\n")

# Vector gradients
print("=" * 60)
print("Example 3: Vector Gradients")
print("=" * 60)
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x.sum()
print(f"Input x: {x}")
print(f"Sum y: {y}\n")

y.backward()
print(f"Gradients: {x.grad}\n")

# torch.no_grad() context manager
print("=" * 60)
print("Example 4: torch.no_grad()")
print("=" * 60)
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)

# With gradient tracking
y = x * 2
print(f"With grad tracking - y.requires_grad: {y.requires_grad}")

# Without gradient tracking
with torch.no_grad():
    z = x * 2
    print(f"Without grad tracking - z.requires_grad: {z.requires_grad}\n")

# Detach
print("=" * 60)
print("Example 5: Detaching from Computational Graph")
print("=" * 60)
x = torch.tensor(2.0, requires_grad=True)
y = x**2
y_detached = y.detach()

print(f"y.requires_grad: {y.requires_grad}")
print(f"y_detached.requires_grad: {y_detached.requires_grad}\n")

# Gradient accumulation
print("=" * 60)
print("Example 6: Gradient Accumulation")
print("=" * 60)
x = torch.tensor(2.0, requires_grad=True)

# First backward pass
y1 = x**2
y1.backward()
print(f"After first backward: x.grad = {x.grad}")

# Second backward pass (accumulates)
y2 = x**3
y2.backward()
print(f"After second backward (accumulated): x.grad = {x.grad}")

# Reset gradients
x.grad.zero_()
print(f"After zero_grad(): x.grad = {x.grad}\n")

# Higher-order derivatives
print("=" * 60)
print("Example 7: Higher-Order Derivatives")
print("=" * 60)
x = torch.tensor(2.0, requires_grad=True)
y = x**3 + 2*x**2 + x

# First derivative
y.backward(create_graph=True)  # create_graph=True allows higher-order derivatives
first_deriv = x.grad.clone()
print(f"First derivative (dy/dx): {first_deriv.item():.4f}")

# Second derivative
x.grad.zero_()
first_deriv.backward()
second_deriv = x.grad
print(f"Second derivative (d²y/dx²): {second_deriv.item():.4f}\n")

# Gradient with respect to non-scalar outputs
print("=" * 60)
print("Example 8: Gradients for Non-Scalar Outputs")
print("=" * 60)
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2

# For non-scalar outputs, need to provide gradient weights
grad_output = torch.tensor([1.0, 1.0, 1.0])  # Weight for each output
y.backward(grad_output)
print(f"Input x: {x}")
print(f"Output y: {y}")
print(f"Gradients: {x.grad}")
print(f"Expected: [2*1, 2*2, 2*3] = [2, 4, 6]\n")

# Retain gradients for intermediate values
print("=" * 60)
print("Example 9: Retaining Gradients")
print("=" * 60)
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2
z = y ** 2

# Retain gradient for y
y.retain_grad()

z.backward()
print(f"dz/dx: {x.grad.item():.4f}")
print(f"dz/dy: {y.grad.item():.4f}")
print(f"Note: y.grad is retained for inspection\n")

# Computational graph visualization concept
print("=" * 60)
print("Example 10: Understanding the Computational Graph")
print("=" * 60)
x = torch.tensor(2.0, requires_grad=True)
a = x * 2
b = a ** 2
c = b + 1
y = c * 3

print("Computational graph structure:")
print(f"  x (leaf, requires_grad=True)")
print(f"  → a = x * 2 (grad_fn: MulBackward)")
print(f"  → b = a² (grad_fn: PowBackward)")
print(f"  → c = b + 1 (grad_fn: AddBackward)")
print(f"  → y = c * 3 (grad_fn: MulBackward)")

y.backward()
print(f"\nFinal gradient dy/dx: {x.grad.item():.4f}")
print(f"Manual calculation: d/dx(3*((2x)² + 1)) = 24x = {24*2}\n")

# Common pitfalls
print("=" * 60)
print("COMMON AUTOGRAD PITFALLS")
print("=" * 60)
print("1. Forgetting requires_grad=True:")
x1 = torch.tensor(2.0)  # requires_grad=False by default
y1 = x1 ** 2
try:
    y1.backward()
except RuntimeError as e:
    print(f"   Error: {e}")

print("\n2. In-place operations break gradients:")
x2 = torch.tensor(2.0, requires_grad=True)
# x2 += 1  # This would break the graph!
x2 = x2 + 1  # Correct way
y2 = x2 ** 2
y2.backward()
print(f"   Correct approach works: x.grad = {x2.grad}\n")

print("3. Calling backward() multiple times without zero_grad:")
x3 = torch.tensor(2.0, requires_grad=True)
y3 = x3 ** 2
y3.backward()
print(f"   First backward: x.grad = {x3.grad}")
# Need to zero gradients before second backward
x3.grad.zero_()
y3 = x3 ** 3
y3.backward()
print(f"   Second backward (after zero_grad): x.grad = {x3.grad}\n")

print("=" * 60)
print("BEST PRACTICES")
print("=" * 60)
print("✓ Always use zero_grad() before backward() in training loops")
print("✓ Use torch.no_grad() during inference to save memory")
print("✓ Use .detach() to remove tensors from computation graph")
print("✓ Avoid in-place operations on tensors with requires_grad=True")
print("✓ Use create_graph=True for higher-order derivatives")
print("✓ Clear gradients with .zero_() or optimizer.zero_grad()")
