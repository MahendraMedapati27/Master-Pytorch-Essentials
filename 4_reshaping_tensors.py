"""
File: 4_reshaping_tensors.py
This file demonstrates tensor reshaping operations.
"""

import torch

print("=" * 60)
print("RESHAPING TENSORS")
print("=" * 60)

# Create a tensor
x = torch.randn(2, 3, 4)
print(f"Original tensor shape: {x.shape}")
print(f"Is contiguous: {x.is_contiguous()}\n")

# Using view (requires contiguous tensor)
print("=" * 60)
print("USING VIEW (requires contiguous tensor)")
print("=" * 60)
y = x.view(6, 4)
print(f"After view(6, 4): {y.shape}\n")

# Using reshape (works with non-contiguous tensors)
print("=" * 60)
print("USING RESHAPE (works with non-contiguous tensors)")
print("=" * 60)
x_t = x.transpose(1, 2)
print(f"After transpose, is contiguous: {x_t.is_contiguous()}")

# This would fail with view
# y_2 = x_t.view(6, 4)  # Would raise error

# This works with reshape
y_2 = x_t.reshape(6, 4)
print(f"After reshape(6, 4): {y_2.shape}\n")

# Unsqueeze and squeeze
print("=" * 60)
print("UNSQUEEZE AND SQUEEZE")
print("=" * 60)
x = torch.randn(3, 4)
print(f"Original shape: {x.shape}")

x_unsq0 = x.unsqueeze(0)
print(f"After unsqueeze(0): {x_unsq0.shape}")

x_unsq1 = x.unsqueeze(1)
print(f"After unsqueeze(1): {x_unsq1.shape}")

x_unsq2 = x.unsqueeze(2)
print(f"After unsqueeze(2): {x_unsq2.shape}\n")

# Squeeze
x = torch.randn(1, 3, 1, 4, 1)
print(f"Original shape: {x.shape}")

x_sq_all = x.squeeze()
print(f"After squeeze() (all dims): {x_sq_all.shape}")

x_sq0 = x.squeeze(0)
print(f"After squeeze(0): {x_sq0.shape}")

x_sq2 = x.squeeze(2)
print(f"After squeeze(2): {x_sq2.shape}\n")

# Flatten and unflatten
print("=" * 60)
print("FLATTEN AND UNFLATTEN")
print("=" * 60)
x = torch.randn(2, 3, 4)
print(f"Original shape: {x.shape}")

y = x.flatten()
print(f"After flatten(): {y.shape}")

y = x.flatten(start_dim=1)
print(f"After flatten(start_dim=1): {y.shape}\n")

# Unflatten
x = torch.arange(24)
print(f"Original shape: {x.shape}")

y = torch.unflatten(x, dim=0, sizes=(2, 3, 4))
print(f"After unflatten(dim=0, sizes=(2,3,4)): {y.shape}\n")

# Transpose and permute
print("=" * 60)
print("TRANSPOSE AND PERMUTE")
print("=" * 60)
x = torch.randn(2, 3, 4)
print(f"Original shape: {x.shape}")

y = x.transpose(1, 2)
print(f"After transpose(1, 2): {y.shape}")

# For 2D tensors
m = torch.randn(3, 4)
print(f"\n2D tensor shape: {m.shape}")
m_t = m.t()
print(f"After .t(): {m_t.shape}\n")

# Permute
x = torch.randn(2, 3, 4)
print(f"Original shape: {x.shape}")
y = x.permute(2, 0, 1)
print(f"After permute(2, 0, 1): {y.shape}\n")

# Expand and repeat
print("=" * 60)
print("EXPAND AND REPEAT")
print("=" * 60)
x = torch.randn(1, 3)
print(f"Original shape: {x.shape}")

y = x.expand(4, 3)
print(f"After expand(4, 3): {y.shape}")
print(f"Same memory: {y.data_ptr() == x.data_ptr()}")

y = x.repeat(4, 1)
print(f"After repeat(4, 1): {y.shape}")
print(f"Same memory: {y.data_ptr() == x.data_ptr()}\n")

# Stack and concatenate
print("=" * 60)
print("STACK AND CONCATENATE")
print("=" * 60)
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])

print(f"Tensor a: {a}, shape: {a.shape}")
print(f"Tensor b: {b}, shape: {b.shape}")

# Stack
out_stack = torch.stack([a, b], dim=0)
print(f"After stack([a, b], dim=0): {out_stack.shape}")
print(f"Stacked tensor:\n{out_stack}\n")

# Concatenate
out_cat = torch.cat([a, b], dim=0)
print(f"After cat([a, b], dim=0): {out_cat.shape}")
print(f"Concatenated tensor: {out_cat}")
