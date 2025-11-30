"""
File: 17_normalization.py
This file demonstrates Batch Normalization and Layer Normalization.
"""

import torch
import torch.nn as nn

print("=" * 60)
print("BATCH NORMALIZATION")
print("=" * 60)

# BatchNorm1d (for 2D or 3D inputs)
batch_norm_1d = nn.BatchNorm1d(num_features=256)

x_1d = torch.randn(32, 256)  # (batch, features)
print(f"Input shape: {x_1d.shape}")
print(f"Input mean: {x_1d.mean():.4f}")
print(f"Input std: {x_1d.std():.4f}\n")

# Training mode
batch_norm_1d.train()
out_train = batch_norm_1d(x_1d)
print("Training mode:")
print(f"Output mean: {out_train.mean():.4f}")
print(f"Output std: {out_train.std():.4f}\n")

# Evaluation mode (uses running statistics)
batch_norm_1d.eval()
out_eval = batch_norm_1d(x_1d)
print("Evaluation mode:")
print(f"Output mean: {out_eval.mean():.4f}")
print(f"Output std: {out_eval.std():.4f}\n")

# BatchNorm2d (for images)
batch_norm_2d = nn.BatchNorm2d(num_features=64)
x_2d = torch.randn(32, 64, 28, 28)  # (batch, channels, height, width)
out_2d = batch_norm_2d(x_2d)
print(f"BatchNorm2d input shape: {x_2d.shape}")
print(f"BatchNorm2d output shape: {out_2d.shape}\n")

print("=" * 60)
print("LAYER NORMALIZATION")
print("=" * 60)

# LayerNorm
layer_norm = nn.LayerNorm(normalized_shape=256)

x_ln = torch.randn(32, 256)
print(f"Input shape: {x_ln.shape}")
print(f"Input mean: {x_ln.mean():.4f}")
print(f"Input std: {x_ln.std():.4f}\n")

out_ln = layer_norm(x_ln)
print("After LayerNorm:")
print(f"Output mean: {out_ln.mean():.4f}")
print(f"Output std: {out_ln.std():.4f}\n")

# LayerNorm for 2D (e.g., sequences)
layer_norm_2d = nn.LayerNorm(normalized_shape=(10, 20))  # Normalize over last 2 dims
x_ln_2d = torch.randn(32, 10, 20)
out_ln_2d = layer_norm_2d(x_ln_2d)
print(f"LayerNorm2d input shape: {x_ln_2d.shape}")
print(f"LayerNorm2d output shape: {out_ln_2d.shape}\n")

# Model with BatchNorm
print("=" * 60)
print("MODEL WITH BATCH NORMALIZATION")
print("=" * 60)

class ModelWithBatchNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.fc3 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.fc3(x)
        return x

model_bn = ModelWithBatchNorm()
x = torch.randn(32, 784)
out = model_bn(x)

print(f"Input shape: {x.shape}")
print(f"Output shape: {out.shape}")
print(f"\nModel:\n{model_bn}\n")

# Model with LayerNorm
print("=" * 60)
print("MODEL WITH LAYER NORMALIZATION")
print("=" * 60)

class ModelWithLayerNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.ln1 = nn.LayerNorm(256)
        self.fc2 = nn.Linear(256, 128)
        self.ln2 = nn.LayerNorm(128)
        self.fc3 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.ln1(self.fc1(x)))
        x = self.relu(self.ln2(self.fc2(x)))
        x = self.fc3(x)
        return x

model_ln = ModelWithLayerNorm()
x = torch.randn(32, 784)
out = model_ln(x)

print(f"Input shape: {x.shape}")
print(f"Output shape: {out.shape}")
print(f"\nModel:\n{model_ln}")
