"""
File: 14_convolutional_layers.py
This file demonstrates convolutional layers in PyTorch.
"""

import torch
import torch.nn as nn

print("=" * 60)
print("CONVOLUTIONAL LAYERS")
print("=" * 60)

# 1D Convolution (for sequences, time series)
print("1D CONVOLUTION")
conv1d = nn.Conv1d(
    in_channels=2,      # Input channels (e.g., 2 features per time step)
    out_channels=32,    # Number of filters
    kernel_size=5,      # Filter size (covers 5 time steps)
    stride=2,           # Move filter by 2 steps
    padding=2           # Zero-padding
)

x_1d = torch.randn(16, 2, 100)  # (batch, channels, sequence_length)
out_1d = conv1d(x_1d)

print(f"Input shape: {x_1d.shape}")
print(f"Output shape: {out_1d.shape}")
print(f"Conv1d layer: {conv1d}\n")

# 2D Convolution (for images)
print("=" * 60)
print("2D CONVOLUTION")
print("=" * 60)

conv2d = nn.Conv2d(
    in_channels=3,      # RGB channels
    out_channels=64,    # Number of filters
    kernel_size=3,      # 3x3 filter
    stride=1,           # Move filter by 1 pixel
    padding=1           # Zero-padding to preserve size
)

x_2d = torch.randn(32, 3, 28, 28)  # (batch, channels, height, width)
out_2d = conv2d(x_2d)

print(f"Input shape: {x_2d.shape}")
print(f"Output shape: {out_2d.shape}")
print(f"Conv2d layer: {conv2d}\n")

# 3D Convolution (for videos, volumetric data)
print("=" * 60)
print("3D CONVOLUTION")
print("=" * 60)

conv3d = nn.Conv3d(
    in_channels=1,      # Input channels
    out_channels=16,     # Number of filters
    kernel_size=3,      # 3x3x3 filter
    stride=1,
    padding=1
)

x_3d = torch.randn(8, 1, 10, 10, 10)  # (batch, channels, depth, height, width)
out_3d = conv3d(x_3d)

print(f"Input shape: {x_3d.shape}")
print(f"Output shape: {out_3d.shape}")
print(f"Conv3d layer: {conv3d}\n")

# Pooling layers
print("=" * 60)
print("POOLING LAYERS")
print("=" * 60)

# Max Pooling
maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
x_pool = torch.randn(1, 1, 4, 4)
out_pool = maxpool(x_pool)

print(f"Input shape: {x_pool.shape}")
print(f"Output shape after MaxPool2d(2,2): {out_pool.shape}")

# Average Pooling
avgpool = nn.AvgPool2d(kernel_size=2, stride=2)
out_avg = avgpool(x_pool)
print(f"Output shape after AvgPool2d(2,2): {out_avg.shape}\n")

# Complete CNN example
print("=" * 60)
print("COMPLETE CNN EXAMPLE")
print("=" * 60)

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # x: (batch, 3, 32, 32)
        x = self.pool(self.relu(self.conv1(x)))  # (batch, 32, 16, 16)
        x = self.pool(self.relu(self.conv2(x)))  # (batch, 64, 8, 8)
        x = x.view(-1, 64 * 8 * 8)  # Flatten
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

cnn = SimpleCNN()
x = torch.randn(16, 3, 32, 32)
out = cnn(x)

print(f"Input shape: {x.shape}")
print(f"Output shape: {out.shape}")
print(f"\nCNN Model:\n{cnn}")
