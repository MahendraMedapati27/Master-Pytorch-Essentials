"""
File: 7_linear_layers.py
This file demonstrates linear (fully connected) layers.
"""

import torch
import torch.nn as nn

print("=" * 60)
print("LINEAR LAYERS")
print("=" * 60)

# Create a linear layer
# Linear(in_features, out_features, bias=True)
linear = nn.Linear(in_features=10, out_features=5)
print(f"Linear layer: {linear}")
print(f"Weight shape: {linear.weight.shape}")
print(f"Bias shape: {linear.bias.shape}\n")

# Forward pass
x = torch.randn(32, 10)  # Batch of 32 samples, each with 10 features
print(f"Input shape: {x.shape}")

output = linear(x)
print(f"Output shape: {output.shape}\n")

# Multiple linear layers
print("=" * 60)
print("MULTIPLE LINEAR LAYERS")
print("=" * 60)

class MultiLayerNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(784, 256)
        self.layer2 = nn.Linear(256, 128)
        self.layer3 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.layer1(x)
        x = torch.relu(x)
        x = self.layer2(x)
        x = torch.relu(x)
        x = self.layer3(x)
        return x

model = MultiLayerNetwork()
x = torch.randn(64, 784)  # Batch of 64 images (flattened 28x28)
output = model(x)

print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")
print(f"\nModel:\n{model}")
