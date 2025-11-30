"""
File: 8_activation_functions.py
This file demonstrates activation functions in PyTorch.
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

print("=" * 60)
print("ACTIVATION FUNCTIONS")
print("=" * 60)

# Create input tensor
x = torch.linspace(-5, 5, 100)

# ReLU
relu = nn.ReLU()
y_relu = relu(x)

print("ReLU: max(0, x)")
print(f"Input range: [{x.min():.2f}, {x.max():.2f}]")
print(f"Output range: [{y_relu.min():.2f}, {y_relu.max():.2f}]\n")

# Sigmoid
y_sigmoid = torch.sigmoid(x)
print("Sigmoid: 1 / (1 + exp(-x))")
print(f"Output range: [{y_sigmoid.min():.2f}, {y_sigmoid.max():.2f}]\n")

# Tanh
y_tanh = torch.tanh(x)
print("Tanh: (exp(x) - exp(-x)) / (exp(x) + exp(-x))")
print(f"Output range: [{y_tanh.min():.2f}, {y_tanh.max():.2f}]\n")

# Leaky ReLU
leaky_relu = nn.LeakyReLU(0.1)
y_leaky = leaky_relu(x)
print("Leaky ReLU: max(0.1x, x)")
print(f"Output range: [{y_leaky.min():.2f}, {y_leaky.max():.2f}]\n")

# GELU
gelu = nn.GELU()
y_gelu = gelu(x)
print("GELU: x * Φ(x) where Φ is CDF of standard normal")
print(f"Output range: [{y_gelu.min():.2f}, {y_gelu.max():.2f}]\n")

# ELU
elu = nn.ELU()
y_elu = elu(x)
print("ELU: x if x > 0, else α(exp(x) - 1)")
print(f"Output range: [{y_elu.min():.2f}, {y_elu.max():.2f}]\n")

# Example usage in a network
print("=" * 60)
print("USAGE IN NEURAL NETWORK")
print("=" * 60)

class NetworkWithActivations(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.fc2 = nn.Linear(20, 10)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return x

model = NetworkWithActivations()
x = torch.randn(32, 10)
output = model(x)

print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")
print(f"Output range: [{output.min():.2f}, {output.max():.2f}]")
