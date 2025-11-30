"""
File: 6_neural_networks.py
This file demonstrates creating neural networks in PyTorch.
"""

import torch
import torch.nn as nn

print("=" * 60)
print("CREATING NEURAL NETWORKS")
print("=" * 60)

# Basic neural network
class SimpleNeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNeuralNet, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x

# Create model instance
model = SimpleNeuralNet(input_size=10, hidden_size=20, output_size=5)
print("Model architecture:")
print(model)
print()

# Test forward pass
x = torch.randn(32, 10)  # Batch of 32 samples
output = model(x)
print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}\n")

# Access model parameters
print("=" * 60)
print("MODEL PARAMETERS")
print("=" * 60)
print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}\n")

# Print layer parameters
for name, param in model.named_parameters():
    print(f"{name}: {param.shape}")
