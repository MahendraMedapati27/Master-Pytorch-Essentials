"""
File: 12_sequential.py
This file demonstrates the Sequential container in PyTorch.
"""

import torch
import torch.nn as nn

print("=" * 60)
print("SEQUENTIAL CONTAINER")
print("=" * 60)

# Define model using Sequential
model = nn.Sequential(
    nn.Linear(10, 50),
    nn.ReLU(),
    nn.Linear(50, 20),
    nn.ReLU(),
    nn.Linear(20, 1)
)

print("Model architecture:")
print(model)
print()

# Forward pass
x = torch.randn(32, 10)
print(f"Input shape: {x.shape}")

output = model(x)
print(f"Output shape: {output.shape}\n")

# Accessing layers
print("=" * 60)
print("ACCESSING LAYERS")
print("=" * 60)
print(f"First layer: {model[0]}")
print(f"Second layer: {model[1]}")
print(f"Last layer: {model[-1]}\n")

# Sequential with named modules
print("=" * 60)
print("SEQUENTIAL WITH NAMED MODULES")
print("=" * 60)

model_named = nn.Sequential(
    nn.Sequential(
        nn.Linear(10, 25),
        nn.ReLU(),
        name='block1'
    ),
    nn.Sequential(
        nn.Linear(25, 10),
        nn.ReLU(),
        name='block2'
    ),
    nn.Linear(10, 1)
)

# Alternative: Using OrderedDict
from collections import OrderedDict

model_ordered = nn.Sequential(OrderedDict([
    ('fc1', nn.Linear(10, 50)),
    ('relu1', nn.ReLU()),
    ('fc2', nn.Linear(50, 20)),
    ('relu2', nn.ReLU()),
    ('fc3', nn.Linear(20, 1))
]))

print("Model with OrderedDict:")
print(model_ordered)
print()

# Access by name
print(f"Access fc1: {model_ordered.fc1}")
print(f"Access relu1: {model_ordered.relu1}")
