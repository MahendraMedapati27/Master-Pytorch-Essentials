"""
File: 10_optimizers.py
This file demonstrates optimizers in PyTorch.
"""

import torch
import torch.nn as nn
import torch.optim as optim

print("=" * 60)
print("OPTIMIZERS IN PYTORCH")
print("=" * 60)

# Create a simple model
model = nn.Sequential(
    nn.Linear(10, 20),
    nn.ReLU(),
    nn.Linear(20, 1)
)

# Different optimizers
print("1. Stochastic Gradient Descent (SGD)")
optimizer_sgd = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
print(f"SGD with lr=0.01, momentum=0.9\n")

print("2. Adam Optimizer")
optimizer_adam = optim.Adam(model.parameters(), lr=0.001)
print(f"Adam with lr=0.001\n")

print("3. RMSprop Optimizer")
optimizer_rmsprop = optim.RMSprop(model.parameters(), lr=0.001)
print(f"RMSprop with lr=0.001\n")

print("4. Adadelta Optimizer")
optimizer_adadelta = optim.Adadelta(model.parameters(), lr=1.0)
print(f"Adadelta with lr=1.0\n")

print("5. Adagrad Optimizer")
optimizer_adagrad = optim.Adagrad(model.parameters(), lr=0.01)
print(f"Adagrad with lr=0.01\n")

print("6. AdamW Optimizer")
optimizer_adamw = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
print(f"AdamW with lr=0.001, weight_decay=0.01\n")

# Learning rate schedulers
print("=" * 60)
print("LEARNING RATE SCHEDULERS")
print("=" * 60)

optimizer = optim.Adam(model.parameters(), lr=0.001)

# StepLR: Decay by gamma every step_size epochs
scheduler_step = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
print("StepLR: lr *= gamma every step_size epochs")

# ExponentialLR: Decay by gamma every epoch
scheduler_exp = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
print("ExponentialLR: lr *= gamma every epoch")

# CosineAnnealingLR: Cosine annealing schedule
scheduler_cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
print("CosineAnnealingLR: Cosine annealing schedule")

# ReduceLROnPlateau: Reduce when metric stops improving
scheduler_plateau = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
print("ReduceLROnPlateau: Reduce when metric stops improving\n")

# Example training step
print("=" * 60)
print("OPTIMIZER USAGE IN TRAINING")
print("=" * 60)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Dummy data
x = torch.randn(32, 10)
y = torch.randn(32, 1)

# Training step
optimizer.zero_grad()  # Clear gradients
output = model(x)
loss = criterion(output, y)
loss.backward()  # Compute gradients
optimizer.step()  # Update parameters

print(f"Loss after one step: {loss.item():.4f}")
print(f"Learning rate: {optimizer.param_groups[0]['lr']}")
