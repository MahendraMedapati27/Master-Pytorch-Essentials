"""
File: 16_dropout.py
This file demonstrates dropout regularization in PyTorch.
"""

import torch
import torch.nn as nn

print("=" * 60)
print("DROPOUT REGULARIZATION")
print("=" * 60)

# Create dropout layer
dropout = nn.Dropout(p=0.2)  # Drop 20% of neurons

x = torch.randn(32, 100)
print(f"Input shape: {x.shape}")
print(f"Input mean: {x.mean():.4f}")
print(f"Input std: {x.std():.4f}\n")

# Apply dropout (only active in training mode)
dropout.train()  # Set to training mode
x_dropped = dropout(x)

print("In training mode:")
print(f"Output mean: {x_dropped.mean():.4f}")
print(f"Output std: {x_dropped.std():.4f}")
print(f"Number of zeros: {(x_dropped == 0).sum().item()}\n")

# In evaluation mode, dropout is disabled
dropout.eval()
x_eval = dropout(x)

print("In evaluation mode:")
print(f"Output mean: {x_eval.mean():.4f}")
print(f"Output std: {x_eval.std():.4f}")
print(f"Number of zeros: {(x_eval == 0).sum().item()}\n")

# Usage in a neural network
print("=" * 60)
print("DROPOUT IN NEURAL NETWORK")
print("=" * 60)

class NetworkWithDropout(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.dropout1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout1(x)
        x = self.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x

model = NetworkWithDropout()
x = torch.randn(32, 784)

# Training mode
model.train()
out_train = model(x)
print(f"Training mode output shape: {out_train.shape}")

# Evaluation mode
model.eval()
out_eval = model(x)
print(f"Evaluation mode output shape: {out_eval.shape}")

print(f"\nModel:\n{model}")
