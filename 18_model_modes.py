"""
File: 18_model_modes.py
This file demonstrates switching between training and evaluation modes.
"""

import torch
import torch.nn as nn

print("=" * 60)
print("MODEL MODES: TRAINING vs EVALUATION")
print("=" * 60)

# Create a model with dropout and batch norm
class ModelWithDropoutAndBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.bn = nn.BatchNorm1d(20)
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(20, 1)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.bn(self.fc1(x)))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

model = ModelWithDropoutAndBN()
x = torch.randn(32, 10)

# Training mode
print("=" * 60)
print("TRAINING MODE")
print("=" * 60)
model.train()
print(f"Model training mode: {model.training}")

out_train = model(x)
print(f"Output shape: {out_train.shape}")

# Check dropout behavior
model.train()
dropout_output_train = model.dropout(x)
zeros_count_train = (dropout_output_train == 0).sum().item()
print(f"Dropout zeros in training: {zeros_count_train}\n")

# Evaluation mode
print("=" * 60)
print("EVALUATION MODE")
print("=" * 60)
model.eval()
print(f"Model training mode: {model.training}")

# Use torch.no_grad() to disable gradient computation
with torch.no_grad():
    out_eval = model(x)
    print(f"Output shape: {out_eval.shape}")

# Check dropout behavior
model.eval()
dropout_output_eval = model.dropout(x)
zeros_count_eval = (dropout_output_eval == 0).sum().item()
print(f"Dropout zeros in evaluation: {zeros_count_eval}\n")

# BatchNorm behavior
print("=" * 60)
print("BATCH NORM BEHAVIOR")
print("=" * 60)

# Training: uses batch statistics
model.train()
for _ in range(10):
    x_batch = torch.randn(32, 10)
    _ = model(x_batch)

print("After training (batch statistics):")
print(f"BatchNorm running_mean: {model.bn.running_mean[:5]}")  # First 5 values
print(f"BatchNorm running_var: {model.bn.running_var[:5]}\n")

# Evaluation: uses running statistics
model.eval()
with torch.no_grad():
    x_test = torch.randn(32, 10)
    out_test = model(x_test)

print("In evaluation mode:")
print("BatchNorm uses running_mean and running_var (not batch statistics)")

# Complete training and evaluation example
print("\n" + "=" * 60)
print("COMPLETE TRAINING/EVALUATION EXAMPLE")
print("=" * 60)

# Training phase
model.train()
for epoch in range(3):
    x_batch = torch.randn(32, 10)
    y_batch = torch.randn(32, 1)
    
    output = model(x_batch)
    loss = nn.MSELoss()(output, y_batch)
    
    if epoch == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# Evaluation phase
model.eval()
test_losses = []
with torch.no_grad():
    for _ in range(5):
        x_test = torch.randn(32, 10)
        y_test = torch.randn(32, 1)
        output = model(x_test)
        loss = nn.MSELoss()(output, y_test)
        test_losses.append(loss.item())

print(f"Average test loss: {sum(test_losses)/len(test_losses):.4f}")
