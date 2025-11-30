"""
File: 9_loss_functions.py
This file demonstrates loss functions in PyTorch.
"""

import torch
import torch.nn as nn

print("=" * 60)
print("LOSS FUNCTIONS FOR REGRESSION")
print("=" * 60)

# Mean Squared Error (MSE)
mse_loss = nn.MSELoss()
pred_reg = torch.tensor([2.5, 3.0, 4.5], dtype=torch.float32)
target_reg = torch.tensor([3.0, 3.0, 5.0], dtype=torch.float32)

loss_mse = mse_loss(pred_reg, target_reg)
print(f"Predictions: {pred_reg}")
print(f"Targets: {target_reg}")
print(f"MSE Loss: {loss_mse.item():.4f}\n")

# Mean Absolute Error (L1 Loss)
l1_loss = nn.L1Loss()
loss_l1 = l1_loss(pred_reg, target_reg)
print(f"L1 Loss: {loss_l1.item():.4f}\n")

# Smooth L1 Loss
smooth_l1 = nn.SmoothL1Loss()
loss_smooth = smooth_l1(pred_reg, target_reg)
print(f"Smooth L1 Loss: {loss_smooth.item():.4f}\n")

print("=" * 60)
print("LOSS FUNCTIONS FOR CLASSIFICATION")
print("=" * 60)

# Cross Entropy Loss (multi-class)
ce_loss = nn.CrossEntropyLoss()
pred_cls = torch.tensor([[1.2, 0.3, -0.5], [0.1, 2.1, -1.0]])  # 2 samples, 3 classes
target_cls = torch.tensor([0, 1])  # Correct class indices

loss_ce = ce_loss(pred_cls, target_cls)
print(f"Predictions (logits):\n{pred_cls}")
print(f"Targets (class indices): {target_cls}")
print(f"Cross Entropy Loss: {loss_ce.item():.4f}\n")

# Binary Cross Entropy Loss
bce_loss = nn.BCELoss()
pred_binary = torch.tensor([0.7, 0.2, 0.9])  # Probabilities after sigmoid
target_binary = torch.tensor([1.0, 0.0, 1.0])  # Ground truth (0 or 1)

loss_bce = bce_loss(pred_binary, target_binary)
print(f"Predictions (probabilities): {pred_binary}")
print(f"Targets: {target_binary}")
print(f"Binary Cross Entropy Loss: {loss_bce.item():.4f}\n")

# BCE with Logits (more numerically stable)
bce_logits = nn.BCEWithLogitsLoss()
pred_logits = torch.tensor([0.8, -1.0, 2.0])  # Logits (before sigmoid)
target_binary = torch.tensor([1.0, 0.0, 1.0])

loss_bce_logits = bce_logits(pred_logits, target_binary)
print(f"Predictions (logits): {pred_logits}")
print(f"Targets: {target_binary}")
print(f"BCE with Logits Loss: {loss_bce_logits.item():.4f}\n")

# Focal Loss (for imbalanced datasets - custom implementation example)
print("=" * 60)
print("CUSTOM LOSS FUNCTION EXAMPLE")
print("=" * 60)

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

focal = FocalLoss()
loss_focal = focal(pred_cls, target_cls)
print(f"Focal Loss: {loss_focal.item():.4f}")
