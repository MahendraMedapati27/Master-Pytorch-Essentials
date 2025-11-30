"""
File: 11_training_loop.py
This file demonstrates a complete, production-ready training loop in PyTorch.

Includes:
- Model definition
- Data preparation
- Training loop with validation
- Learning rate scheduling
- Model checkpointing
- Early stopping
- Metrics tracking
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import defaultdict

print("=" * 60)
print("COMPLETE TRAINING LOOP - PRODUCTION READY")
print("=" * 60)

# Enhanced model with dropout and batch normalization
class EnhancedModel(nn.Module):
    def __init__(self, input_size=10, hidden_size=20, output_size=1, dropout=0.2):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.bn2 = nn.BatchNorm1d(hidden_size // 2)
        self.dropout2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(hidden_size // 2, output_size)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        return x

# Initialize model, loss, and optimizer
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}\n")

model = EnhancedModel(input_size=10, hidden_size=20, output_size=1).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

# Learning rate scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=10, verbose=True
)

# Generate dummy training data
np.random.seed(42)
torch.manual_seed(42)

# Create synthetic dataset: y = sum of first 5 features + noise
train_data = torch.randn(1000, 10)
train_targets = train_data[:, :5].sum(dim=1, keepdim=True) + 0.1 * torch.randn(1000, 1)

test_data = torch.randn(200, 10)
test_targets = test_data[:, :5].sum(dim=1, keepdim=True) + 0.1 * torch.randn(200, 1)

# Move to device
train_data = train_data.to(device)
train_targets = train_targets.to(device)
test_data = test_data.to(device)
test_targets = test_targets.to(device)

print(f"Training samples: {train_data.shape[0]}")
print(f"Test samples: {test_data.shape[0]}")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}\n")

# Training configuration
num_epochs = 100
best_test_loss = float('inf')
patience = 20
patience_counter = 0
history = defaultdict(list)

print("=" * 60)
print("TRAINING WITH VALIDATION AND EARLY STOPPING")
print("=" * 60)

for epoch in range(num_epochs):
    # ========== TRAINING PHASE ==========
    model.train()
    optimizer.zero_grad()
    
    # Forward pass
    train_outputs = model(train_data)
    train_loss = criterion(train_outputs, train_targets)
    
    # Backward pass
    train_loss.backward()
    
    # Gradient clipping (prevents exploding gradients)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    optimizer.step()
    
    # ========== VALIDATION PHASE ==========
    model.eval()
    with torch.no_grad():
        test_outputs = model(test_data)
        test_loss = criterion(test_outputs, test_targets)
    
    # Learning rate scheduling
    scheduler.step(test_loss)
    
    # Track history
    history['train_loss'].append(train_loss.item())
    history['test_loss'].append(test_loss.item())
    history['lr'].append(optimizer.param_groups[0]['lr'])
    
    # Print progress
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f'Epoch [{epoch+1:3d}/{num_epochs}], '
              f'Train Loss: {train_loss.item():.6f}, '
              f'Test Loss: {test_loss.item():.6f}, '
              f'LR: {optimizer.param_groups[0]["lr"]:.6f}')
    
    # Early stopping
    if test_loss.item() < best_test_loss:
        best_test_loss = test_loss.item()
        patience_counter = 0
        
        # Save best model
        best_model_state = model.state_dict().copy()
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            print(f"Best test loss: {best_test_loss:.6f}")
            # Load best model
            model.load_state_dict(best_model_state)
            break

print("\nTraining completed!")

# Final evaluation
model.eval()
with torch.no_grad():
    train_pred = model(train_data)
    test_pred = model(test_data)
    train_loss = criterion(train_pred, train_targets)
    test_loss = criterion(test_pred, test_targets)
    
    # Calculate additional metrics
    train_mae = nn.L1Loss()(train_pred, train_targets)
    test_mae = nn.L1Loss()(test_pred, test_targets)
    
    # R-squared (coefficient of determination)
    train_ss_res = ((train_targets - train_pred) ** 2).sum()
    train_ss_tot = ((train_targets - train_targets.mean()) ** 2).sum()
    train_r2 = 1 - (train_ss_res / train_ss_tot)
    
    test_ss_res = ((test_targets - test_pred) ** 2).sum()
    test_ss_tot = ((test_targets - test_targets.mean()) ** 2).sum()
    test_r2 = 1 - (test_ss_res / test_ss_tot)

print("\n" + "=" * 60)
print("FINAL METRICS")
print("=" * 60)
print(f"Train Loss (MSE): {train_loss.item():.6f}")
print(f"Test Loss (MSE):  {test_loss.item():.6f}")
print(f"Train MAE:         {train_mae.item():.6f}")
print(f"Test MAE:          {test_mae.item():.6f}")
print(f"Train R²:         {train_r2.item():.6f}")
print(f"Test R²:           {test_r2.item():.6f}")

# Model checkpointing example
print("\n" + "=" * 60)
print("MODEL CHECKPOINTING")
print("=" * 60)
checkpoint = {
    'epoch': epoch + 1,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'train_loss': train_loss.item(),
    'test_loss': test_loss.item(),
    'history': dict(history)
}
print("Checkpoint dictionary created (ready to save with torch.save)")

print("\n" + "=" * 60)
print("TRAINING BEST PRACTICES USED")
print("=" * 60)
print("✓ Batch normalization for stable training")
print("✓ Dropout for regularization")
print("✓ Learning rate scheduling")
print("✓ Gradient clipping")
print("✓ Early stopping")
print("✓ Model checkpointing")
print("✓ Comprehensive metrics tracking")
print("✓ Proper train/eval mode switching")
print("✓ GPU support with device management")
