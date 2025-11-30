"""
File: 20_save_load_models.py
This file demonstrates saving and loading models in PyTorch.
"""

import torch
import torch.nn as nn
import os

print("=" * 60)
print("SAVING AND LOADING MODELS")
print("=" * 60)

# Create a model
model = nn.Sequential(
    nn.Linear(10, 50),
    nn.ReLU(),
    nn.Linear(50, 1)
)

# Create dummy optimizer and some training state
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
epoch = 10
loss = 0.5

print("Original model:")
print(model)
print(f"First layer weight (first 5 values): {model[0].weight.data[0, :5]}\n")

# Method 1: Save entire model
print("=" * 60)
print("METHOD 1: SAVE ENTIRE MODEL")
print("=" * 60)

torch.save(model, 'full_model.pth')
print("Model saved as 'full_model.pth'")

# Load entire model
loaded_model = torch.load('full_model.pth')
loaded_model.eval()
print("Model loaded")
print(f"First layer weight (first 5 values): {loaded_model[0].weight.data[0, :5]}\n")

# Method 2: Save state_dict (recommended)
print("=" * 60)
print("METHOD 2: SAVE STATE_DICT (RECOMMENDED)")
print("=" * 60)

# Save state_dict
torch.save(model.state_dict(), 'model_weights.pth')
print("Model state_dict saved as 'model_weights.pth'")

# Load state_dict (need to recreate model architecture first)
loaded_model2 = nn.Sequential(
    nn.Linear(10, 50),
    nn.ReLU(),
    nn.Linear(50, 1)
)
loaded_model2.load_state_dict(torch.load('model_weights.pth'))
loaded_model2.eval()

print("Model state_dict loaded")
print(f"First layer weight (first 5 values): {loaded_model2[0].weight.data[0, :5]}\n")

# Method 3: Save checkpoint (model + optimizer + epoch + loss)
print("=" * 60)
print("METHOD 3: SAVE CHECKPOINT")
print("=" * 60)

checkpoint = {
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': loss,
}

torch.save(checkpoint, 'checkpoint.pth')
print("Checkpoint saved as 'checkpoint.pth'")

# Load checkpoint
checkpoint_loaded = torch.load('checkpoint.pth')
loaded_model3 = nn.Sequential(
    nn.Linear(10, 50),
    nn.ReLU(),
    nn.Linear(50, 1)
)
loaded_model3.load_state_dict(checkpoint_loaded['model_state_dict'])

optimizer_loaded = torch.optim.Adam(loaded_model3.parameters(), lr=0.001)
optimizer_loaded.load_state_dict(checkpoint_loaded['optimizer_state_dict'])

epoch_loaded = checkpoint_loaded['epoch']
loss_loaded = checkpoint_loaded['loss']

print("Checkpoint loaded:")
print(f"Epoch: {epoch_loaded}")
print(f"Loss: {loss_loaded}")
print(f"Model loaded: True")
print(f"Optimizer loaded: True\n")

# Clean up
if os.path.exists('full_model.pth'):
    os.remove('full_model.pth')
if os.path.exists('model_weights.pth'):
    os.remove('model_weights.pth')
if os.path.exists('checkpoint.pth'):
    os.remove('checkpoint.pth')

print("Temporary files cleaned up")
