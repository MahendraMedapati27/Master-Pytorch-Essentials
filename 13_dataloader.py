"""
File: 13_dataloader.py
This file demonstrates Dataset and DataLoader in PyTorch.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

print("=" * 60)
print("CUSTOM DATASET")
print("=" * 60)

class CustomDataset(Dataset):
    def __init__(self, data, labels):
        """
        Args:
            data: Input features
            labels: Target labels
        """
        self.data = data
        self.labels = labels
    
    def __len__(self):
        """Return the total number of samples"""
        return len(self.data)
    
    def __getitem__(self, idx):
        """Return a single sample and its label at index idx"""
        sample = self.data[idx]
        label = self.labels[idx]
        return sample, label

# Create dummy data
np.random.seed(42)
data = torch.randn(1000, 10)
labels = torch.randint(0, 2, (1000, 1)).float()

# Create dataset
dataset = CustomDataset(data, labels)
print(f"Dataset size: {len(dataset)}")

# Access a single sample
sample, label = dataset[0]
print(f"Sample shape: {sample.shape}")
print(f"Label: {label}\n")

print("=" * 60)
print("DATALOADER")
print("=" * 60)

# Create dataloader
dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0  # Set to 0 for Windows, can use 4+ for Linux/Mac
)

print(f"Number of batches: {len(dataloader)}")
print(f"Batch size: {dataloader.batch_size}\n")

# Iterate through batches
print("=" * 60)
print("ITERATING THROUGH DATALOADER")
print("=" * 60)

for batch_idx, (x_batch, y_batch) in enumerate(dataloader):
    if batch_idx == 0:
        print(f"Batch {batch_idx}:")
        print(f"  Input shape: {x_batch.shape}")
        print(f"  Label shape: {y_batch.shape}")
    if batch_idx >= 2:
        break

print("\n... (showing first 3 batches)\n")

# Using built-in datasets
print("=" * 60)
print("BUILT-IN DATASETS")
print("=" * 60)

from torchvision import datasets, transforms

# Example with MNIST (commented out - requires torchvision)
# transform = transforms.Compose([transforms.ToTensor()])
# mnist_train = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
# mnist_loader = DataLoader(mnist_train, batch_size=64, shuffle=True)

print("PyTorch provides built-in datasets through torchvision:")
print("- MNIST")
print("- CIFAR-10/100")
print("- ImageNet")
print("- And many more...")
