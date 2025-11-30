"""
File: utils.py
Utility functions for PyTorch training and evaluation.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count the number of trainable and total parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with 'total', 'trainable', and 'non_trainable' counts
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable = total - trainable
    
    return {
        'total': total,
        'trainable': trainable,
        'non_trainable': non_trainable
    }


def get_model_size_mb(model: nn.Module) -> float:
    """
    Calculate the size of a model in megabytes.
    
    Args:
        model: PyTorch model
        
    Returns:
        Model size in MB
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    return size_all_mb


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """
    Get the best available device (CUDA if available, else CPU).
    
    Returns:
        torch.device object
    """
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    filepath: str,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    **kwargs
):
    """
    Save model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch
        loss: Current loss
        filepath: Path to save checkpoint
        scheduler: Optional learning rate scheduler
        **kwargs: Additional items to save
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        **kwargs
    }
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    filepath: str = 'checkpoint.pth',
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
) -> Dict:
    """
    Load model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optional optimizer
        filepath: Path to checkpoint file
        scheduler: Optional learning rate scheduler
        
    Returns:
        Checkpoint dictionary
    """
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    print(f"Checkpoint loaded from {filepath}")
    return checkpoint


def plot_training_history(history: Dict[str, List[float]], save_path: Optional[str] = None):
    """
    Plot training history (loss, accuracy, etc.).
    
    Args:
        history: Dictionary with lists of metrics
        save_path: Optional path to save the plot
    """
    fig, axes = plt.subplots(len(history), 1, figsize=(10, 4 * len(history)))
    if len(history) == 1:
        axes = [axes]
    
    for idx, (metric, values) in enumerate(history.items()):
        axes[idx].plot(values, label=metric)
        axes[idx].set_title(f'{metric.capitalize()} Over Time')
        axes[idx].set_xlabel('Epoch')
        axes[idx].set_ylabel(metric.capitalize())
        axes[idx].legend()
        axes[idx].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
    else:
        plt.show()


def calculate_accuracy(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Calculate accuracy for classification tasks.
    
    Args:
        outputs: Model predictions (logits)
        targets: Ground truth labels
        
    Returns:
        Accuracy as a float
    """
    if outputs.dim() > 1:
        predictions = outputs.argmax(dim=1)
    else:
        predictions = (outputs > 0.5).long()
    
    correct = (predictions == targets).sum().item()
    total = targets.size(0)
    return correct / total


def calculate_r2_score(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Calculate R² (coefficient of determination) for regression tasks.
    
    Args:
        outputs: Model predictions
        targets: Ground truth values
        
    Returns:
        R² score
    """
    ss_res = ((targets - outputs) ** 2).sum()
    ss_tot = ((targets - targets.mean()) ** 2).sum()
    r2 = 1 - (ss_res / ss_tot)
    return r2.item()


def freeze_model(model: nn.Module):
    """
    Freeze all parameters in a model.
    
    Args:
        model: PyTorch model
    """
    for param in model.parameters():
        param.requires_grad = False
    print("Model frozen")


def unfreeze_model(model: nn.Module):
    """
    Unfreeze all parameters in a model.
    
    Args:
        model: PyTorch model
    """
    for param in model.parameters():
        param.requires_grad = True
    print("Model unfrozen")


def get_gradient_norm(model: nn.Module) -> float:
    """
    Calculate the norm of gradients in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Gradient norm
    """
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** (1. / 2)
    return total_norm


def print_model_summary(model: nn.Module, input_size: Tuple[int, ...]):
    """
    Print a summary of the model architecture.
    
    Args:
        model: PyTorch model
        input_size: Input tensor size (batch_size, ...)
    """
    print("=" * 60)
    print("MODEL SUMMARY")
    print("=" * 60)
    print(f"Model: {model.__class__.__name__}")
    print(f"\nParameters: {count_parameters(model)}")
    print(f"Model size: {get_model_size_mb(model):.2f} MB")
    
    # Try to get output shape
    try:
        model.eval()
        with torch.no_grad():
            dummy_input = torch.randn(input_size)
            output = model(dummy_input)
            print(f"Input shape: {dummy_input.shape}")
            print(f"Output shape: {output.shape}")
    except Exception as e:
        print(f"Could not determine output shape: {e}")
    
    print("\n" + "=" * 60)
    print("LAYER DETAILS")
    print("=" * 60)
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # Leaf module
            num_params = sum(p.numel() for p in module.parameters())
            if num_params > 0:
                print(f"{name}: {module} ({num_params:,} parameters)")
