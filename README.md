# Master PyTorch Essentials: 20 Essential Concepts

A comprehensive guide to mastering PyTorch, covering everything from tensors to training production-ready models.

## 📚 Overview

This repository contains:
- **20 detailed code examples** - One for each essential PyTorch concept
- **Comprehensive Medium article** - Step-by-step explanations with visualizations
- **Interactive Streamlit app** - Visualize concepts interactively
- **Production-ready code** - All examples are tested and runnable

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-enabled GPU for GPU examples

### Installation

1. Clone the repository:
```bash
git clone https://github.com/MahendraMedapati27/Master-Pytorch-Essentials.git
cd Master-Pytorch-Essentials
```

2. Create a virtual environment (recommended):
```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Using conda
conda create -n pytorch-essentials python=3.9
conda activate pytorch-essentials
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running Code Examples

Each concept has its own file. Run them individually:

```bash
# Example: Run tensor operations
python 1_tensors.py

# Example: Run autograd demonstration
python 5_autograd.py

# Example: Run complete training loop
python 11_training_loop.py
```

**Pro Tip:** All examples are self-contained and include detailed output. Run them to see comprehensive demonstrations!

### Running the Streamlit App

Launch the interactive visualization app:

```bash
streamlit run streamlit_app.py
```

Then open your browser to `http://localhost:8501`

The app provides:
- Interactive tensor creation and manipulation
- Real-time gradient computation
- Training loop simulation
- GPU information and management
- Activation function visualizations
- And much more!

## 📁 Repository Structure

```
Master-PyTorch-Essentials/
│
├── 1_tensors.py                    # Tensor creation and properties
├── 2_arithmetic_operations.py      # Element-wise and matrix operations
├── 3_broadcasting.py               # Broadcasting mechanism
├── 4_reshaping_tensors.py          # Reshape, view, transpose, etc.
├── 5_autograd.py                   # Automatic differentiation
├── 6_neural_networks.py            # Creating neural networks
├── 7_linear_layers.py              # Fully connected layers
├── 8_activation_functions.py       # ReLU, Sigmoid, Tanh, etc.
├── 9_loss_functions.py             # MSE, CrossEntropy, etc.
├── 10_optimizers.py                # SGD, Adam, optimizers
├── 11_training_loop.py             # Complete training example
├── 12_sequential.py                # Sequential container
├── 13_dataloader.py                # Dataset and DataLoader
├── 14_convolutional_layers.py      # Conv1d, Conv2d, Conv3d
├── 15_recurrent_layers.py          # RNN, LSTM, GRU
├── 16_dropout.py                   # Dropout regularization
├── 17_normalization.py             # BatchNorm and LayerNorm
├── 18_model_modes.py               # Training vs evaluation mode
├── 19_gpu_usage.py                 # GPU acceleration
├── 20_save_load_models.py          # Model persistence
│
├── streamlit_app.py                # Interactive visualization app
├── article.md                      # Comprehensive Medium article
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## 📖 Concepts Covered

1. **Tensors** - The fundamental data structure
2. **Arithmetic Operations** - Element-wise and matrix operations
3. **Broadcasting** - Automatic tensor expansion
4. **Reshaping Tensors** - view, reshape, transpose, permute
5. **Autograd** - Automatic differentiation engine
6. **Neural Networks** - Building models with nn.Module
7. **Linear Layers** - Fully connected layers
8. **Activation Functions** - ReLU, Sigmoid, Tanh, GELU
9. **Loss Functions** - MSE, CrossEntropy, BCE
10. **Optimizers** - SGD, Adam, AdamW, RMSprop
11. **Training Loop** - Complete training pipeline
12. **Sequential Container** - Simplified model definition
13. **DataLoader** - Efficient data handling
14. **Convolutional Layers** - CNNs for images
15. **Recurrent Layers** - RNNs, LSTMs, GRUs
16. **Dropout** - Regularization technique
17. **Normalization** - BatchNorm and LayerNorm
18. **Model Modes** - Training vs evaluation
19. **GPU Usage** - CUDA acceleration
20. **Save & Load** - Model persistence

## 🎯 Learning Path

### Beginner
Start with these files in order:
1. `1_tensors.py` - Understand the basics
2. `2_arithmetic_operations.py` - Learn operations
3. `5_autograd.py` - Understand gradients
4. `6_neural_networks.py` - Build your first model
5. `11_training_loop.py` - Train a model

### Intermediate
6. `13_dataloader.py` - Handle real datasets
7. `14_convolutional_layers.py` - Work with images
8. `15_recurrent_layers.py` - Process sequences
9. `19_gpu_usage.py` - Accelerate training

### Advanced
10. `17_normalization.py` - Optimize training
11. `20_save_load_models.py` - Deploy models
12. Explore all other concepts for production use

## 💻 Code Examples

### Example 1: Creating Tensors

```python
import torch

# Create tensor from list
x = torch.tensor([1, 2, 3])

# Create tensor with zeros
x = torch.zeros(3, 2)

# Create random tensor (normal distribution)
x = torch.randn(2, 2)

# Create tensor with specific properties
x = torch.randn(3, 4, requires_grad=True, device='cuda')
```

### Example 2: Training a Model (Production-Ready)

```python
import torch
import torch.nn as nn
import torch.optim as optim

# Define enhanced model
class EnhancedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.bn1 = nn.BatchNorm1d(20)
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(20, 1)
    
    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = EnhancedModel().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)

# Training loop with validation
for epoch in range(100):
    # Training phase
    model.train()
    optimizer.zero_grad()
    output = model(x_train)
    loss = criterion(output, y_train)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    
    # Validation phase
    model.eval()
    with torch.no_grad():
        val_output = model(x_val)
        val_loss = criterion(val_output, y_val)
    
    scheduler.step(val_loss)
```

### Example 3: Using Utility Functions

```python
from utils import count_parameters, get_device, save_checkpoint

# Count model parameters
params = count_parameters(model)
print(f"Total parameters: {params['total']:,}")
print(f"Trainable: {params['trainable']:,}")

# Get best device
device = get_device()
print(f"Using device: {device}")

# Save checkpoint
save_checkpoint(
    model=model,
    optimizer=optimizer,
    epoch=epoch,
    loss=loss,
    filepath='checkpoint.pth'
)
```

## 🔧 Requirements

All dependencies are listed in `requirements.txt`:

- `torch>=2.0.0` - PyTorch framework
- `numpy>=1.24.0` - Numerical operations
- `matplotlib>=3.7.0` - Plotting (for some examples)
- `streamlit>=1.28.0` - Interactive app
- `plotly>=5.17.0` - Interactive plots
- `torchvision>=0.15.0` - Vision utilities (optional)

## 📝 Article

Read the comprehensive Medium article (`article.md`) for:
- **Detailed explanations** of each concept with real-world context
- **Step-by-step tutorials** that build on each other
- **Visual diagrams** (Mermaid flowcharts) and image prompts
- **Best practices** and common pitfalls to avoid
- **Troubleshooting guides** for common issues
- **Performance optimization** tips
- **SEO-optimized** content for easy discovery
- **Production-ready** code examples

The article is designed to be:
- ✅ Beginner-friendly with clear explanations
- ✅ Comprehensive covering all 20 essential concepts
- ✅ Practical with real-world examples
- ✅ SEO-optimized for search engines
- ✅ Human-written style (not AI-generated)

## 🛠️ Advanced Usage

### Using Utility Functions

The `utils.py` module provides helpful functions:

```python
from utils import (
    count_parameters,      # Count model parameters
    get_model_size_mb,    # Get model size in MB
    set_seed,             # Set random seed for reproducibility
    get_device,           # Get best available device
    save_checkpoint,      # Save model checkpoint
    load_checkpoint,      # Load model checkpoint
    plot_training_history,# Plot training metrics
    calculate_accuracy,   # Calculate classification accuracy
    calculate_r2_score,   # Calculate R² for regression
    freeze_model,         # Freeze model parameters
    unfreeze_model,       # Unfreeze model parameters
    get_gradient_norm,    # Get gradient norm
    print_model_summary   # Print detailed model summary
)
```

### Best Practices

1. **Always use virtual environments** to avoid dependency conflicts
2. **Set random seeds** for reproducibility using `set_seed()` from utils
3. **Use GPU when available** - check with `torch.cuda.is_available()`
4. **Save checkpoints regularly** during long training runs
5. **Monitor training** with validation sets and early stopping
6. **Use gradient clipping** to prevent exploding gradients
7. **Profile your code** to identify bottlenecks

### Troubleshooting

**Common Issues:**

1. **CUDA out of memory:**
   - Reduce batch size
   - Use gradient accumulation
   - Clear cache with `torch.cuda.empty_cache()`

2. **Gradients are None:**
   - Check `requires_grad=True` on input tensors
   - Ensure you're calling `loss.backward()` before `optimizer.step()`
   - Don't use `torch.no_grad()` during training

3. **Model not learning:**
   - Check learning rate (try different values)
   - Verify data preprocessing
   - Check if model is in training mode (`model.train()`)

4. **Shape mismatches:**
   - Print tensor shapes at each step
   - Use `.shape` attribute to debug
   - Check batch dimension consistency

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

**Ways to contribute:**
- 🐛 Report bugs
- 💡 Suggest new features
- 📝 Improve documentation
- 🔧 Add more examples
- 🎨 Enhance visualizations

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- PyTorch team for creating an amazing framework
- The deep learning community for continuous innovation
- All contributors and learners who use this resource

## 📧 Contact

For questions, suggestions, or feedback:
- Open an issue on GitHub
- Reach out via email: [mahendramedapati.r469@gmail.com](mailto:mahendramedapati.r469@gmail.com)

## ⭐ Star This Repo

If you found this helpful, please consider giving it a star! It helps others discover this resource.

---

## 🚀 Want to Master More AI?

**Subscribe to my YouTube channel** for in-depth tutorials, hands-on coding sessions, and the latest AI insights! 📺✨

**👆 Hit that subscribe button and ring the notification bell to never miss cutting-edge content!**

---

## 🔗 Let's Connect & Collaborate!

I'm passionate about sharing knowledge and building amazing AI solutions. Let's connect:

### 📱 Social Media & Professional Links

| Platform | Link | Description |
|----------|------|-------------|
| 🐙 **GitHub** | [@MahendraMedapati27](https://github.com/MahendraMedapati27) | Check out my latest projects and code repositories |
| 💼 **LinkedIn** | [Mahendra Medapati](https://www.linkedin.com/in/mahendra-medapati-429239289/) | Connect for professional discussions and industry insights |
| 🐦 **X (Twitter)** | [@MahendraM27](https://x.com/MahendraM27) | Follow for updates, thoughts, and discussions on AI |
| 📧 **Email** | [mahendramedapati.r469@gmail.com](mailto:mahendramedapati.r469@gmail.com) | Reach out directly for inquiries or collaboration |

### ☕ Support This Project

If you find this project helpful, consider **buying me a coffee** to support continued development! ☕✨

<div align="center">

<a href="https://buymeacoffee.com/mahendramedapati" target="_blank">

  <img src="images/1_CEZSIxeYr6PCxsN6Gr38MQ.png" alt="Buy Me A Coffee" width="300">

</a>

<br>

<a href="https://buymeacoffee.com/mahendramedapati" target="_blank">

  <strong>☕ Buy Me a Coffee</strong>

</a>

</div>

---

**Happy Learning! 🚀**

*Master PyTorch and build amazing AI applications!*
