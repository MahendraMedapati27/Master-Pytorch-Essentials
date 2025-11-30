"""
File: streamlit_app.py
Streamlit application for visualizing PyTorch concepts interactively.
"""

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="PyTorch Essentials - Interactive Guide",
    page_icon="🔥",
    layout="wide"
)

st.title("🔥 PyTorch Essentials: Interactive Learning Guide")
st.markdown("---")

# Sidebar navigation
st.sidebar.title("📚 Concepts")
concept = st.sidebar.selectbox(
    "Select a concept to explore:",
    [
        "1. Tensors",
        "2. Arithmetic Operations",
        "3. Broadcasting",
        "4. Reshaping Tensors",
        "5. Autograd",
        "6. Neural Networks",
        "7. Linear Layers",
        "8. Activation Functions",
        "9. Loss Functions",
        "10. Optimizers",
        "11. Training Loop",
        "12. Sequential Container",
        "13. DataLoader",
        "14. Convolutional Layers",
        "15. Recurrent Layers",
        "16. Dropout",
        "17. Normalization",
        "18. Model Modes",
        "19. GPU Usage",
        "20. Save & Load Models"
    ]
)

# 1. Tensors
if concept == "1. Tensors":
    st.header("1. Tensors: The Foundation of PyTorch")
    st.markdown("""
    Tensors are the fundamental data structure in PyTorch. They're multi-dimensional arrays 
    similar to NumPy arrays but optimized for GPU computation.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Create Tensor")
        tensor_type = st.selectbox("Tensor Type", ["From List", "Zeros", "Ones", "Random", "Arange", "Linspace", "Eye"])
        
        tensor = None
        code_snippet = ""
        
        if tensor_type == "From List":
            values = st.text_input("Enter values (comma-separated)", "1, 2, 3, 4, 5")
            try:
                values_list = [float(x.strip()) for x in values.split(",")]
                tensor = torch.tensor(values_list)
                code_snippet = f"torch.tensor({values_list})"
            except Exception as e:
                st.error(f"Invalid input: {e}")
        elif tensor_type == "Zeros":
            shape = st.text_input("Shape (comma-separated)", "3, 4")
            try:
                shape_tuple = tuple(int(x.strip()) for x in shape.split(","))
                tensor = torch.zeros(shape_tuple)
                code_snippet = f"torch.zeros({shape_tuple})"
            except Exception as e:
                st.error(f"Invalid input: {e}")
        elif tensor_type == "Ones":
            shape = st.text_input("Shape (comma-separated)", "3, 4")
            try:
                shape_tuple = tuple(int(x.strip()) for x in shape.split(","))
                tensor = torch.ones(shape_tuple)
                code_snippet = f"torch.ones({shape_tuple})"
            except Exception as e:
                st.error(f"Invalid input: {e}")
        elif tensor_type == "Random":
            shape = st.text_input("Shape (comma-separated)", "3, 4")
            dist_type = st.radio("Distribution", ["Normal", "Uniform"])
            try:
                shape_tuple = tuple(int(x.strip()) for x in shape.split(","))
                if dist_type == "Normal":
                    tensor = torch.randn(shape_tuple)
                    code_snippet = f"torch.randn({shape_tuple})"
                else:
                    tensor = torch.rand(shape_tuple)
                    code_snippet = f"torch.rand({shape_tuple})"
            except Exception as e:
                st.error(f"Invalid input: {e}")
        elif tensor_type == "Arange":
            start = st.number_input("Start", value=0)
            end = st.number_input("End", value=10)
            step = st.number_input("Step", value=1)
            tensor = torch.arange(start, end, step)
            code_snippet = f"torch.arange({start}, {end}, {step})"
        elif tensor_type == "Linspace":
            start = st.number_input("Start", value=0.0, key="linspace_start")
            end = st.number_input("End", value=1.0, key="linspace_end")
            steps = st.number_input("Steps", value=10, key="linspace_steps")
            tensor = torch.linspace(start, end, steps)
            code_snippet = f"torch.linspace({start}, {end}, {steps})"
        else:  # Eye
            size = st.number_input("Size", value=3, min_value=1)
            tensor = torch.eye(size)
            code_snippet = f"torch.eye({size})"
        
        if code_snippet:
            st.code(code_snippet)
    
    with col2:
        st.subheader("Tensor Properties")
        if tensor is not None:
            st.write(f"**Shape:** `{tensor.shape}`")
            st.write(f"**Dtype:** `{tensor.dtype}`")
            st.write(f"**Device:** `{tensor.device}`")
            st.write(f"**Number of elements:** `{tensor.numel()}`")
            st.write(f"**Requires grad:** `{tensor.requires_grad}`")
            st.write(f"**Is contiguous:** `{tensor.is_contiguous()}`")
            
            if tensor.dim() <= 2:
                st.write("**Tensor values:**")
                st.code(str(tensor))
            else:
                st.write("**Tensor preview (first 2D slice):**")
                st.code(str(tensor[0] if tensor.dim() > 2 else tensor))
            
            # Statistics for numeric tensors
            if tensor.dtype in [torch.float32, torch.float64]:
                st.write("**Statistics:**")
                col_stat1, col_stat2 = st.columns(2)
                with col_stat1:
                    st.metric("Mean", f"{tensor.mean().item():.4f}")
                    st.metric("Std", f"{tensor.std().item():.4f}")
                with col_stat2:
                    st.metric("Min", f"{tensor.min().item():.4f}")
                    st.metric("Max", f"{tensor.max().item():.4f}")
    
    # Tensor operations
    if tensor is not None and tensor.dim() <= 2:
        st.markdown("---")
        st.subheader("Tensor Operations")
        op_col1, op_col2 = st.columns(2)
        
        with op_col1:
            st.write("**Original Tensor:**")
            st.code(str(tensor))
        
        with op_col2:
            operation = st.selectbox("Operation", ["Transpose", "Sum", "Mean", "Flatten", "Square"])
            if operation == "Transpose" and tensor.dim() == 2:
                result = tensor.t()
                st.write("**Result:**")
                st.code(str(result))
            elif operation == "Sum":
                result = tensor.sum()
                st.write(f"**Sum:** `{result.item()}`")
            elif operation == "Mean":
                result = tensor.mean()
                st.write(f"**Mean:** `{result.item():.4f}`")
            elif operation == "Flatten":
                result = tensor.flatten()
                st.write("**Flattened:**")
                st.code(str(result))
            elif operation == "Square":
                result = tensor ** 2
                st.write("**Squared:**")
                st.code(str(result))

# 8. Activation Functions
elif concept == "8. Activation Functions":
    st.header("8. Activation Functions")
    st.markdown("""
    Activation functions introduce non-linearity into neural networks, enabling them to learn 
    complex patterns.
    """)
    
    activation = st.selectbox(
        "Select Activation Function",
        ["ReLU", "Sigmoid", "Tanh", "Leaky ReLU", "GELU", "ELU"]
    )
    
    x = torch.linspace(-5, 5, 100)
    
    if activation == "ReLU":
        y = torch.relu(x)
        title = "ReLU: max(0, x)"
    elif activation == "Sigmoid":
        y = torch.sigmoid(x)
        title = "Sigmoid: 1 / (1 + exp(-x))"
    elif activation == "Tanh":
        y = torch.tanh(x)
        title = "Tanh: (exp(x) - exp(-x)) / (exp(x) + exp(-x))"
    elif activation == "Leaky ReLU":
        alpha = st.slider("Alpha", 0.01, 0.3, 0.1)
        y = torch.nn.functional.leaky_relu(x, negative_slope=alpha)
        title = f"Leaky ReLU: max({alpha}x, x)"
    elif activation == "GELU":
        y = torch.nn.functional.gelu(x)
        title = "GELU: x * Φ(x)"
    else:  # ELU
        alpha = st.slider("Alpha", 0.1, 2.0, 1.0)
        y = torch.nn.functional.elu(x, alpha=alpha)
        title = f"ELU: x if x > 0, else {alpha}(exp(x) - 1)"
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x.numpy(), y=y.numpy(), mode='lines', name=activation))
    fig.update_layout(
        title=title,
        xaxis_title="Input",
        yaxis_title="Output",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)
    
    st.code(f"""
# Code example
x = torch.linspace(-5, 5, 100)
y = torch.{activation.lower().replace(' ', '_')}(x)  # or use nn.{activation}()
    """)

# 5. Autograd
elif concept == "5. Autograd":
    st.header("5. Autograd: Automatic Differentiation")
    st.markdown("""
    PyTorch's autograd automatically computes gradients, which is essential for training neural networks.
    """)
    
    st.subheader("Interactive Gradient Computation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Function:** y = ax² + bx + c")
        a = st.number_input("a", value=1.0)
        b = st.number_input("b", value=2.0)
        c = st.number_input("c", value=2.0)
        x_val = st.number_input("x", value=2.0)
    
    with col2:
        x = torch.tensor(x_val, requires_grad=True)
        y = a * x**2 + b * x + c
        
        st.write(f"**y = {a}*{x_val}² + {b}*{x_val} + {c} = {y.item():.4f}**")
        
        if st.button("Compute Gradient"):
            y.backward()
            st.write(f"**dy/dx = {x.grad.item():.4f}**")
            st.write(f"**Expected: 2*{a}*{x_val} + {b} = {2*a*x_val + b:.4f}**")

# 11. Training Loop
elif concept == "11. Training Loop":
    st.header("11. Training a Neural Network")
    st.markdown("""
    A complete training loop involves forward pass, loss computation, backward pass, and parameter updates.
    """)
    
    if st.button("Run Training Simulation"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Simple model
        model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 1))
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        # Dummy data
        x = torch.randn(100, 10)
        y = torch.randn(100, 1)
        
        losses = []
        epochs = 50
        
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            
            losses.append(loss.item())
            progress_bar.progress((epoch + 1) / epochs)
            status_text.text(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
        
        # Plot loss
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=losses, mode='lines', name='Training Loss'))
        fig.update_layout(
            title="Training Loss Over Time",
            xaxis_title="Epoch",
            yaxis_title="Loss",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

# 19. GPU Usage
elif concept == "19. GPU Usage":
    st.header("19. GPU Usage in PyTorch")
    
    cuda_available = torch.cuda.is_available()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("GPU Information")
        st.write(f"**CUDA Available:** {cuda_available}")
        if cuda_available:
            st.write(f"**Number of GPUs:** {torch.cuda.device_count()}")
            st.write(f"**Current GPU:** {torch.cuda.current_device()}")
            st.write(f"**GPU Name:** {torch.cuda.get_device_name(0)}")
        else:
            st.info("CUDA not available. Using CPU.")
    
    with col2:
        st.subheader("Device Selection")
        device = torch.device('cuda' if cuda_available else 'cpu')
        st.write(f"**Using Device:** {device}")
        
        if st.button("Create Tensor on Device"):
            x = torch.randn(3, 4, device=device)
            st.write(f"Tensor created on: {x.device}")
            st.code(f"x = torch.randn(3, 4, device='{device}')")

# 3. Broadcasting
elif concept == "3. Broadcasting":
    st.header("3. Broadcasting in PyTorch")
    st.markdown("""
    Broadcasting allows operations between tensors of different shapes automatically.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Tensor A")
        a_shape = st.text_input("Shape (comma-separated)", "3, 4", key="broadcast_a")
        try:
            a_shape_tuple = tuple(int(x.strip()) for x in a_shape.split(","))
            a = torch.randn(*a_shape_tuple)
            st.write(f"Shape: {a.shape}")
            if a.numel() <= 20:
                st.code(str(a))
        except:
            st.error("Invalid shape")
            a = None
    
    with col2:
        st.subheader("Tensor B")
        b_shape = st.text_input("Shape (comma-separated)", "4", key="broadcast_b")
        try:
            b_shape_tuple = tuple(int(x.strip()) for x in b_shape.split(","))
            b = torch.randn(*b_shape_tuple)
            st.write(f"Shape: {b.shape}")
            if b.numel() <= 20:
                st.code(str(b))
        except:
            st.error("Invalid shape")
            b = None
    
    if a is not None and b is not None:
        st.markdown("---")
        st.subheader("Broadcasting Result")
        try:
            result = a + b
            st.success(f"✅ Broadcasting successful! Result shape: {result.shape}")
            st.code(f"a.shape: {a.shape}\nb.shape: {b.shape}\nresult.shape: {result.shape}")
            if result.numel() <= 50:
                st.write("**Result:**")
                st.code(str(result))
        except RuntimeError as e:
            st.error(f"❌ Broadcasting failed: {e}")

# 5. Autograd
elif concept == "5. Autograd":
    st.header("5. Autograd: Automatic Differentiation")
    st.markdown("""
    PyTorch's autograd automatically computes gradients for training neural networks.
    """)
    
    st.subheader("Interactive Gradient Computation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Function:** y = ax² + bx + c")
        a = st.number_input("a", value=1.0, key="autograd_a")
        b = st.number_input("b", value=2.0, key="autograd_b")
        c = st.number_input("c", value=2.0, key="autograd_c")
        x_val = st.number_input("x", value=2.0, key="autograd_x")
    
    with col2:
        x = torch.tensor(x_val, requires_grad=True)
        y = a * x**2 + b * x + c
        
        st.write(f"**y = {a}*{x_val}² + {b}*{x_val} + {c} = {y.item():.4f}**")
        
        if st.button("Compute Gradient", key="compute_grad"):
            if x.grad is not None:
                x.grad.zero_()
            y.backward()
            st.write(f"**dy/dx = {x.grad.item():.4f}**")
            st.write(f"**Expected: 2*{a}*{x_val} + {b} = {2*a*x_val + b:.4f}**")
            st.success("✅ Gradient computed successfully!")

# 11. Training Loop
elif concept == "11. Training Loop":
    st.header("11. Training a Neural Network")
    st.markdown("""
    A complete training loop involves forward pass, loss computation, backward pass, and parameter updates.
    """)
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        epochs = st.slider("Epochs", 10, 100, 50)
        learning_rate = st.slider("Learning Rate", 0.0001, 0.01, 0.001, 0.0001)
        if st.button("Run Training Simulation"):
            run_training = True
        else:
            run_training = False
    
    with col1:
        if run_training:
            progress_bar = st.progress(0)
            status_text = st.empty()
            loss_placeholder = st.empty()
            
            # Simple model
            model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 1))
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
            
            # Dummy data
            x = torch.randn(100, 10)
            y = torch.randn(100, 1)
            
            losses = []
            
            for epoch in range(epochs):
                model.train()
                optimizer.zero_grad()
                output = model(x)
                loss = criterion(output, y)
                loss.backward()
                optimizer.step()
                
                losses.append(loss.item())
                progress_bar.progress((epoch + 1) / epochs)
                status_text.text(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
            
            # Plot loss
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=losses, mode='lines', name='Training Loss', line=dict(color='blue')))
            fig.update_layout(
                title="Training Loss Over Time",
                xaxis_title="Epoch",
                yaxis_title="Loss",
                height=400,
                template="plotly_white"
            )
            loss_placeholder.plotly_chart(fig, use_container_width=True)
            
            st.success(f"✅ Training completed! Final loss: {losses[-1]:.4f}")

# 19. GPU Usage
elif concept == "19. GPU Usage":
    st.header("19. GPU Usage in PyTorch")
    
    cuda_available = torch.cuda.is_available()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("GPU Information")
        if cuda_available:
            st.success("✅ CUDA Available")
            st.write(f"**Number of GPUs:** {torch.cuda.device_count()}")
            st.write(f"**Current GPU:** {torch.cuda.current_device()}")
            st.write(f"**GPU Name:** {torch.cuda.get_device_name(0)}")
            
            # Memory info
            st.markdown("---")
            st.subheader("GPU Memory")
            allocated = torch.cuda.memory_allocated(0) / 1024**2
            reserved = torch.cuda.memory_reserved(0) / 1024**2
            st.metric("Allocated", f"{allocated:.2f} MB")
            st.metric("Reserved", f"{reserved:.2f} MB")
        else:
            st.warning("⚠️ CUDA not available. Using CPU.")
    
    with col2:
        st.subheader("Device Selection")
        device = torch.device('cuda' if cuda_available else 'cpu')
        st.write(f"**Using Device:** `{device}`")
        
        if st.button("Create Tensor on Device"):
            x = torch.randn(3, 4, device=device)
            st.write(f"Tensor created on: `{x.device}`")
            st.code(f"x = torch.randn(3, 4, device='{device}')")
            st.success("✅ Tensor created successfully!")
        
        if st.button("Clear GPU Cache") and cuda_available:
            torch.cuda.empty_cache()
            st.success("✅ GPU cache cleared!")

# Default: Show overview
else:
    st.header(f"{concept}")
    st.info("💡 Interactive visualization coming soon! Check the code examples in the repository.")
    st.markdown("""
    For detailed explanations and code examples, please refer to:
    1. **The Medium article** (`article.md`) - Comprehensive guide with examples
    2. **Individual code files** (`1_tensors.py` through `20_save_load_models.py`) - Runnable examples
    3. **The GitHub repository** - Full source code
    
    **Tip:** Run the code files directly to see detailed output and examples!
    """)
    
    # Show code file reference
    concept_num = concept.split(".")[0]
    try:
        file_num = int(concept_num)
        filename = f"{file_num}_{concept.split('.', 1)[1].lower().replace(' ', '_')}.py"
        st.code(f"# Run this file:\npython {filename}", language="python")
    except:
        pass

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>Built with ❤️ using PyTorch and Streamlit</p>
    <p>Check out the full code examples in the repository!</p>
</div>
""", unsafe_allow_html=True)
