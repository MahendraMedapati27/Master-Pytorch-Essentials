"""
File: 15_recurrent_layers.py
This file demonstrates recurrent layers (RNN, LSTM, GRU) in PyTorch.
"""

import torch
import torch.nn as nn

print("=" * 60)
print("RECURRENT LAYERS")
print("=" * 60)

# RNN
print("RNN (Recurrent Neural Network)")
rnn = nn.RNN(
    input_size=10,      # Features per time step
    hidden_size=20,     # Size of hidden state
    num_layers=2,       # Number of RNN layers
    batch_first=True    # Input format: (batch, seq, features)
)

x_rnn = torch.randn(32, 15, 10)  # (batch, sequence_length, features)
out_rnn, hidden_rnn = rnn(x_rnn)

print(f"Input shape: {x_rnn.shape}")
print(f"Output shape: {out_rnn.shape}")
print(f"Hidden state shape: {hidden_rnn.shape}\n")

# LSTM
print("=" * 60)
print("LSTM (Long Short-Term Memory)")
print("=" * 60)

lstm = nn.LSTM(
    input_size=10,
    hidden_size=20,
    num_layers=2,
    batch_first=True,
    dropout=0.2,        # Dropout between LSTM layers
    bidirectional=False # Set to True for bidirectional LSTM
)

x_lstm = torch.randn(32, 15, 10)
out_lstm, (hidden_lstm, cell_lstm) = lstm(x_lstm)

print(f"Input shape: {x_lstm.shape}")
print(f"Output shape: {out_lstm.shape}")
print(f"Hidden state shape: {hidden_lstm.shape}")
print(f"Cell state shape: {cell_lstm.shape}\n")

# GRU
print("=" * 60)
print("GRU (Gated Recurrent Unit)")
print("=" * 60)

gru = nn.GRU(
    input_size=10,
    hidden_size=20,
    num_layers=2,
    batch_first=True,
    dropout=0.2
)

x_gru = torch.randn(32, 15, 10)
out_gru, hidden_gru = gru(x_gru)

print(f"Input shape: {x_gru.shape}")
print(f"Output shape: {out_gru.shape}")
print(f"Hidden state shape: {hidden_gru.shape}\n")

# Bidirectional LSTM
print("=" * 60)
print("BIDIRECTIONAL LSTM")
print("=" * 60)

bidirectional_lstm = nn.LSTM(
    input_size=10,
    hidden_size=20,
    num_layers=1,
    batch_first=True,
    bidirectional=True
)

x_bi = torch.randn(32, 15, 10)
out_bi, (hidden_bi, cell_bi) = bidirectional_lstm(x_bi)

print(f"Input shape: {x_bi.shape}")
print(f"Output shape: {out_bi.shape}")  # Hidden size doubled (forward + backward)
print(f"Hidden state shape: {hidden_bi.shape}\n")

# Complete RNN model example
print("=" * 60)
print("COMPLETE RNN MODEL EXAMPLE")
print("=" * 60)

class SimpleRNNModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        # x: (batch, seq, features)
        out, (hidden, cell) = self.lstm(x)
        # Use the last output
        out = self.fc(out[:, -1, :])  # Take last time step
        return out

model = SimpleRNNModel(input_size=10, hidden_size=20, num_layers=2, output_size=1)
x = torch.randn(32, 15, 10)
out = model(x)

print(f"Input shape: {x.shape}")
print(f"Output shape: {out.shape}")
print(f"\nModel:\n{model}")
