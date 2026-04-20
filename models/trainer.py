import torch
import torch.nn as nn
from .lstm import LSTM
import numpy as np
import matplotlib.pyplot as plt


def train_lstm_rom(
    X,
    Y,
    r,
    epochs=1000,
    lr=1e-3,
    hidden_size=64,
    num_layers=2,
    device=None,
    verbose=True
):

    # Model
    model = LSTM(r, hidden_size=hidden_size, num_layers=num_layers).to(device)

    # Data → tensors
    X_t = torch.tensor(X, dtype=torch.float32).to(device)
    Y_t = torch.tensor(Y, dtype=torch.float32).to(device)

    # Optimizer & loss
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    losses = []
    plt.ion()
    fig, ax = plt.subplots()

    # Training loop
    for epoch in range(epochs):
        model.train()

        pred = model(X_t)
        loss = loss_fn(pred, Y_t)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if verbose and epoch % 5 == 0:
            #print(f"Epoch {epoch}, Loss: {loss.item():.6f}")
            update_loss_plot(ax, losses)

    return model, losses

def update_loss_plot(ax, losses):
    
    ax.clear()
    ax.plot(losses)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.grid()
    plt.pause(0.01)


def build_dataset(a, seq_len=10):
    nt, r = a.shape

    X, Y = [], []

    for i in range(nt - seq_len):
        X.append(a[i:i+seq_len])      # sequence
        Y.append(a[i+seq_len])        # next step

    X = np.array(X)
    Y = np.array(Y)

    return X, Y

def rollout(model, a_init, steps, device):
    model.eval()
    preds = []

    current_seq = a_init.copy()  # shape (seq_len, r)

    for _ in range(steps):
        inp = torch.tensor(current_seq[None, :, :], dtype=torch.float32).to(device)
        next_a = model(inp).detach().cpu().numpy()[0]
        preds.append(next_a)
        current_seq = np.vstack([current_seq[1:], next_a])

    return np.array(preds)

