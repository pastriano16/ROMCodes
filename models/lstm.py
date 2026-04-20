import torch
import torch.nn as nn

class LSTM(nn.Module):
    def __init__(self, r, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(r, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, r)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]   # last timestep
        out = self.fc(out)
        return out
    
