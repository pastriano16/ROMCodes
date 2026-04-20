import os
import zipfile
import numpy as np
import matplotlib.pyplot as plt
from models.pod import POD
from models.trainer import train_lstm_rom, build_dataset, rollout
from .tools import velocity_animation

import torch
import json



data_dir = "..\\CFDBench\\cylinder\\bc"     # Import CFD Data from directory
case_dir = os.path.join(data_dir, os.listdir(data_dir)[40])

u = np.load(os.path.join(case_dir, "u.npy"))
v = np.load(os.path.join(case_dir, "v.npy"))

with open(os.path.join(case_dir, "case.json"), "r") as f:
    meta = json.load(f)

Re = meta["density"]*meta["vel_in"]*meta["radius"]*2/meta["viscosity"]
xmin, xmax = meta["x_min"],meta["x_max"]
ymin, ymax = meta["y_min"],meta["y_max"]

print(Re)

nt, nx, ny = u.shape

x = np.linspace(xmin, xmax, nx)
y = np.linspace(ymin, ymax, ny)
X, Y = np.meshgrid(x, y)


pod = POD(energy_thresh=0.99)
pod.basis_decomp(u, v)
coeffs = pod.modal_coefficients(u, v)
u_rec, v_rec = pod.recreate_flow(coeffs)

# animate_velocity_comparison(u, v, u_rec, v_rec, meta, nt) # Compare CFD and POD-based field


split_idx = nt // 2 
seq_len = 10    # Rolling window for past information
coeffs_train = coeffs[:split_idx] 
coeffs_test  = coeffs[split_idx:] 
X, Y = build_dataset(coeffs_train, seq_len)

device = "cuda" if torch.cuda.is_available() else "cpu"
model, losses = train_lstm_rom(X, Y, coeffs.shape[1], device=device)

### Testing

coeffs_in = coeffs[split_idx - seq_len:split_idx]   # Use last window to predict a(t+1)
coeffs_pred = rollout(model, coeffs_in, steps=len(coeffs_test), device=device)
u_pred, v_pred = pod.recreate_flow(coeffs_pred)
nt_test = len(u_pred)

ani = velocity_animation(u_rec[split_idx:], v_rec[split_idx:], u_pred, v_pred, meta, nt_test, "POD", "LSTM") # Compare POD-field and LSTM prediction
plt.show()
