# ============================================================
# Example problem: 1D heat equation (with exact solution)
#
# PDE:
#     u_t = alpha * u_xx,     x in [0,1], t in [0,1]
#
# Initial condition:
#     u(x,0) = sin(pi*x)
#
# Boundary conditions:
#     u(0,t) = 0,   u(1,t) = 0
#
# Exact solution:
#     u(x,t) = exp(-pi^2 * alpha * t) * sin(pi*x)
#
# ============================================================

import os
import math
import time
import random
import shutil
import numpy as np
import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import torch
import torch.nn as nn

# Pillow - to generate GIF
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


# ============================================================
# 1. Global settings
# ============================================================

def set_seed(seed=42):
    """
    Fix the random seed to make the experiment as reproducible as possible.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)
torch.set_default_dtype(torch.float32)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Current device: {device}")

plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["font.size"] = 11

# results output folder
OUTPUT_DIR = "pinn_heat_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# GIF frame folder
FRAME_DIR = os.path.join(OUTPUT_DIR, "gif_frames")
os.makedirs(FRAME_DIR, exist_ok=True)


# ============================================================
# 2. Configuration settings (all hyper-parameters)
# ============================================================

config = {
    # -------------------------
    # Physical parameters
    # -------------------------
    "x_min": 0.0,
    "x_max": 1.0,
    "t_min": 0.0,
    "t_max": 1.0,
    "alpha": 0.1,

    # -------------------------
    # Network architecture
    # -------------------------
    # 2D input: (x, t)
    # 4 hidden layers, each with 64 neurons
    # 1D output: u
    "layers": [2, 64, 64, 64, 64, 1],

    # -------------------------
    # Number of training points
    # -------------------------
    "n_ic": 300,     # initial condition points
    "n_bc": 300,     # boundary points on each side
    "n_f": 8000,     # interior PDE collocation points (larger means denser physics constraints but slower training)

    # -------------------------
    # Two-stage training parameters
    # -------------------------
    "adam_epochs": 3000,
    "adam_lr": 1e-3,

    # Outer LBFGS steps
    # Note: here LBFGS is written as an "outer loop",
    # and each step internally performs several iterations
    "lbfgs_steps": 200,
    "lbfgs_lr": 1.0,
    "lbfgs_max_iter": 20,
    "lbfgs_history_size": 100,

    # -------------------------
    # Loss term weights
    # -------------------------
    "w_pde": 1.0,
    "w_ic": 10.0,
    "w_bc": 10.0,

    # -------------------------
    # Logging and animation settings
    # -------------------------
    "print_every_adam": 100,
    "print_every_lbfgs": 10,

    # Whether to generate a training GIF
    "make_gif": True,

    # Save one frame every how many Adam epochs
    "gif_every_adam": 100,

    # Save one frame every how many LBFGS steps
    "gif_every_lbfgs": 5,

    # Duration per GIF frame (milliseconds)
    "gif_duration_ms": 250,

    # -------------------------
    # Visualization grid density
    # -------------------------
    "eval_nx": 121,
    "eval_nt": 121,

    # Smaller grid for training-time error evaluation (to save time)
    "rel_err_nx": 61,
    "rel_err_nt": 61,

    # Smaller grid for GIF generation (to reduce plotting overhead)
    "gif_nx": 61,
    "gif_nt": 61,
}


# ============================================================
# 3. PDE and exact solution module
# ============================================================

def exact_u_torch(x, t, alpha):
    """
    Exact solution (torch version)
    Used for:
    1) generating ground truth for the initial condition
    2) post-training error evaluation
    """
    return torch.exp(-(math.pi ** 2) * alpha * t) * torch.sin(math.pi * x)


def exact_u_numpy(x, t, alpha):
    """
    Exact solution (numpy version)
    Mainly used for plotting.
    """
    return np.exp(-(math.pi ** 2) * alpha * t) * np.sin(math.pi * x)


# ============================================================
# 4. Neural network model module
# ============================================================

class PINN(nn.Module):
    """
    A fully connected feedforward neural network suitable for PINNs.

    A common enhancement is used here:
    in forward(), the input (x,t) is first linearly mapped to [-1,1],
    which usually makes training more stable.
    """
    def __init__(self, layers, lb, ub):
        super().__init__()

        self.lb = torch.tensor(lb, dtype=torch.float32)
        self.ub = torch.tensor(ub, dtype=torch.float32)

        self.layers = nn.ModuleList()
        for i in range(len(layers) - 1):
            self.layers.append(nn.Linear(layers[i], layers[i + 1]))

        self.activation = nn.Tanh()
        self.initialize_weights()

    def initialize_weights(self):
        """
        Xavier initialization is commonly used in PINNs.
        """
        for m in self.layers:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, t):
        """
        Input:
            x: [N,1]
            t: [N,1]
        Output:
            u: [N,1]
        """
        # Concatenate into [N,2]
        xt = torch.cat([x, t], dim=1)

        # Normalize inputs to [-1,1]
        lb = self.lb.to(xt.device)
        ub = self.ub.to(xt.device)
        xt = 2.0 * (xt - lb) / (ub - lb) - 1.0

        h = xt
        for i in range(len(self.layers) - 1):
            h = self.activation(self.layers[i](h))
        out = self.layers[-1](h)
        return out


# ============================================================
# 5. Sampling module
# ============================================================

def sample_training_points(cfg):
    """
    Generate three types of points:
    1) Initial condition points (IC)
    2) Boundary condition points (BC)
    3) PDE collocation points (F)
    """
    x_min, x_max = cfg["x_min"], cfg["x_max"]
    t_min, t_max = cfg["t_min"], cfg["t_max"]
    alpha = cfg["alpha"]

    n_ic = cfg["n_ic"]
    n_bc = cfg["n_bc"]
    n_f = cfg["n_f"]

    # -------------------------
    # Initial condition points: t = 0
    # -------------------------
    x_ic = torch.rand(n_ic, 1) * (x_max - x_min) + x_min
    t_ic = torch.zeros_like(x_ic)
    u_ic = exact_u_torch(x_ic, t_ic, alpha)

    # -------------------------
    # Left boundary points: x = 0
    # -------------------------
    t_bc_left = torch.rand(n_bc, 1) * (t_max - t_min) + t_min
    x_bc_left = torch.zeros_like(t_bc_left)
    u_bc_left = torch.zeros_like(t_bc_left)

    # -------------------------
    # Right boundary points: x = 1
    # -------------------------
    t_bc_right = torch.rand(n_bc, 1) * (t_max - t_min) + t_min
    x_bc_right = torch.ones_like(t_bc_right) * x_max
    u_bc_right = torch.zeros_like(t_bc_right)

    # -------------------------
    # Interior PDE collocation points
    # -------------------------
    x_f = torch.rand(n_f, 1) * (x_max - x_min) + x_min
    t_f = torch.rand(n_f, 1) * (t_max - t_min) + t_min

    # PDE points require derivatives, so set requires_grad=True
    x_f = x_f.to(device).requires_grad_(True)
    t_f = t_f.to(device).requires_grad_(True)

    data = {
        "x_ic": x_ic.to(device),
        "t_ic": t_ic.to(device),
        "u_ic": u_ic.to(device),

        "x_bc_left": x_bc_left.to(device),
        "t_bc_left": t_bc_left.to(device),
        "u_bc_left": u_bc_left.to(device),

        "x_bc_right": x_bc_right.to(device),
        "t_bc_right": t_bc_right.to(device),
        "u_bc_right": u_bc_right.to(device),

        "x_f": x_f,
        "t_f": t_f,
    }
    return data


# ============================================================
# 6. Automatic differentiation and PDE residual module
# ============================================================

def grad(outputs, inputs, create_graph=True):
    """
    Compute the first derivative.
    """
    return torch.autograd.grad(
        outputs=outputs,
        inputs=inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=create_graph,
        retain_graph=True
    )[0]


def pde_residual(model, x, t, alpha):
    """
    Heat equation residual:
        r = u_t - alpha * u_xx

    Ideally, r should be as close to 0 as possible.
    """
    u = model(x, t)
    u_t = grad(u, t, create_graph=True)
    u_x = grad(u, x, create_graph=True)
    u_xx = grad(u_x, x, create_graph=True)

    r = u_t - alpha * u_xx
    return r


# ============================================================
# 7. Loss function module
# ============================================================

def compute_losses(model, data, cfg):
    """
    Compute:
    1) initial condition loss
    2) boundary condition loss
    3) PDE residual loss
    4) total loss
    """
    mse = nn.MSELoss()
    alpha = cfg["alpha"]

    # -------------------------
    # IC loss
    # -------------------------
    u_ic_pred = model(data["x_ic"], data["t_ic"])
    loss_ic = mse(u_ic_pred, data["u_ic"])

    # -------------------------
    # BC loss
    # -------------------------
    u_bc_left_pred = model(data["x_bc_left"], data["t_bc_left"])
    u_bc_right_pred = model(data["x_bc_right"], data["t_bc_right"])

    loss_bc_left = mse(u_bc_left_pred, data["u_bc_left"])
    loss_bc_right = mse(u_bc_right_pred, data["u_bc_right"])
    loss_bc = loss_bc_left + loss_bc_right

    # -------------------------
    # PDE loss
    # -------------------------
    r_f = pde_residual(model, data["x_f"], data["t_f"], alpha)
    loss_pde = mse(r_f, torch.zeros_like(r_f))

    # -------------------------
    # Total loss
    # -------------------------
    loss_total = (
        cfg["w_pde"] * loss_pde +
        cfg["w_ic"] * loss_ic +
        cfg["w_bc"] * loss_bc
    )

    losses = {
        "loss_total": loss_total,
        "loss_pde": loss_pde,
        "loss_ic": loss_ic,
        "loss_bc": loss_bc
    }
    return losses


# ============================================================
# 8. Evaluation module
# ============================================================

def predict_on_grid(model, cfg, nx, nt):
    """
    Predict the solution on a regular grid.
    Returns:
        X, T, U_pred, U_exact, U_abs_err
    """
    x = np.linspace(cfg["x_min"], cfg["x_max"], nx)
    t = np.linspace(cfg["t_min"], cfg["t_max"], nt)
    X, T = np.meshgrid(x, t)

    x_torch = torch.tensor(X.reshape(-1, 1), dtype=torch.float32, device=device)
    t_torch = torch.tensor(T.reshape(-1, 1), dtype=torch.float32, device=device)

    with torch.no_grad():
        U_pred = model(x_torch, t_torch).cpu().numpy().reshape(nt, nx)

    U_exact = exact_u_numpy(X, T, cfg["alpha"])
    U_abs_err = np.abs(U_pred - U_exact)

    return X, T, U_pred, U_exact, U_abs_err


def residual_on_grid(model, cfg, nx, nt):
    """
    Evaluate the PDE residual on a regular grid.
    Note: automatic differentiation is needed here,
    so torch.no_grad() cannot be used.
    """
    x = np.linspace(cfg["x_min"], cfg["x_max"], nx)
    t = np.linspace(cfg["t_min"], cfg["t_max"], nt)
    X, T = np.meshgrid(x, t)

    x_torch = torch.tensor(X.reshape(-1, 1), dtype=torch.float32, device=device, requires_grad=True)
    t_torch = torch.tensor(T.reshape(-1, 1), dtype=torch.float32, device=device, requires_grad=True)

    r = pde_residual(model, x_torch, t_torch, cfg["alpha"])
    R = r.detach().cpu().numpy().reshape(nt, nx)
    return X, T, R


def relative_l2_error(model, cfg, nx=None, nt=None):
    """
    Compute the relative L2 error:
        ||u_pred - u_exact||_2 / ||u_exact||_2
    """
    if nx is None:
        nx = cfg["rel_err_nx"]
    if nt is None:
        nt = cfg["rel_err_nt"]

    _, _, U_pred, U_exact, _ = predict_on_grid(model, cfg, nx, nt)
    num = np.linalg.norm(U_pred - U_exact)
    den = np.linalg.norm(U_exact)
    return num / (den + 1e-12)


def scalarize_losses(losses):
    """
    Convert tensor losses to Python floats for logging.
    """
    return {
        "loss_total": losses["loss_total"].item(),
        "loss_pde": losses["loss_pde"].item(),
        "loss_ic": losses["loss_ic"].item(),
        "loss_bc": losses["loss_bc"].item(),
    }


# ============================================================
# 9. Visualization module: training point distribution
# ============================================================

def plot_training_points(data, cfg, save_path=None):
    """
    Visualize the distribution of the three types of training points.
    This is a very important figure when teaching students
    about the data composition in PINNs.
    """
    plt.figure(figsize=(7, 5))

    plt.scatter(
        data["x_f"].detach().cpu().numpy(),
        data["t_f"].detach().cpu().numpy(),
        s=2, alpha=0.15, label="Collocation points (PDE)"
    )

    plt.scatter(
        data["x_ic"].detach().cpu().numpy(),
        data["t_ic"].detach().cpu().numpy(),
        s=15, label="Initial condition points"
    )

    plt.scatter(
        data["x_bc_left"].detach().cpu().numpy(),
        data["t_bc_left"].detach().cpu().numpy(),
        s=15, label="Left boundary points"
    )

    plt.scatter(
        data["x_bc_right"].detach().cpu().numpy(),
        data["t_bc_right"].detach().cpu().numpy(),
        s=15, label="Right boundary points"
    )

    plt.xlabel("x")
    plt.ylabel("t")
    plt.title("Training points in the (x,t) domain")
    plt.xlim(cfg["x_min"], cfg["x_max"])
    plt.ylim(cfg["t_min"], cfg["t_max"])
    plt.legend(fontsize=9)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


# ============================================================
# 10. Visualization module: training history
# ============================================================

def plot_training_history(history, save_path=None):
    """
    Plot the training curves:
    Top: total loss + each component loss
    Bottom: relative L2 error
    """
    iters = np.array(history["iter"])
    loss_total = np.array(history["loss_total"])
    loss_pde = np.array(history["loss_pde"])
    loss_ic = np.array(history["loss_ic"])
    loss_bc = np.array(history["loss_bc"])
    rel_l2 = np.array(history["rel_l2"])

    fig, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

    axes[0].semilogy(iters, loss_total, label="Total loss")
    axes[0].semilogy(iters, loss_pde, label="PDE loss")
    axes[0].semilogy(iters, loss_ic, label="IC loss")
    axes[0].semilogy(iters, loss_bc, label="BC loss")
    axes[0].set_ylabel("Loss (log scale)")
    axes[0].set_title("Training loss history")
    axes[0].legend()

    axes[1].semilogy(iters, rel_l2, label="Relative L2 error")
    axes[1].set_xlabel("Global iteration")
    axes[1].set_ylabel("Rel. L2 error (log scale)")
    axes[1].set_title("Validation relative L2 error")
    axes[1].legend()

    # Mark the boundary between Adam and LBFGS
    if history["stage_switch_iter"] is not None:
        split_iter = history["stage_switch_iter"]
        axes[0].axvline(split_iter, linestyle="--", linewidth=1)
        axes[1].axvline(split_iter, linestyle="--", linewidth=1)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


# ============================================================
# 11. Visualization module: final heatmaps
# ============================================================

def plot_final_heatmaps(model, cfg, save_path=None):
    """
    Final result heatmaps:
    1) ground truth
    2) PINN prediction
    3) absolute error
    4) PDE residual
    """
    nx, nt = cfg["eval_nx"], cfg["eval_nt"]
    X, T, U_pred, U_exact, U_abs_err = predict_on_grid(model, cfg, nx, nt)
    _, _, R = residual_on_grid(model, cfg, nx, nt)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    vmin = min(U_pred.min(), U_exact.min())
    vmax = max(U_pred.max(), U_exact.max())

    im0 = axes[0, 0].imshow(
        U_exact, origin="lower", aspect="auto",
        extent=[cfg["x_min"], cfg["x_max"], cfg["t_min"], cfg["t_max"]],
        vmin=vmin, vmax=vmax
    )
    axes[0, 0].set_title("Exact solution")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("t")
    plt.colorbar(im0, ax=axes[0, 0])

    im1 = axes[0, 1].imshow(
        U_pred, origin="lower", aspect="auto",
        extent=[cfg["x_min"], cfg["x_max"], cfg["t_min"], cfg["t_max"]],
        vmin=vmin, vmax=vmax
    )
    axes[0, 1].set_title("PINN prediction")
    axes[0, 1].set_xlabel("x")
    axes[0, 1].set_ylabel("t")
    plt.colorbar(im1, ax=axes[0, 1])

    im2 = axes[1, 0].imshow(
        U_abs_err, origin="lower", aspect="auto",
        extent=[cfg["x_min"], cfg["x_max"], cfg["t_min"], cfg["t_max"]]
    )
    axes[1, 0].set_title("Absolute error")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].set_ylabel("t")
    plt.colorbar(im2, ax=axes[1, 0])

    im3 = axes[1, 1].imshow(
        np.abs(R), origin="lower", aspect="auto",
        extent=[cfg["x_min"], cfg["x_max"], cfg["t_min"], cfg["t_max"]]
    )
    axes[1, 1].set_title("Absolute PDE residual")
    axes[1, 1].set_xlabel("x")
    axes[1, 1].set_ylabel("t")
    plt.colorbar(im3, ax=axes[1, 1])

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


# ============================================================
# 12. Visualization module: time-slice comparison
# ============================================================

def plot_time_slices(model, cfg, time_slices=None, save_path=None):
    """
    Comparison plots of the solution at different time slices.
    This is one of the most intuitive kinds of result figures for classroom teaching.
    """
    if time_slices is None:
        time_slices = [0.0, 0.25, 0.5, 0.75, 1.0]

    x = np.linspace(cfg["x_min"], cfg["x_max"], 400)
    x_torch = torch.tensor(x.reshape(-1, 1), dtype=torch.float32, device=device)

    plt.figure(figsize=(9, 6))

    for t_value in time_slices:
        t_array = np.full_like(x, t_value)
        t_torch = torch.tensor(t_array.reshape(-1, 1), dtype=torch.float32, device=device)

        with torch.no_grad():
            u_pred = model(x_torch, t_torch).cpu().numpy().flatten()

        u_exact = exact_u_numpy(x, t_array, cfg["alpha"])

        plt.plot(x, u_exact, linewidth=2, label=f"Exact, t={t_value:.2f}")
        plt.plot(x, u_pred, "--", linewidth=2, label=f"PINN, t={t_value:.2f}")

    plt.xlabel("x")
    plt.ylabel("u(x,t)")
    plt.title("Solution slices at different time instants")
    plt.legend(ncol=2, fontsize=9)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


# ============================================================
# 13. Visualization module: initial/boundary condition check
# ============================================================

def plot_ic_bc_check(model, cfg, save_path=None):
    """
    Check separately:
    1) initial condition u(x,0)
    2) left boundary u(0,t)
    3) right boundary u(1,t)
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # -------------------------
    # Initial condition
    # -------------------------
    x = np.linspace(cfg["x_min"], cfg["x_max"], 400)
    t0 = np.zeros_like(x)

    x_torch = torch.tensor(x.reshape(-1, 1), dtype=torch.float32, device=device)
    t_torch = torch.tensor(t0.reshape(-1, 1), dtype=torch.float32, device=device)

    with torch.no_grad():
        u_pred_ic = model(x_torch, t_torch).cpu().numpy().flatten()
    u_exact_ic = exact_u_numpy(x, t0, cfg["alpha"])

    axes[0].plot(x, u_exact_ic, linewidth=2, label="Exact")
    axes[0].plot(x, u_pred_ic, "--", linewidth=2, label="PINN")
    axes[0].set_title("Initial condition: u(x,0)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("u")
    axes[0].legend()

    # -------------------------
    # Left boundary
    # -------------------------
    t = np.linspace(cfg["t_min"], cfg["t_max"], 400)
    x_left = np.zeros_like(t)

    x_torch = torch.tensor(x_left.reshape(-1, 1), dtype=torch.float32, device=device)
    t_torch = torch.tensor(t.reshape(-1, 1), dtype=torch.float32, device=device)

    with torch.no_grad():
        u_pred_left = model(x_torch, t_torch).cpu().numpy().flatten()

    axes[1].plot(t, np.zeros_like(t), linewidth=2, label="Exact")
    axes[1].plot(t, u_pred_left, "--", linewidth=2, label="PINN")
    axes[1].set_title("Left boundary: u(0,t)")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("u")
    axes[1].legend()

    # -------------------------
    # Right boundary
    # -------------------------
    x_right = np.ones_like(t) * cfg["x_max"]

    x_torch = torch.tensor(x_right.reshape(-1, 1), dtype=torch.float32, device=device)
    t_torch = torch.tensor(t.reshape(-1, 1), dtype=torch.float32, device=device)

    with torch.no_grad():
        u_pred_right = model(x_torch, t_torch).cpu().numpy().flatten()

    axes[2].plot(t, np.zeros_like(t), linewidth=2, label="Exact")
    axes[2].plot(t, u_pred_right, "--", linewidth=2, label="PINN")
    axes[2].set_title("Right boundary: u(1,t)")
    axes[2].set_xlabel("t")
    axes[2].set_ylabel("u")
    axes[2].legend()

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


# ============================================================
# 14. Visualization module: 3D surface comparison
# ============================================================

def plot_3d_surfaces(model, cfg, save_path=None):
    """
    3D surface comparison:
    left: ground truth
    right: prediction
    """
    x = np.linspace(cfg["x_min"], cfg["x_max"], 81)
    t = np.linspace(cfg["t_min"], cfg["t_max"], 81)
    X, T, U_pred, U_exact, _ = predict_on_grid(model, cfg, 81, 81)

    fig = plt.figure(figsize=(14, 5))

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    surf1 = ax1.plot_surface(X, T, U_exact, cmap="viridis")
    ax1.set_title("Exact solution (3D)")
    ax1.set_xlabel("x")
    ax1.set_ylabel("t")
    ax1.set_zlabel("u")
    fig.colorbar(surf1, ax=ax1, shrink=0.7)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    surf2 = ax2.plot_surface(X, T, U_pred, cmap="viridis")
    ax2.set_title("PINN prediction (3D)")
    ax2.set_xlabel("x")
    ax2.set_ylabel("t")
    ax2.set_zlabel("u")
    fig.colorbar(surf2, ax=ax2, shrink=0.7)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


# ============================================================
# 15. GIF frame generation module
# ============================================================

def save_training_frame(model, cfg, history, stage_name, stage_step, global_iter, frame_path):
    """
    Generate one frame during training for the final GIF.

    Each frame contains:
    1) ground-truth heatmap
    2) current prediction heatmap
    3) current absolute error heatmap
    4) training curves (total loss + relative L2 error)
    """
    nx, nt = cfg["gif_nx"], cfg["gif_nt"]
    X, T, U_pred, U_exact, U_abs_err = predict_on_grid(model, cfg, nx, nt)

    rel_l2 = history["rel_l2"][-1]
    vmin = min(U_pred.min(), U_exact.min())
    vmax = max(U_pred.max(), U_exact.max())

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    im0 = axes[0, 0].imshow(
        U_exact, origin="lower", aspect="auto",
        extent=[cfg["x_min"], cfg["x_max"], cfg["t_min"], cfg["t_max"]],
        vmin=vmin, vmax=vmax
    )
    axes[0, 0].set_title("Exact solution")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("t")
    plt.colorbar(im0, ax=axes[0, 0])

    im1 = axes[0, 1].imshow(
        U_pred, origin="lower", aspect="auto",
        extent=[cfg["x_min"], cfg["x_max"], cfg["t_min"], cfg["t_max"]],
        vmin=vmin, vmax=vmax
    )
    axes[0, 1].set_title("Current PINN prediction")
    axes[0, 1].set_xlabel("x")
    axes[0, 1].set_ylabel("t")
    plt.colorbar(im1, ax=axes[0, 1])

    im2 = axes[1, 0].imshow(
        U_abs_err, origin="lower", aspect="auto",
        extent=[cfg["x_min"], cfg["x_max"], cfg["t_min"], cfg["t_max"]]
    )
    axes[1, 0].set_title("Absolute error")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].set_ylabel("t")
    plt.colorbar(im2, ax=axes[1, 0])

    axes[1, 1].semilogy(history["iter"], history["loss_total"], label="Total loss")
    axes[1, 1].semilogy(history["iter"], history["rel_l2"], label="Rel. L2 error")
    axes[1, 1].set_xlabel("Global iteration")
    axes[1, 1].set_ylabel("Log scale")
    axes[1, 1].set_title("Training curves")
    axes[1, 1].legend()

    fig.suptitle(
        f"Stage: {stage_name} | Step/Epoch: {stage_step} | Global iter: {global_iter} | RelL2: {rel_l2:.3e}",
        fontsize=12
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(frame_path, bbox_inches="tight")
    plt.close(fig)


def build_gif_from_frames(frame_dir, gif_path, duration_ms=250):
    """
    Use Pillow to combine saved PNG frames into a GIF.
    """
    if not PIL_AVAILABLE:
        print("Pillow was not detected, so GIF generation is unavailable.")
        return

    frame_files = sorted([
        os.path.join(frame_dir, f)
        for f in os.listdir(frame_dir)
        if f.endswith(".png")
    ])

    if len(frame_files) == 0:
        print("No GIF frame files were found. Skipping GIF generation.")
        return

    images = [Image.open(f).convert("P", palette=Image.ADAPTIVE) for f in frame_files]
    images[0].save(
        gif_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0
    )
    print(f"Training GIF has been saved to: {gif_path}")


# ============================================================
# 16. Training module (two-stage Adam + LBFGS)
# ============================================================

def initialize_history():
    """
    Initialize the training history dictionary.
    """
    history = {
        "iter": [],
        "stage": [],
        "loss_total": [],
        "loss_pde": [],
        "loss_ic": [],
        "loss_bc": [],
        "rel_l2": [],
        "stage_switch_iter": None
    }
    return history


def record_history(history, global_iter, stage_name, loss_dict, rel_l2):
    """
    Record one training state.
    """
    history["iter"].append(global_iter)
    history["stage"].append(stage_name)
    history["loss_total"].append(loss_dict["loss_total"])
    history["loss_pde"].append(loss_dict["loss_pde"])
    history["loss_ic"].append(loss_dict["loss_ic"])
    history["loss_bc"].append(loss_dict["loss_bc"])
    history["rel_l2"].append(rel_l2)


def train_with_adam(model, data, cfg, history, start_global_iter=0):
    """
    Stage 1: Adam training
    Advantages: robust and easy to get started
    Often used to move the PINN from random initialization
    into a better region first
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["adam_lr"])
    model.train()

    global_iter = start_global_iter
    t0 = time.time()

    for epoch in range(1, cfg["adam_epochs"] + 1):
        optimizer.zero_grad()

        losses = compute_losses(model, data, cfg)
        losses["loss_total"].backward()
        optimizer.step()

        # Convert to scalars and record
        loss_dict = scalarize_losses(losses)
        rel_l2 = relative_l2_error(model, cfg)

        global_iter += 1
        record_history(history, global_iter, "Adam", loss_dict, rel_l2)

        # Log printing
        if epoch == 1 or epoch % cfg["print_every_adam"] == 0 or epoch == cfg["adam_epochs"]:
            elapsed = time.time() - t0
            print(
                f"[Adam] Epoch {epoch:5d}/{cfg['adam_epochs']} | "
                f"Total {loss_dict['loss_total']:.3e} | "
                f"PDE {loss_dict['loss_pde']:.3e} | "
                f"IC {loss_dict['loss_ic']:.3e} | "
                f"BC {loss_dict['loss_bc']:.3e} | "
                f"RelL2 {rel_l2:.3e} | "
                f"Time {elapsed:.1f}s"
            )

        # GIF frame
        if cfg["make_gif"]:
            need_frame = (
                epoch == 1 or
                epoch % cfg["gif_every_adam"] == 0 or
                epoch == cfg["adam_epochs"]
            )
            if need_frame:
                frame_path = os.path.join(FRAME_DIR, f"frame_{global_iter:06d}.png")
                save_training_frame(model, cfg, history, "Adam", epoch, global_iter, frame_path)

    return global_iter


def train_with_lbfgs(model, data, cfg, history, start_global_iter=0):
    """
    Stage 2: LBFGS training
    Advantage: in PINNs, it can often further refine the solution
    and improve accuracy

    Here we use the form of "outer step loop + inner closure",
    which is more suitable for:
    1) logging
    2) training visualization
    3) GIF generation
    """
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=cfg["lbfgs_lr"],
        max_iter=cfg["lbfgs_max_iter"],
        history_size=cfg["lbfgs_history_size"],
        line_search_fn="strong_wolfe"
    )

    model.train()
    global_iter = start_global_iter
    t0 = time.time()

    for step in range(1, cfg["lbfgs_steps"] + 1):
        def closure():
            optimizer.zero_grad()
            losses = compute_losses(model, data, cfg)
            losses["loss_total"].backward()
            return losses["loss_total"]

        optimizer.step(closure)

        # Note: after each LBFGS step, re-evaluate the current loss
        current_losses = compute_losses(model, data, cfg)
        loss_dict = scalarize_losses(current_losses)
        rel_l2 = relative_l2_error(model, cfg)

        global_iter += 1
        record_history(history, global_iter, "LBFGS", loss_dict, rel_l2)

        if step == 1 or step % cfg["print_every_lbfgs"] == 0 or step == cfg["lbfgs_steps"]:
            elapsed = time.time() - t0
            print(
                f"[LBFGS] Step {step:4d}/{cfg['lbfgs_steps']} | "
                f"Total {loss_dict['loss_total']:.3e} | "
                f"PDE {loss_dict['loss_pde']:.3e} | "
                f"IC {loss_dict['loss_ic']:.3e} | "
                f"BC {loss_dict['loss_bc']:.3e} | "
                f"RelL2 {rel_l2:.3e} | "
                f"Time {elapsed:.1f}s"
            )

        # GIF frame
        if cfg["make_gif"]:
            need_frame = (
                step == 1 or
                step % cfg["gif_every_lbfgs"] == 0 or
                step == cfg["lbfgs_steps"]
            )
            if need_frame:
                frame_path = os.path.join(FRAME_DIR, f"frame_{global_iter:06d}.png")
                save_training_frame(model, cfg, history, "LBFGS", step, global_iter, frame_path)

    return global_iter


def train_pinn_two_stage(model, data, cfg):
    """
    Overall training workflow:
    1) Adam pretraining
    2) LBFGS refinement
    """
    history = initialize_history()

    # If GIF is needed, save one frame for the untrained state first
    if cfg["make_gif"]:
        initial_rel = relative_l2_error(model, cfg)
        initial_losses = scalarize_losses(compute_losses(model, data, cfg))
        record_history(history, 0, "Init", initial_losses, initial_rel)
        frame_path = os.path.join(FRAME_DIR, "frame_000000.png")
        save_training_frame(model, cfg, history, "Init", 0, 0, frame_path)

        # Clear the initialization record so it does not affect the formal curves
        history = initialize_history()

    # Stage 1: Adam
    global_iter = train_with_adam(model, data, cfg, history, start_global_iter=0)

    # Record the Adam / LBFGS boundary
    history["stage_switch_iter"] = global_iter

    # Stage 2: LBFGS
    global_iter = train_with_lbfgs(model, data, cfg, history, start_global_iter=global_iter)

    return history


# ============================================================
# 17. Final evaluation and summary module
# ============================================================

def print_final_metrics(model, cfg):
    """
    Print the final error metrics.
    """
    X, T, U_pred, U_exact, U_abs_err = predict_on_grid(model, cfg, cfg["eval_nx"], cfg["eval_nt"])
    _, _, R = residual_on_grid(model, cfg, cfg["eval_nx"], cfg["eval_nt"])

    rel_l2 = np.linalg.norm(U_pred - U_exact) / (np.linalg.norm(U_exact) + 1e-12)
    mae = np.mean(np.abs(U_pred - U_exact))
    rmse = np.sqrt(np.mean((U_pred - U_exact) ** 2))
    max_err = np.max(np.abs(U_pred - U_exact))
    residual_rms = np.sqrt(np.mean(R ** 2))

    print("\n================ Final evaluation results ================")
    print(f"Relative L2 error : {rel_l2:.6e}")
    print(f"MAE               : {mae:.6e}")
    print(f"RMSE              : {rmse:.6e}")
    print(f"Max abs error     : {max_err:.6e}")
    print(f"Residual RMS      : {residual_rms:.6e}")
    print("==========================================================")


# ============================================================
# 18. Main program module
# ============================================================

if __name__ == "__main__":
    # --------------------------------------------------------
    # A. Clear old GIF frames (to avoid duplication)
    # --------------------------------------------------------
    if os.path.exists(FRAME_DIR):
        shutil.rmtree(FRAME_DIR)
    os.makedirs(FRAME_DIR, exist_ok=True)

    # --------------------------------------------------------
    # B. Sample training points
    # --------------------------------------------------------
    data = sample_training_points(config)

    # Visualize training points
    plot_training_points(
        data, config,
        save_path=os.path.join(OUTPUT_DIR, "01_training_points.png")
    )

    # --------------------------------------------------------
    # C. Create the model
    # --------------------------------------------------------
    lb = [config["x_min"], config["t_min"]]
    ub = [config["x_max"], config["t_max"]]
    model = PINN(config["layers"], lb, ub).to(device)

    print("\nThe network architecture is:")
    print(model)

    # --------------------------------------------------------
    # D. Start two-stage training
    # --------------------------------------------------------
    print("\nStarting PINN training (two-stage Adam + LBFGS)...")
    t_start = time.time()

    history = train_pinn_two_stage(model, data, config)

    total_time = time.time() - t_start
    print(f"\nTotal training time: {total_time:.2f} seconds")

    # --------------------------------------------------------
    # E. Visualize training history
    # --------------------------------------------------------
    plot_training_history(
        history,
        save_path=os.path.join(OUTPUT_DIR, "02_training_history.png")
    )

    # --------------------------------------------------------
    # F. Final error metrics
    # --------------------------------------------------------
    print_final_metrics(model, config)

    # --------------------------------------------------------
    # G. Final heatmaps
    # --------------------------------------------------------
    plot_final_heatmaps(
        model, config,
        save_path=os.path.join(OUTPUT_DIR, "03_final_heatmaps.png")
    )

    # --------------------------------------------------------
    # H. Time-slice plots
    # --------------------------------------------------------
    plot_time_slices(
        model, config,
        time_slices=[0.0, 0.25, 0.5, 0.75, 1.0],
        save_path=os.path.join(OUTPUT_DIR, "04_time_slices.png")
    )

    # --------------------------------------------------------
    # I. Initial/boundary condition check plots
    # --------------------------------------------------------
    plot_ic_bc_check(
        model, config,
        save_path=os.path.join(OUTPUT_DIR, "05_ic_bc_check.png")
    )

    # --------------------------------------------------------
    # J. 3D surface comparison plots
    # --------------------------------------------------------
    plot_3d_surfaces(
        model, config,
        save_path=os.path.join(OUTPUT_DIR, "06_3d_surfaces.png")
    )

    # --------------------------------------------------------
    # K. Extra plot: error histogram
    # --------------------------------------------------------
    _, _, U_pred, U_exact, U_abs_err = predict_on_grid(model, config, config["eval_nx"], config["eval_nt"])
    plt.figure(figsize=(7, 4.5))
    plt.hist(U_abs_err.reshape(-1), bins=50)
    plt.xlabel("Absolute error")
    plt.ylabel("Count")
    plt.title("Histogram of absolute errors")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "07_error_histogram.png"), bbox_inches="tight")
    plt.show()

    # --------------------------------------------------------
    # L. Extra plot: PDE residual histogram
    # --------------------------------------------------------
    _, _, R = residual_on_grid(model, config, config["eval_nx"], config["eval_nt"])
    plt.figure(figsize=(7, 4.5))
    plt.hist(np.abs(R).reshape(-1), bins=50)
    plt.xlabel("Absolute PDE residual")
    plt.ylabel("Count")
    plt.title("Histogram of absolute PDE residuals")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "08_residual_histogram.png"), bbox_inches="tight")
    plt.show()

    # --------------------------------------------------------
    # M. Generate GIF
    # --------------------------------------------------------
    if config["make_gif"]:
        gif_path = os.path.join(OUTPUT_DIR, "09_training_process.gif")
        build_gif_from_frames(
            FRAME_DIR,
            gif_path,
            duration_ms=config["gif_duration_ms"]
        )

    print(f"\nAll results have been saved to the folder: {OUTPUT_DIR}")
