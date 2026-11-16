import torch
from torch import nn, optim
import matplotlib.pyplot as plt
import numpy as np
import os
import subprocess
import sys
from pathlib import Path
DTYPE = torch.float64

# Soft-IC PINN results produced by marius/task2_3_newBFGS.py (it saves relative to the repo root)
REPO_ROOT = Path(__file__).resolve().parents[2]
SOFT_IC_RESULTS = REPO_ROOT / "src/marius/results/task2_5_results.npz"

# Functions
from marius.task2_3_newBFGS import forward_and_derivatives, calc_derevatives
# PDE variables
from marius.task2_3_newBFGS import t_domain, t_eval, mu, m, k, true_sol, delta, omega
# PINN variables
from marius.task2_3_newBFGS import train_targets, model, train_points, lambda_phys

# Optimizer and loss history
num_epochs = 200000
optimizer = optim.LBFGS(
    model.parameters(), 
    lr=1,#e-3, 
    max_iter=1,  # one iteration per step() so we can log the accepted loss each epoch
    max_eval=100,  # per step(); default (max_iter*5//4 = 1) would leave the line search no trials
    tolerance_change=1e-10, 
    tolerance_grad=1e-10,
    line_search_fn='strong_wolfe',
    history_size=50)
LOSS = []
LOSS_PHYS = []
LOSS_DATA = []
# Every closure evaluation (incl. line-search trial points): (loss, L_data, L_phys)
EVALS = []
_gradients_verified = False


# Loss with hard IC: x = 1 + t^2 * N
def hard_ic_loss():
    x, x_dot, x_dotdot, *_ = forward_and_derivatives(t_domain, model)
    tp = t_domain.T
    x, x_dot, x_dotdot = (1 + tp**2 * x,
                          2*tp*x + tp**2 * x_dot,
                          2*x + 4*tp*x_dot + tp**2 * x_dotdot)
    L_phys = (x_dotdot + mu/m * x_dot + k/m * x).square().mean()

    x_data, *_ = forward_and_derivatives(train_points, model)
    x_data = 1 + train_points.T**2 * x_data
    L_data = (x_data - train_targets.T).square().mean()

    return L_data + lambda_phys * L_phys


def verify_gradients(model, grad_W1, grad_W2, grad_b1, grad_b2, eps=1e-5):
    parameters = [model.net[0].weight, model.net[2].weight, model.net[0].bias, model.net[2].bias]
    analytical_grads = [grad_W1, grad_W2, grad_b1, grad_b2]
    names = ["W1", "W2", "b1", "b2"]

    for name, theta, analytical_grad in zip(names, parameters, analytical_grads):
        theta_flat = theta.flatten()
        grad_flat = analytical_grad.flatten()
        max_abs_error = 0.0

        for i in range(len(theta_flat)):
            original = theta_flat[i].detach().clone()
            try:
                with torch.no_grad():
                    theta_flat[i].copy_(original + eps)
                    loss_plus = hard_ic_loss().item()
                    theta_flat[i].copy_(original - eps)
                    loss_minus = hard_ic_loss().item()
            finally:
                with torch.no_grad():
                    theta_flat[i].copy_(original)

            finite_difference = (loss_plus - loss_minus) / (2 * eps)
            max_abs_error = max(max_abs_error, abs(grad_flat[i].item() - finite_difference))

        print(f"{name}: max absolute gradient error = {max_abs_error:.3e}")


@torch.no_grad()
def closure():
    global _gradients_verified
    # if epoch > num_epochs //2:
    #     lambda_phys += 1/(num_epochs //2)

    ################
    # Forward pass #
    ################
    # Physics loss
    x_phys, x_dot_phys, x_dotdot_phys, z_phys, h_phys, sech2_phys = forward_and_derivatives(t_domain, model)
    # Hard IC: x = 1 + t^2 * N
    tp = t_domain.T
    x_phys, x_dot_phys, x_dotdot_phys = (1 + tp**2 * x_phys,
                                         2*tp*x_phys + tp**2 * x_dot_phys,
                                         2*x_phys + 4*tp*x_dot_phys + tp**2 * x_dotdot_phys)
    
    residual = (x_dotdot_phys + mu/m * x_dot_phys + k/m * x_phys) #Scaled by (m/k)
    L_phys = residual.square().mean()  

    # Data loss
    x_data, x_dot_data, x_dotdot_data, z_data, h_data, sech2_data = forward_and_derivatives(train_points, model)
    x_data = 1 + train_points.T**2 * x_data  # Hard IC
    L_data = (x_data - train_targets.T).square().mean()

    # OUTCOMMENTED ------ 
    # IC loss
    # t_IC = torch.zeros((1,1), dtype=t_domain.dtype, device=t_domain.device)
    # x_IC, x_dot_IC, x_dotdot_IC, z_IC, h_IC, sech2_IC = forward_and_derivatives(t_IC, model)
    # L_IC = (x_IC - 1).square().mean() + (x_dot_IC).square().mean()
    # -------------------

    loss = L_data + lambda_phys * L_phys
    # Logged per evaluation; the training loop picks out one value per epoch
    EVALS.append((loss.item(), L_data.item(), L_phys.item()))

    ################
    # Derevatives ##
    ################

    # Get weights and biases
    W1 = model.net[0].weight
    b1 = model.net[0].bias
    W2 = model.net[2].weight
    b2 = model.net[2].bias

    # Calculate individual derevatives (using table)
    # Phys loss
    phys_table = calc_derevatives(t_domain, W1, b1, W2, b2, h_phys)
    # Hard IC: chain rule through x = 1 + t^2 * N
    for p in ["W1", "b1", "W2", "b2"]:
        dN, dNd, dNdd = phys_table[f"dx_d{p}"], phys_table[f"dx_dot_d{p}"], phys_table[f"dx_dotdot_d{p}"]
        phys_table[f"dx_d{p}"]        = tp**2 * dN
        phys_table[f"dx_dot_d{p}"]    = 2*tp*dN + tp**2 * dNd
        phys_table[f"dx_dotdot_d{p}"] = 2*dN + 4*tp*dNd + tp**2 * dNdd
    physs_dW1 = 2/len(t_domain) * (residual * (phys_table["dx_dotdot_dW1"] + mu/m*phys_table["dx_dot_dW1"] + k/m*phys_table["dx_dW1"])).sum(dim=1, keepdim=True)
    physs_dW2 = 2/len(t_domain) * (residual * (phys_table["dx_dotdot_dW2"] + mu/m*phys_table["dx_dot_dW2"] + k/m*phys_table["dx_dW2"])).sum(dim=1, keepdim=True).T
    physs_db1 = 2/len(t_domain) * (residual * (phys_table["dx_dotdot_db1"] + mu/m*phys_table["dx_dot_db1"] + k/m*phys_table["dx_db1"])).sum(dim=1, keepdim=True)
    physs_db2 = 2/len(t_domain) * (residual * (phys_table["dx_dotdot_db2"] + mu/m*phys_table["dx_dot_db2"] + k/m*phys_table["dx_db2"])).sum(dim=1, keepdim=True)

    # Data loss
    data_table = calc_derevatives(train_points, W1, b1, W2, b2, h_data)
    for p in ["W1", "b1", "W2", "b2"]:  # Hard IC
        data_table[f"dx_d{p}"] = train_points.T**2 * data_table[f"dx_d{p}"]
    data_dW1 = 2/len(train_points) * ((x_data - train_targets.T) * data_table["dx_dW1"]).sum(dim=1, keepdim=True)
    data_dW2 = 2/len(train_points) * ((x_data - train_targets.T) * data_table["dx_dW2"]).sum(dim=1, keepdim=True).T
    data_db1 = 2/len(train_points) * ((x_data - train_targets.T) * data_table["dx_db1"]).sum(dim=1, keepdim=True)
    data_db2 = 2/len(train_points) * ((x_data - train_targets.T) * data_table["dx_db2"]).sum(dim=1, keepdim=True)

    # OUTCOMMENTED ------ 
    # IC loss
    # IC_table = calc_derevatives(t_IC, W1, b1, W2, b2, h_IC)
    # IC_dW1 = 2 * (x_IC - 1) * IC_table["dx_dW1"] + 2 * x_dot_IC * IC_table["dx_dot_dW1"]
    # IC_dW2 = (2 * (x_IC - 1) * IC_table["dx_dW2"] + 2 * x_dot_IC * IC_table["dx_dot_dW2"]).T
    # IC_db1 = 2 * (x_IC - 1) * IC_table["dx_db1"] + 2 * x_dot_IC * IC_table["dx_dot_db1"]
    # IC_db2 = 2 * (x_IC - 1) * IC_table["dx_db2"] + 2 * x_dot_IC * IC_table["dx_dot_db2"]
    # -------------------

    # Calculate gradients
    grad_W1 = data_dW1 + lambda_phys * physs_dW1
    grad_W2 = data_dW2 + lambda_phys * physs_dW2
    grad_b1 = (data_db1 + lambda_phys * physs_db1).squeeze()
    grad_b2 = (data_db2 + lambda_phys * physs_db2).squeeze()

    #####################
    # Optimizer step.  ##
    #####################

    if not _gradients_verified:
        verify_gradients(model, grad_W1, grad_W2, grad_b1, grad_b2)
        _gradients_verified = True

    optimizer.zero_grad(set_to_none=True)

    manual_grads = [
        grad_W1,
        grad_b1.reshape_as(b1),
        grad_W2,
        grad_b2.reshape_as(b2),
    ]

    for param, grad in zip(model.parameters(), manual_grads):
        param.grad = grad.detach().clone()

    return loss


if __name__ == '__main__':
    print(f"Starting training loop")

    def log_epoch(eval_idx):
        l, ld, lp = EVALS[eval_idx]
        LOSS.append(l)
        LOSS_DATA.append(ld)
        LOSS_PHYS.append(lp)

    for epoch in range(num_epochs):
        start = len(EVALS)
        n_before = optimizer.state[model.net[0].weight].get("n_iter", 0)
        optimizer.step(closure)
        # The first evaluation of each step() is at the current parameters, i.e. the
        # point accepted by the previous iteration's line search -> loss after `epoch` iterations.
        log_epoch(start)

        if (epoch % 200) == 0:
            print(f"epoch: {epoch}, loss: {LOSS[-1]}")
            with torch.no_grad():
                u_pred = (1 + t_eval**2 * model(t_eval)).cpu().numpy()
                plt.clf()
                plt.plot(t_eval.cpu(), true_sol.cpu(), "--", color="black",alpha=0.7, label="true solution")
                plt.plot(t_eval.cpu(), u_pred, label="prediction")
                plt.plot(train_points.cpu(), train_targets.cpu(), "o", label="data points")
                plt.legend()
                plt.ylim((-5,5))
                plt.pause(0.005)

        # LBFGS's own stopping criteria only end the current step(), so check them here
        if optimizer.state[model.net[0].weight]["n_iter"] == n_before:
            # step() returned before iterating: parameters didn't move, LOSS[-1] is final
            print(f"Converged (tolerance_grad) at epoch {epoch}")
            break
        if epoch > 0 and abs(LOSS[-1] - LOSS[-2]) < optimizer.defaults["tolerance_change"]:
            print(f"Converged (tolerance_change) at epoch {epoch}")
            closure()
            log_epoch(-1)
            break
    else:
        # Record the loss at the final accepted point
        closure()
        log_epoch(-1)

    # Soft-IC PINN from task2_3_newBFGS: trained in a separate process so it gets its own
    # model object (task2_7 imports and trains the module-level `model` from that file).
    # Delete the .npz to retrain it.
    if not SOFT_IC_RESULTS.exists():
        print("Training soft-IC PINN (marius/task2_3_newBFGS.py) in a subprocess ...")
        subprocess.run(
            [sys.executable, "-m", "marius.task2_3_newBFGS"],
            check=True,
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "MPLBACKEND": "Agg"},
        )
    soft_pred = torch.from_numpy(np.load(SOFT_IC_RESULTS)["prediction"])  # (500, 1)

    with torch.no_grad():
        # Hard-IC model evaluated on t_eval (t_eval[0] == 0)
        N, N_dot, *_ = forward_and_derivatives(t_eval, model)        # (1, 500)
        tt = t_eval.T
        x_pred     = (1 + tt**2 * N).T                                # (500, 1)
        x_dot_pred = (2*tt*N + tt**2 * N_dot).T

        # True velocity: d/dt [e^{-delta t} 2A cos(phi + omega t)]
        phi = torch.arctan(-delta/omega)
        A = 1 / (2*torch.cos(phi))
        x_dot_true = 2*A*torch.exp(-delta*t_eval) * (-delta*torch.cos(phi + omega*t_eval)
                                                     - omega*torch.sin(phi + omega*t_eval))

        print("Initial condition check (t = 0):")
        print(f"  x(0):     PINN = {x_pred[0].item():.10f}   true = {true_sol[0].item():.10f}   |err| = {abs(x_pred[0]-true_sol[0]).item():.2e}")
        print(f"  x_dot(0): PINN = {x_dot_pred[0].item():.10f}   true = {x_dot_true[0].item():.10f}   |err| = {abs(x_dot_pred[0]-x_dot_true[0]).item():.2e}")

        plt.clf()

        fig, ax = plt.subplots(2, 2, figsize=(15, 8))

        ax[0,0].plot(t_eval.cpu(), true_sol.cpu(), "--", color="black",alpha=1, label="true solution")
        ax[0,0].plot(t_eval.cpu(), x_pred.cpu(),alpha=0.7, label="prediction")
        ax[0,0].plot(train_points.cpu(), train_targets.cpu(), "o", label="data points")
        ax[0,0].legend()
        ax[0,0].set_title(f"Hard IC Prediction")
        ax[0,0].set_ylim((-1.5,1.5))
        ax[0,0].set_xlabel("t")
        ax[0,0].set_ylabel("x")

        ax[0,1].semilogy(LOSS, label="loss", color='tab:blue')
        ax[0,1].semilogy(LOSS_DATA, label="loss data", color='tab:orange')
        ax[0,1].semilogy(LOSS_PHYS, label="loss phys", color='tab:red')
        ax[0,1].legend()
        ax[0,1].grid()
        ax[0,1].set_title(f"Hard IC Loss")
        ax[0,1].set_xlabel("epoch")

        abs_err = (x_pred - true_sol).abs().cpu()
        ax[1,0].semilogy(t_eval.cpu(), abs_err, color="tab:green", label="Absolute error")
        ax[1,0].legend()
        ax[1,0].grid(True, which="both", alpha=0.3)
        ax[1,0].set_title(f"Hard IC: max err = {abs_err.max().item():.2e}")
        ax[1,0].set_xlabel("t")
        ax[1,0].set_ylabel(r"$|x_{PINN} - x_{true}|$")

        abs_err_soft = (soft_pred - true_sol).abs().cpu()
        ax[1,1].semilogy(t_eval.cpu(), abs_err_soft, color="tab:purple", label="Absolute error")
        ax[1,1].legend()
        ax[1,1].grid(True, which="both", alpha=0.3)
        ax[1,1].set_title(f"Soft IC: max err = {abs_err_soft.max().item():.2e}")
        ax[1,1].set_xlabel("t")
        ax[1,1].set_ylabel(r"$|x_{PINN} - x_{true}|$")
        ax[1,1].sharey(ax[1,0])  # same y-scale so the two errors are directly comparable

        print('Done baby')
        fig.tight_layout()
        plt.show()