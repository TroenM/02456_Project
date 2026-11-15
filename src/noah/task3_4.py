from routines.task3.analytical import analytical
from project.task3.ex33 import pinn, train_loop, L, T, device

import torch
import matplotlib.pyplot as plt


def train():
    train_loop(pinn)
    return pinn


def plot_prediction(model, t_max, nt=100, nx=200) -> list[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    t_nodes = torch.linspace(0, t_max, nt, device=device)
    x_nodes = torch.linspace(0, L, nx, device=device)
    t_grid, x_grid = torch.meshgrid(t_nodes, x_nodes, indexing="ij")
    t = t_grid.flatten().unsqueeze(-1)
    x = x_grid.flatten().unsqueeze(-1)
    a = torch.ones_like(t)

    with torch.no_grad():
        pred = model(t, x, a).reshape(nt, nx).cpu()
    exact = analytical(t, x, a).reshape(nt, nx).cpu()

    return [t_grid, x_grid], [pred, exact]


if __name__ == '__main__':
    # Train with params from ex33.py
    pinn = train()

    # Predict outside T_train
    [t_grid, x_grid], [pred, exact] = plot_prediction(model=pinn, t_max=T + 4*T)

    # Plotting
    fig, ax = plt.subplot_mosaic([[0, 0, 1, 1], ['.', 2, 2, '.']], figsize=(12, 8))
    Ts, Xs = t_grid.cpu(), x_grid.cpu()

    analyt = ax[0].contourf(Xs, Ts, exact)
    ax[0].axhline(T, color='k', linestyle='--')
    ax[0].set_title('Analytical Solution')
    ax[0].set_xlabel('x')
    ax[0].set_ylabel('t')
    plt.colorbar(analyt)

    predic = ax[1].contourf(Xs, Ts, pred)
    ax[1].axhline(T, color='k', linestyle='--')
    ax[1].set_title('Prediction')
    ax[1].set_xlabel('x')
    ax[1].set_ylabel('t')
    plt.colorbar(predic)

    err = ax[2].contourf(Xs, Ts, (pred - exact).abs())
    ax[2].axhline(T, color='k', linestyle='--')
    ax[2].set_title('Absolute Error (FNN(t,x) - u(t,x))')
    ax[2].set_xlabel('x')
    ax[2].set_ylabel('t')
    plt.colorbar(err)

    fig.tight_layout()
    plt.show()

