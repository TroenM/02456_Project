from torch import tensor, Tensor, sin, exp, pi

def analytical(t: Tensor, x: Tensor, alpha: float | Tensor) -> Tensor:
    if type(alpha) != Tensor:
        alpha = tensor([alpha])

    L = x.max()

    return sin(pi*x/L) * exp(-alpha * (pi/L)**2 * t)

def intial_condition(x: Tensor, L: float) -> Tensor:
    return sin(pi * x/L)


if __name__ == "__main__":
    # Plot for task 3.1
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    alpha = 1
    x_eval = torch.linspace(0,10,200)
    t_eval = torch.linspace(0,10,200)
    x_grid,t_grid = torch.meshgrid(x_eval, t_eval)
    z = analytical(t_grid, x_grid, alpha)
    x_traj = [1,2,5,6,7]
    x_traj_idx = []
    for x in x_traj:
        x_traj_idx.append((np.abs(x_eval - x)).argmin())

    # Plot
    fig, ax = plt.subplots(1,2)
    fontsize = 20
    cont = ax[0].contourf(x_grid, t_grid, z, levels=100)
    colors = ["lightgreen","red", "blue", "mediumorchid", "violet"]
    for i,x_idx in enumerate(x_traj_idx):
        ax[0].axvline(x=x_eval[x_idx], linestyle="--",color=colors[i], alpha=0.9)
        ax[1].plot(t_eval, z[x_idx, :], label=f"x={x_eval[x_idx]:.1f}",color=colors[i])
    ax[0].set_xlabel("x", fontsize=fontsize)
    ax[0].set_ylabel("t", fontsize=fontsize)
    ax[0].set_title("Analytical solution", fontsize=fontsize)
    fig.colorbar(cont)

    ax[1].legend(fontsize=fontsize)
    ax[1].set_xlabel("t", fontsize=fontsize)
    ax[1].set_title("Different trajectories", fontsize=fontsize)

    fig.tight_layout()
    plt.show()
