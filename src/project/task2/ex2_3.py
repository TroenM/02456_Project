import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from routines.task2.analytical import Analytical
from routines.task2.singleLayerFNN import SingleLayerFNN
from project.task2.ex2_2 import train_loop

torch.manual_seed(42)

# Model parameters
HIDDEN_SIZE = 128
EPOCHS_ADAM = 0
EPOCHS_LBFGS = 10000

LR_ADAM = 5e-2
LR_LBFGS = 3e-2

# Physical Constants
m = torch.tensor([1.0])
mu = torch.tensor([5.0])
k = torch.tensor([500.0])

# Modified loss function with some physics
_loss_data_fn = nn.MSELoss()
def loss_fn(input, target):
    loss_data = _loss_data_fn(input, target)

    return loss_data


if __name__ == "__main__":
    model = SingleLayerFNN(HIDDEN_SIZE)
    analytical_sol = Analytical(m, mu, k)

    # Define 10 points on (0, 0.5)
    t_train = torch.linspace(0.0, 0.5, 12)[1:-2][:, None] # Unsqueezed for one t -> x mapping per run
    x_train = analytical_sol(t_train)

    loss_history = train_loop(t_train, x_train, model,
                              loss_fn = loss_fn,
                              lr_adam = LR_ADAM,
                              lr_lbfgs = LR_LBFGS,
                              epochs_adam = EPOCHS_ADAM,
                              epochs_lbfgs = EPOCHS_LBFGS,
                              )


    # Plotting 
    t_eval = torch.linspace(0, 1, 100)[:, None]
    t_extrap = torch.linspace(0.5, 1, 12)

    fig, ax = plt.subplots(2, 1, figsize = (10, 5))

    ax[0].plot(t_eval, model(t_eval).detach(), label = "NN")
    ax[0].plot(t_train, analytical_sol(t_train), marker = ".", linestyle = "", label = "Training data")
    ax[0].plot(t_extrap, analytical_sol(t_extrap), marker = ".", linestyle = "", label = "Extrapolation Target")
    ax[0].set_title("Prediction")
    ax[0].legend()
    ax[0].grid()
    ax[0].set_xlabel("t")
    ax[0].set_ylabel("x(t)")

    mask = loss_history["loss"] > 0
    ax[1].semilogy(loss_history["loss"][mask], label = "Loss")
    ax[1].vlines(EPOCHS_ADAM, loss_history["loss"].min(), loss_history["loss"].max(), 
                 color = "gray", linestyle = "--", label = "Switch to L-BFGS")
    ax[1].grid()
    ax[1].legend()
    ax[1].set_title("Loss history")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Loss")

    fig.tight_layout()
    # fig.savefig("./figures/task2/ex2_3.png", dpi = 500)
    plt.show()
