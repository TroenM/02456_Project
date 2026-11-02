import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from routines.task2.analytical import Analytical
from routines.task2.singleLayerFNN import SingleLayerFNN

torch.manual_seed(42)

# Model parameters
HIDDEN_SIZE = 128
EPOCHS_ADAM = 500
EPOCHS_LBFGS = 2000

LR_ADAM = 5e-2
LR_LBFGS = 3e-2

# Physical Constant
m = torch.tensor([1.0])
mu = torch.tensor([5.0])
k = torch.tensor([500.0])

analytical_sol = Analytical(m, mu, k)

# Loss function
loss_fn = nn.MSELoss()

# Define training loop
def train(input: torch.tensor, target: torch.tensor, model: SingleLayerFNN):
    lbfgs = torch.optim.LBFGS(model.parameters(), lr = LR_LBFGS, 
                              max_iter=EPOCHS_LBFGS,
                              tolerance_change=1e-14,
                              tolerance_grad=1e-14)
    adam = torch.optim.Adam(model.parameters(), lr = LR_ADAM)

    loss_history = {}
    loss_history["loss"] = torch.zeros(EPOCHS_ADAM + EPOCHS_LBFGS)

    print("Starting ADAM epochs ... ")
    for epoch in range(EPOCHS_ADAM):
        adam.zero_grad()
        pred = model(input)
        loss = loss_fn(pred, target)

        loss_history["loss"][epoch] = loss.item()

        if (epoch % 50) == 0:
            print(f"Epoch: {epoch}, Loss: {loss.item():.4e}", end = "\r")

        loss.backward()
        adam.step()

    
    print("Switching to L-BFGS")

    def closure():
        lbfgs.zero_grad()
        pred = model(input)
        loss = loss_fn(pred, target)

        epoch = lbfgs.state_dict()['state'][0]['n_iter']
        if (epoch % 10) == 0:
            print(f"Epoch: {epoch}, Loss: {loss.item():.4e}", end = "\r")

        loss_history["loss"][epoch + EPOCHS_ADAM] = loss.item()
        loss.backward()

        return loss

    lbfgs.step(closure)

    return loss_history

if __name__ == "__main__":
    # Define 10 points on (0, 0.5)
    t_train = torch.linspace(0.0, 0.5, 12)[1:-2][:, None] # Unsqueezed for one t -> x mapping per run
    x = analytical_sol(t_train)

    # train the model
    model = SingleLayerFNN(HIDDEN_SIZE)
    model.train()
    loss_history = train(t_train, x, model)
    model.eval()

    fig, ax = plt.subplots(2, 1, figsize = (10, 5))


    # Plotting 
    t_eval = torch.linspace(0, 1, 100)[:, None]
    ax[0].plot(t_eval, model(t_eval).detach(), label = "NN")
    ax[0].plot(t_train, analytical_sol(t_train), marker = ".", linestyle = "", label = "Training data")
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
    fig.savefig("./figures/task2/ex2_2.png", dpi = 500)
    plt.show()












