from routines.task3.fnn import FNN
from routines.task3.fnn_encoded import EncodedFNN
from routines.task3.analytical import analytical, intial_condition

import torch
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else torch.accelerator.current_accelerator()
print("Using device: ", device)

torch.manual_seed(42)

# PINN architecture
NUM_LAYERS = 1
HIDDEN_SIZE = 128
NUM_MODES = 10

# Training paramerters
LAMBDA_IC = torch.tensor([10.0], device=device)
LAMBDA_BC = torch.tensor([10.0], device=device)

EPOCHS_ADAM = 200
EPOCHS_LBFGS = 200

LR_ADAM = 5e-4
LR_LBFGS = 1e-3

TOL_CHANGE = 1e-14 #LBFGS residuel change tolerance (set these low to avoid LBFGS stopping early)
TOL_GRAD = 1e-14 # LBFGS solution gradient tolerance

# Physical constants
L = 10.0  # Domain length
T = 3.0 # Max time step

# Discretization
NT = 50 # Number of t nodes
NX = 50 # Number of x nodes
t_nodes = torch.linspace(0, T, NT, requires_grad = True, device=device)
x_nodes = torch.linspace(0, L, NX, requires_grad = True, device=device)
t_grid, x_grid = torch.meshgrid(t_nodes, x_nodes, indexing="ij")

t = t_grid.flatten().unsqueeze(-1)
x = x_grid.flatten().unsqueeze(-1)
alpha = torch.ones_like(t)

x_in = torch.zeros_like(t)
x_out = torch.ones_like(t) * L 
t_ic = torch.zeros_like(x)

# Model defition
# pinn = FNN(NUM_LAYERS, HIDDEN_SIZE)
pinn = EncodedFNN(NUM_LAYERS, HIDDEN_SIZE, NUM_MODES, L)
pinn.to(device)
try:
    pinn.encoder.to(device)
except:
    pass


# Loss terms
def _loss_pde(t: torch.Tensor, x: torch.Tensor, alpha: torch.Tensor, model: FNN) -> torch.Tensor:
    """
    Computes physical loss of 1.d Heat equation

    df/dt - alpah d^2f/dx^2 = 0

    params
    ---
    t: time tensor
    x: spatial tensor
    alpha: Diffusive coefficient
    model: Pinn(t, x, alpha)
    """

    pred = model(t, x, alpha)

    dt = torch.autograd.grad(pred, t, torch.ones_like(pred), retain_graph=True, create_graph=True)[0]
    dx = torch.autograd.grad(pred, x, torch.ones_like(pred), retain_graph=True, create_graph=True)[0]
    dxx = torch.autograd.grad(dx, x, torch.ones_like(dx), retain_graph=True, create_graph=True)[0]

    L_pde = torch.mean((dt - alpha * dxx)**2)
    return L_pde

def _loss_bc(t: torch.Tensor, alpha: torch.Tensor, model: FNN) -> torch.Tensor:
    """
    Computes the boundary condition loss

    params
    ---
    t: time tensor
    alpha: Diffusive coefficient
    model: PINN(t, x, alpha)
    """

    pred_in = model(t, x_in, alpha)
    pred_out = model(t, x_out, alpha)

    L_bc = torch.mean(pred_in**2) + torch.mean(pred_out**2)
    return L_bc

def _loss_ic(x: torch.Tensor, alpha: torch.Tensor, model: FNN) -> torch.Tensor:
    """
    Computes the inital condition loss

    params
    ---
    x: spatial tensor
    alpha: Diffusive coefficient
    model: PINN(t, x, alpha)
    """

    pred = model(t_ic, x, alpha)

    L_ic = torch.mean((intial_condition(x, L) - pred)**2)

    return L_ic

def loss_fn(t: torch.Tensor, x: torch.Tensor, alpha: torch.Tensor, model: FNN) -> torch.Tensor:

    L_PDE = _loss_pde(t, x, alpha, model)
    L_BC = _loss_bc(t, alpha, model)
    L_IC = _loss_ic(x, alpha, model)


    loss = L_PDE + LAMBDA_BC * L_BC + LAMBDA_IC * L_IC 

    return loss, L_PDE, L_BC, L_IC

def train_loop(model: FNN):
    """
    Training loop. Set training parameters in the start of the script

    params
    ---
    model: PINN(t, x, alpha)
    """

    loss_history = {}
    loss_history["loss"] = torch.zeros(EPOCHS_ADAM + EPOCHS_LBFGS + 1)
    loss_history["pde"] = torch.zeros(EPOCHS_ADAM + EPOCHS_LBFGS + 1)
    loss_history["bc"] = torch.zeros(EPOCHS_ADAM + EPOCHS_LBFGS + 1)
    loss_history["ic"] = torch.zeros(EPOCHS_ADAM + EPOCHS_LBFGS + 1)

    adam = torch.optim.Adam(model.parameters(), lr = LR_ADAM)
    lbfgs = torch.optim.LBFGS(model.parameters(), lr = LR_LBFGS,
                              max_iter=EPOCHS_LBFGS,
                              tolerance_change = TOL_CHANGE,
                              tolerance_grad = TOL_GRAD,
                              line_search_fn="strong_wolfe",
                              history_size=50,
                              )

    for epoch in range(EPOCHS_ADAM):
        adam.zero_grad()

        loss, l_pde, l_bc, l_ic = loss_fn(t, x, alpha, model)
        loss_history["loss"][epoch] = loss.item()
        loss_history["pde"][epoch] = l_pde.item()
        loss_history["bc"][epoch] = l_bc.item()
        loss_history["ic"][epoch] = l_ic.item()

        loss.backward()
        adam.step()

        if epoch % 10 == 0:
            print(f"Epoch: {epoch}/{EPOCHS_ADAM}, Loss: {loss.item():.4e}", end = "\r")

    print("SWitching to LBFGS")

    def closure():
        lbfgs.zero_grad()
        loss, l_pde, l_bc, l_ic = loss_fn(t, x, alpha, model)

        epoch = lbfgs.state_dict()['state'][0]['n_iter']
        if (epoch % 10) == 0:
            print(f"Epoch: {epoch}/{EPOCHS_LBFGS}, Loss: {loss.item():.4e}", end = "\r")

        loss_history["loss"][epoch + EPOCHS_ADAM] = loss.item()
        loss_history["pde"][epoch + EPOCHS_ADAM] = l_pde.item()
        loss_history["bc"][epoch + EPOCHS_ADAM] = l_bc.item()
        loss_history["ic"][epoch + EPOCHS_ADAM] = l_ic.item()
        loss.backward()
        return loss

    lbfgs.step(closure)


    return loss_history
    
# A little unorthdox, but now Tensor can be quickly prepped for plotting
def to_plot_format(input: torch.Tensor, nt, nx):
    return input.reshape(nt, nx).cpu().detach()
torch.Tensor.to_plot_format = to_plot_format

def insight_plot():
    NT = 100 # Number of t nodes
    NX = 100 # Number of x nodes
    t_nodes = torch.linspace(0, T, NT, requires_grad = True, device=device)
    x_nodes = torch.linspace(0, L, NX, requires_grad = True, device=device)
    t_grid, x_grid = torch.meshgrid(t_nodes, x_nodes, indexing="ij")

    t = t_grid.flatten().unsqueeze(-1)
    x = x_grid.flatten().unsqueeze(-1)
    alpha = torch.ones_like(t)
    # Plotting 
    pred = pinn(t, x, alpha).to_plot_format(NT, NX)
    Xs = x.to_plot_format(NT, NX) 
    Ts = t.to_plot_format(NT, NX)
    alpha = alpha.to_plot_format(NT, NX)

    fig, ax = plt.subplots(3,2, figsize = (10, 8))
    fnn = ax[0,0].contourf(Xs, Ts, pred)
    ax[0,0].set_title("Prediction")
    ax[0,0].set_xlabel("x")
    ax[0,0].set_ylabel("t")
    plt.colorbar(fnn)

    analyt = ax[1,0].contourf(Xs, Ts, analytical(Ts, Xs, alpha))
    ax[1,0].set_title("Analytical Solution")
    ax[1,0].set_xlabel("x")
    ax[1,0].set_ylabel("t")
    plt.colorbar(analyt)

    error = ax[2,0].contourf(Xs, Ts, pred - analytical(Ts, Xs, alpha))
    ax[2,0].set_title("Error (FNN(t,x) - u(t,x))")
    ax[2,0].set_xlabel("x")
    ax[2,0].set_ylabel("t")
    plt.colorbar(error)

    ax[0, 1].plot(t_nodes.cpu().detach(), pred[:, 0], label = "x = 0")
    ax[0, 1].plot(t_nodes.cpu().detach(), pred[:, -1], label = "x = L")
    ax[0, 1].set_title("Boundary condition error")
    ax[0, 1].set_xlabel("t")
    ax[0, 1].set_ylabel("PINN(t, x)")
    ax[0, 1].legend()

    ax[1, 1].plot(x_nodes.cpu().detach(), pred[0, :] - intial_condition(x_nodes.cpu(), L).detach())
    ax[1, 1].set_title("Initial condition error")
    ax[1, 1].set_xlabel("x")
    ax[1, 1].set_ylabel("PINN(0, x) - IC(x)")

    loss_mask = loss_history["loss"] > 0
    for key, _ in loss_history.items():
        ax[2,1].semilogy(loss_history[key][loss_mask], label = key)
        ax[2,1].set_title("Loss history")
        ax[2,1].set_xlabel("Epoch")
        ax[2,1].set_ylabel("Loss")
        ax[2,1].legend()

    fig.tight_layout()
    plt.show()

if __name__ == "__main__":

    loss_history = train_loop(pinn)
    insight_plot()