from torch import nn, optim
import torch
import matplotlib.pyplot as plt
import numpy as np

DTYPE = torch.float64

# Function to evaluate analytical solution
def analytical(t_eval, delta, omega):
    phi = torch.arctan(-delta/omega)
    A = 1 / (2 * torch.cos(phi))

    return torch.exp(-delta * t_eval) * (2 * A * torch.cos(phi + omega * t_eval))


# Define simple PINN
class simple_PINN(nn.Module):
    def __init__(self, N_h1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1, N_h1),
            nn.Tanh(),
            nn.Linear(N_h1, 1)
        )


    def forward(self, x):
        return self.net(x)

def PINN_loss_fn(t, data_points, data_targets, model, lambda_phys, lambda_IC, mu, k, m):
    t.requires_grad_(True)
    data_points
    
    # Physics loss
    x = model(t)
    x_t = torch.autograd.grad(
        x, t, grad_outputs=torch.ones_like(x), create_graph=True, retain_graph=True
    )[0]
    x_tt = torch.autograd.grad(
        x_t, t, grad_outputs=torch.ones_like(x_t), create_graph=True, retain_graph=True
    )[0]
    residual = x_tt + (mu / m) * x_t + (k / m) * x
    phys_loss = residual.square().mean()

    # Data loss
    x_data = model(data_points)
    data_loss = (x_data - data_targets).square().mean()

    # IC loss
    t0 = torch.zeros((1, 1), dtype=t.dtype, requires_grad=True)
    x0 = model(t0)
    x0_t = torch.autograd.grad(
        x0, t0, grad_outputs=torch.ones_like(x0), create_graph=True, retain_graph=True
    )[0]
    IC_loss = (x0 - 1).square().mean() + x0_t.square().mean()  # x(0)=1, x'(0)=0

    loss = data_loss + lambda_phys * phys_loss + lambda_IC * IC_loss

    return phys_loss, data_loss, IC_loss, loss


def save_training_results(filename, loss, loss_ic, loss_phys, loss_data, prediction):
    np.savez(
        filename,
        loss=np.asarray(loss),
        loss_ic=np.asarray(loss_ic),
        loss_phys=np.asarray(loss_phys),
        loss_data=np.asarray(loss_data),
        prediction=np.asarray(prediction),
    )


# Define paramerts
m = torch.tensor(1.0, dtype=DTYPE)
mu = torch.tensor(5.0, dtype=DTYPE)
k = torch.tensor(500.0, dtype=DTYPE)
delta = mu / (2*m)
omega0 = torch.sqrt(k)
omega = torch.sqrt(omega0**2 - delta**2)
lambda_phys = torch.tensor(0.002, dtype=DTYPE)
lambda_IC = torch.tensor(10, dtype=DTYPE)

# Get training points and targets
train_points = torch.linspace(0.05,0.45,10, dtype=DTYPE)[:, None]
train_targets = analytical(train_points,delta, omega)
t_domain = torch.linspace(0,1,100, dtype=DTYPE)[:,None]

# Evaluation grid
t_eval = torch.linspace(0,1,500, dtype=DTYPE)[:, None]
true_sol = analytical(t_eval, delta, omega)

# Define model and optimizer
SEED = 42   # Set seed for reproducability
torch.manual_seed(SEED)
model = simple_PINN(int(128)).to(dtype=DTYPE)

# Training loop
num_epochs = 200000
optimizer = optim.LBFGS(model.parameters(), lr=1, max_iter=num_epochs,tolerance_change=1e-10, tolerance_grad=1e-10,
                        line_search_fn="strong_wolfe", history_size=50)
LOSS = []
LOSS_IC = []
LOSS_PHYS = []
LOSS_DATA = []
printed_epochs = set()
recorded_epochs = set()
def closure():
    model.train()
    optimizer.zero_grad()
    epoch = optimizer.state.get(model.net[0].weight, {}).get("n_iter", 0)

    #
    phys_loss, data_loss, IC_loss, loss = PINN_loss_fn(t_domain, train_points, 
                                                       train_targets, model, lambda_phys, 
                                                       lambda_IC, mu, k, m)

    if epoch == 0:
        _, _, _, autograd_loss = PINN_loss_fn(
            t_domain, train_points, train_targets, model,
            lambda_phys, lambda_IC, mu, k, m
        )
        autograd_gradients = torch.autograd.grad(autograd_loss, list(model.parameters()))
        np.savez(
                "src/project/task2/results/task2_6_gradients.npz",
                grad_W1=autograd_gradients[0],
                grad_b1=autograd_gradients[1],
                grad_W2=autograd_gradients[2],
                grad_b2=autograd_gradients[3]
            )

    if (epoch % 200) == 0 and epoch not in printed_epochs:
        printed_epochs.add(epoch)
        model.eval()
        print(f"epoch: {epoch}, loss: {loss}")
        with torch.no_grad():
            u_pred = model(t_eval).numpy()
            plt.clf()
            plt.plot(t_eval, true_sol, "--", color="black",alpha=0.7, label="true solution")
            plt.plot(t_eval, u_pred, label="prediction")
            plt.plot(train_points, train_targets, "o", label="data points")
            plt.legend()
            plt.ylim((-5,5))
            plt.pause(0.005)

    if epoch not in recorded_epochs:
        recorded_epochs.add(epoch)
        LOSS.append(loss.item())
        LOSS_PHYS.append(phys_loss.item())
        LOSS_DATA.append(data_loss.item())
        LOSS_IC.append(IC_loss.item())

    loss.backward()
    return loss


optimizer.step(closure)

# Last plot
with torch.no_grad():
    u_pred = model(t_eval).numpy()

    save_training_results(
        "src/project/task2/results/task2_6_results.npz", LOSS, LOSS_IC, LOSS_PHYS, LOSS_DATA, u_pred
    )
    plt.clf()

    fig, ax = plt.subplots(1, 2)

    ax[0].plot(t_eval, true_sol, "--", color="black",alpha=1, label="true solution")
    ax[0].plot(t_eval, u_pred,alpha=0.7, label="prediction")
    ax[0].plot(train_points, train_targets, "o", label="data points")
    ax[0].legend()
    ax[0].set_ylim((-5,5))
    ax[0].set_xlabel("t")
    ax[0].set_ylabel("x")

    ax[1].semilogy(LOSS, label="loss")
    ax[1].semilogy(LOSS_DATA, label="loss data")
    ax[1].semilogy(LOSS_IC, label="loss ic")
    ax[1].semilogy(LOSS_PHYS, label="loss phys")
    ax[1].legend()
    ax[1].grid()
    ax[1].set_xlabel("epoch")
    plt.show()
    print("hej")