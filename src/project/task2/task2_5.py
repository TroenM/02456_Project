import torch
from torch import nn, optim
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


# Define the manual forward pass
def forward_and_derivatives(t, model):
    W1 = model.net[0].weight
    b1 = model.net[0].bias
    W2 = model.net[2].weight
    b2 = model.net[2].bias

    # Forward pass
    z = W1 @ t.T + b1[:, None]
    h = torch.tanh(z)
    x = W2 @ h + b2[:, None]

    # Derivatives
    sech2 = 1 - h.square()
    x_dot = (W2.T * W1 * sech2).sum(dim=0, keepdim=True)
    x_dotdot = (-2 * W1.square() * (W2.T  * h * sech2)).sum(dim=0, keepdim=True)

    return x, x_dot, x_dotdot, z, h, sech2

# Define loss function
def PINN_loss_fn(t, data_points, data_targets, model, lambda_phys, lambda_IC, mu, k, m):

    # Physics loss
    x_phys, x_dot_phys, x_dotdot_phys, z_phys, h_phys, sech2_phys = forward_and_derivatives(t, model)
    residual = x_dotdot_phys + mu/m * x_dot_phys + k/m * x_phys
    L_phys = residual.square().mean()

    # Data loss
    x_data, x_dot_data, x_dotdot_data, z_data, h_data, sech2_data = forward_and_derivatives(data_points, model)
    L_data = (x_data - data_targets.T).square().mean()

    # IC loss
    t_IC = torch.zeros((1, 1), dtype=t.dtype, device=t.device)
    x_IC, x_dot_IC, x_dotdot_IC, z_IC, h_IC, sech2_IC = forward_and_derivatives(t_IC, model)
    L_IC = (x_IC - 1).square().mean() + (x_dot_IC).square().mean()


    return L_data + lambda_phys * L_phys + lambda_IC * L_IC

# Calculate derevatives given in the table in the overleaf
def calc_derevatives(t, W1, b1, W2, b2, h):
    sech2 = (1 - h.square())
    table = {}

    # Reshape for broadcasting
    # W1                  # [128, 1]
    W2 = W2.T             # [128, 1]
    t = t.T               # [1, N]

    # w.r.t W1
    table["dx_dW1"] = W2 * t * sech2
    table["dx_dot_dW1"] = W2 * sech2 * (1 - 2*W1*h*t)
    table["dx_dotdot_dW1"] = -4 * W2 * W1 * h * sech2 -2 * W2 * W1.square() * t * sech2 * (1 - 3*h.square())

    # w.r.t b1
    table["dx_db1"] = W2 * sech2
    table["dx_dot_db1"] = - 2 * W1 * W2 * h * sech2
    table["dx_dotdot_db1"] = - 2 * W1.square() * W2 * sech2 * (1 - 3*h.square())

    # w.r.t W2
    table["dx_dW2"] = h
    table["dx_dot_dW2"] = W1 * sech2
    table["dx_dotdot_dW2"] = -2 * W1.square() * h * sech2

    # w.r.t. b2
    table["dx_db2"] = torch.ones((1,t.shape[1]), dtype=t.dtype)
    table["dx_dot_db2"] = torch.zeros((1,t.shape[1]), dtype=t.dtype)
    table["dx_dotdot_db2"] = torch.zeros((1,t.shape[1]), dtype=t.dtype)

    return table

def verify_gradients(model, grad_W1, grad_W2, grad_b1, grad_b2, eps=1e-5):
    autograd_parameters = list(model.parameters())
    manual_gradients = [
        grad_W1,
        grad_b1.reshape_as(model.net[0].bias),
        grad_W2,
        grad_b2.reshape_as(model.net[2].bias),
    ]

    np.savez(
        "src/project/task2/results/task2_5_gradients.npz",
        grad_W1=manual_gradients[0],
        grad_b1=manual_gradients[1],
        grad_W2=manual_gradients[2],
        grad_b2=manual_gradients[3]
    )

    with torch.enable_grad():
        autograd_loss = PINN_loss_fn(
            t_domain, train_points, train_targets, model,
            lambda_phys, lambda_IC, mu, k, m
        )
        autograd_gradients = torch.autograd.grad(autograd_loss, autograd_parameters)

    names = ["W1", "b1", "W2", "b2"]
    for i in range(4):
        grad_manual = manual_gradients[i].reshape(-1)
        grad_auto = autograd_gradients[i].reshape(-1)
        relative_error = torch.norm(grad_manual - grad_auto) / (torch.norm(grad_auto) + 1e-12)
        print(f"Initial gradient relative L2 error for {names[i]}: {relative_error.item():.3e}")

    # Get parameters and setup arrays for loop
    parameters = [
        model.net[0].weight,
        model.net[2].weight,
        model.net[0].bias,
        model.net[2].bias,
    ]
    analytical_grads = [grad_W1, grad_W2, grad_b1, grad_b2]
    names = ["W1", "W2", "b1", "b2"]

    # Evaluate loss without grad
    def evaluate_loss():
        with torch.no_grad():
            return PINN_loss_fn(
                t_domain, train_points, train_targets, model,
                lambda_phys, lambda_IC, mu, k, m
            ).item()

    # Calculate finite difference for each parameter
    for name, theta, analytical_grad in zip(names, parameters, analytical_grads):
        theta_flat = theta.flatten()
        grad_flat = analytical_grad.flatten()
        max_abs_error = 0.0

        for i in range(len(theta_flat)):
            original = theta_flat[i].detach().clone()

            try:
                with torch.no_grad():
                    theta_flat[i].copy_(original + eps) # Copies original + eps into the position of the current weight
                loss_plus = evaluate_loss()

                with torch.no_grad():
                    theta_flat[i].copy_(original - eps)
                loss_minus = evaluate_loss()
            finally:
                with torch.no_grad():
                    theta_flat[i].copy_(original)   # Inserts the original value into position again

            finite_difference = (loss_plus - loss_minus) / (2 * eps)
            error = abs(grad_flat[i].item() - finite_difference)
            max_abs_error = max(max_abs_error, error)

        print(f"{name}: max absolute gradient error = {max_abs_error:.3e}")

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
#optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


if __name__ == "__main__":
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
    @torch.no_grad()
    def closure():
        epoch = optimizer.state.get(model.net[0].weight, {}).get("n_iter", 0)
        # if epoch > num_epochs //2:
        #     lambda_phys += 1/(num_epochs //2)

        ################
        # Forward pass #
        ################
        # Physics loss
        x_phys, x_dot_phys, x_dotdot_phys, z_phys, h_phys, sech2_phys = forward_and_derivatives(t_domain, model)
        residual = (x_dotdot_phys + mu/m * x_dot_phys + k/m * x_phys) #Scaled by (m/k)
        L_phys = residual.square().mean()  

        # Data loss
        x_data, x_dot_data, x_dotdot_data, z_data, h_data, sech2_data = forward_and_derivatives(train_points, model)
        L_data = (x_data - train_targets.T).square().mean()

        # IC loss
        t_IC = torch.zeros((1,1), dtype=t_domain.dtype, device=t_domain.device)
        x_IC, x_dot_IC, x_dotdot_IC, z_IC, h_IC, sech2_IC = forward_and_derivatives(t_IC, model)
        L_IC = (x_IC - 1).square().mean() + (x_dot_IC).square().mean()

        loss = L_data + lambda_phys * L_phys + lambda_IC * L_IC
        if epoch not in recorded_epochs:
            recorded_epochs.add(epoch)
            LOSS.append(loss.item())
            LOSS_PHYS.append(L_phys.item())
            LOSS_DATA.append(L_data.item())
            LOSS_IC.append(L_IC.item())

        if (epoch % 200) == 0 and epoch not in printed_epochs:
            printed_epochs.add(epoch)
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
        physs_dW1 = 2/len(t_domain) * (residual * (phys_table["dx_dotdot_dW1"] + mu/m*phys_table["dx_dot_dW1"] + k/m*phys_table["dx_dW1"])).sum(dim=1, keepdim=True)
        physs_dW2 = 2/len(t_domain) * (residual * (phys_table["dx_dotdot_dW2"] + mu/m*phys_table["dx_dot_dW2"] + k/m*phys_table["dx_dW2"])).sum(dim=1, keepdim=True).T
        physs_db1 = 2/len(t_domain) * (residual * (phys_table["dx_dotdot_db1"] + mu/m*phys_table["dx_dot_db1"] + k/m*phys_table["dx_db1"])).sum(dim=1, keepdim=True)
        physs_db2 = 2/len(t_domain) * (residual * (phys_table["dx_dotdot_db2"] + mu/m*phys_table["dx_dot_db2"] + k/m*phys_table["dx_db2"])).sum(dim=1, keepdim=True)

        # Data loss
        data_table = calc_derevatives(train_points, W1, b1, W2, b2, h_data)
        data_dW1 = 2/len(train_points) * ((x_data - train_targets.T) * data_table["dx_dW1"]).sum(dim=1, keepdim=True)
        data_dW2 = 2/len(train_points) * ((x_data - train_targets.T) * data_table["dx_dW2"]).sum(dim=1, keepdim=True).T
        data_db1 = 2/len(train_points) * ((x_data - train_targets.T) * data_table["dx_db1"]).sum(dim=1, keepdim=True)
        data_db2 = 2/len(train_points) * ((x_data - train_targets.T) * data_table["dx_db2"]).sum(dim=1, keepdim=True)

        # IC loss
        IC_table = calc_derevatives(t_IC, W1, b1, W2, b2, h_IC)
        IC_dW1 = 2 * (x_IC - 1) * IC_table["dx_dW1"] + 2 * x_dot_IC * IC_table["dx_dot_dW1"]
        IC_dW2 = (2 * (x_IC - 1) * IC_table["dx_dW2"] + 2 * x_dot_IC * IC_table["dx_dot_dW2"]).T
        IC_db1 = 2 * (x_IC - 1) * IC_table["dx_db1"] + 2 * x_dot_IC * IC_table["dx_dot_db1"]
        IC_db2 = 2 * (x_IC - 1) * IC_table["dx_db2"] + 2 * x_dot_IC * IC_table["dx_dot_db2"]

        # Calculate gradients
        grad_W1 = data_dW1 + lambda_phys * physs_dW1 + lambda_IC * IC_dW1
        grad_W2 = data_dW2 + lambda_phys * physs_dW2 + lambda_IC * IC_dW2
        grad_b1 = (data_db1 + lambda_phys * physs_db1 + lambda_IC * IC_db1).squeeze()
        grad_b2 = (data_db2 + lambda_phys * physs_db2 + lambda_IC * IC_db2).squeeze()

        #####################
        # Optimizer step.  ##
        #####################

        manual_grads = [
                grad_W1,
                grad_b1.reshape_as(b1),
                grad_W2,
                grad_b2.reshape_as(b2),
            ]

        if epoch == 0:
            verify_gradients(model, grad_W1, grad_W2, grad_b1, grad_b2)

        optimizer.zero_grad(set_to_none=True)


        for param, grad in zip(model.parameters(), manual_grads):
            param.grad = grad.detach().clone()

        return loss

    optimizer.step(closure)


    #
    with torch.no_grad():
        u_pred = model(t_eval).numpy()

        save_training_results(
            "src/project/task2/results/task2_5_results.npz", LOSS, LOSS_IC, LOSS_PHYS, LOSS_DATA, u_pred
        )
        
        plt.clf()

        fig, ax = plt.subplots(1, 2)

        ax[0].plot(t_eval, true_sol, "--", color="black",alpha=1, label="true solution")
        ax[0].plot(t_eval, u_pred,alpha=0.7, label="prediction")
        ax[0].plot(train_points, train_targets, "o", label="data points")
        ax[0].legend()
        ax[0].set_ylim((-1.5,1.5))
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