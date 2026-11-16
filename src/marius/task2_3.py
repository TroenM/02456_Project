from torch import nn, optim
import torch
import matplotlib.pyplot as plt

def analytical_solution(t_eval,
                        delta,
                        omega):
    phi = torch.arctan(-delta/omega)
    A = 1 / (2 * torch.cos(phi))

    return torch.exp(-delta * t_eval) * (2 * A * torch.cos(phi + omega * t_eval))


class simple_PINN(nn.Module):
    def __init__(self, N_in, N_out):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(N_in, 128),
            nn.Tanh(),
            nn.Linear(128, N_out)
        )

    def forward(self, x):
        return self.net(x)

def PINN_loss_fn(t,
                 targets,
                 model,
                 lambda_phys,
                 lambda_IC,
                 mu,k,m):
    # Extract weights and biases
    W1 = model.net[0].weight # [128, 1]
    b1 = model.net[0].bias   # [128]
    W2 = model.net[2].weight # [1, 128]
    b2 = model.net[2].bias   # [1]

    # zhdisn
    z = W1 @ t.T + b1[:, None] # [128, 10]     
    h = torch.tanh(z)          # [128, 10]
    sech2 = 1 - h.square()     # [128, 10]

    x = W2 @ h  + b2          # [1, 10]


    x_t = (W2.T * sech2 * W1).sum(dim=0, keepdim=True) # [1,10]
    x_tt = (W1 * -2 * W2.T * h * sech2 * W1).sum(dim=0, keepdim=True)

    residual = x_tt + (mu / m) * x_t + (k / m) * x
    phys_loss = residual.square().mean()
    data_loss = (x - targets).square().mean()

    # Initial conditions: x(0)=1 and x'(0)=0
    IC_loss = (x[0] - 1).square().mean() + x_t[0].square().mean()

    return data_loss + lambda_phys * phys_loss + lambda_IC * IC_loss

if __name__ == "__main__":
    # Parameters
    m = torch.tensor(1)
    mu = torch.tensor(5)
    k = torch.tensor(500)
    delta = torch.tensor(mu / (2*m))
    omega0 = torch.sqrt(k)
    omega = torch.sqrt(omega0**2 - delta**2)

    lambda_phys = 1
    lambda_IC = 100

    # Get training points and targets
    train_points = torch.linspace(0.1,0.5,10)[:, None]
    train_targets = analytical_solution(train_points,delta, omega)

    # Define model, loss function and optimizer
    num_epochs = 50001
    model = simple_PINN(1, 1)
    optmizer = optim.LBFGS(model.parameters(), lr=1e-3, max_iter=num_epochs,tolerance_change=1e-10, tolerance_grad=1e-10)
    loss_fn = lambda t, train_targets: PINN_loss_fn(t, train_targets,
                                                                  model=model, lambda_phys=lambda_phys,
                                                                  lambda_IC=lambda_IC, mu=mu, k=k, m=m)

    def closure():
        optmizer.zero_grad()
        #output = model(train_points)
        loss = loss_fn(train_points, train_targets)
        loss.backward()

        epoch = optmizer.state_dict()["state"][0]["n_iter"]
        if epoch % 200 == 0:
            print(f"Epoch {epoch}: Loss = {loss.item()}")
            with torch.no_grad():
                t_eval = torch.linspace(0,1,500)[:, None]
                u_pred = model(t_eval).numpy()
                plt.clf()
                plt.plot(t_eval, u_pred)
                plt.plot(train_points, train_targets, "o")
                plt.ylim((-5,5))
                plt.pause(0.005)
        return loss

    # Train model
    model.train()
    time_domain = torch.linspace(0,1, 100)
    optmizer.step(closure)

    # Last plot
    model.eval()
    with torch.no_grad():
        t_eval = torch.linspace(0,1,500)[:, None]
        u_pred = model(t_eval).numpy()

        plt.clf()
        plt.plot(t_eval, u_pred, label="prediction")
        plt.plot(train_points, train_targets, "o", label="training points")
        plt.legend()
        plt.ylim((-2,2))
        plt.xlabel("$t$")
        plt.ylabel("$x(t)$")
        plt.grid()
        plt.show()