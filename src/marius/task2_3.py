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
    W1 = model.net[0].weight
    b1 = model.net[0].bias
    W2 = model.net[2].weight
    b2 = model.net[2].bias

    # Derevatives
    z = t @ W1.T + b1          
    h = torch.tanh(z)
    sech2 = 1 - h.square()

    w1 = W1[:,0]
    x = h @ W2.T + b2
    x_t = (sech2 * w1) @ W2.T
    x_tt = ((-2 * h * sech2) * w1.square()) @ W2.T

    residual = x_tt + (mu / m) * x_t + (k / m) * x
    phys_loss = residual.square().mean()
    data_loss = (x - targets).square().mean()

    # Initial conditions: x(0)=1 and x'(0)=0
    z0 = b1
    h0 = torch.tanh(z0)
    sech2_0 = 1 - h0.square()
    x0 = h0 @ W2.T + b2
    x0_t = (sech2_0 * w1) @ W2.T
    IC_loss = (x0 - 1).square().mean() + x0_t.square().mean()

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
    train_points = torch.linspace(0,0.5,10)[:, None]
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