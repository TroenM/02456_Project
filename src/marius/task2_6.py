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

def PINN_loss_fn(t, preds, targets, model, lambda_phys, lambda_IC, mu, k, m):
    t = t.detach().clone().requires_grad_(True)
    x = model(t)

    x_t = torch.autograd.grad(
        x, t, grad_outputs=torch.ones_like(x), create_graph=True
    )[0]
    x_tt = torch.autograd.grad(
        x_t, t, grad_outputs=torch.ones_like(x_t), create_graph=True
    )[0]

    residual = x_tt + (mu / m) * x_t + (k / m) * x
    phys_loss = residual.square().mean()
    data_loss = (preds - targets).square().mean()

    t0 = torch.zeros((1, 1), dtype=t.dtype, requires_grad=True)
    x0 = model(t0)
    x0_t = torch.autograd.grad(
        x0, t0, grad_outputs=torch.ones_like(x0), create_graph=True
    )[0]
    IC_loss = (x0 - 1).square().mean() + x0_t.square().mean()  # x(0)=1, x'(0)=0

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
    lambda_IC = 10

    # Get training points and targets
    train_points = torch.linspace(0.1,0.5,10)[:, None]
    train_targets = analytical_solution(train_points,delta, omega)

    time_domain = torch.linspace(0,1, 100)[:, None]

    # Define model, loss function and optimizer
    num_epochs = 50001
    model = simple_PINN(1, 1)
    adam_optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = lambda t, preds, train_targets, lambda_phys: PINN_loss_fn(t, preds,train_targets,
                                                    model=model, lambda_phys=lambda_phys,
                                                    lambda_IC=lambda_IC, mu=mu, k=k, m=m)
    loss_MSE = nn.MSELoss()

    # First train some interation using ADAM
    model.train()
    N_ADAM_EPOCH = 5001
    for epoch in range(N_ADAM_EPOCH):
        adam_optimizer.zero_grad()
        preds = model(train_points)
        loss = loss_fn(time_domain, preds, train_targets, 1)
        loss.backward()
        adam_optimizer.step()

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



    # Train model using LBFGS
    optimizer = optim.LBFGS(model.parameters(), lr=1e-3, max_iter=num_epochs,tolerance_change=1e-10, tolerance_grad=1e-10)
    def closure():
        optimizer.zero_grad()
        preds = model(train_points)
        loss = loss_fn(time_domain, preds, train_targets, 1)
        
        loss.backward()

        epoch = optimizer.state_dict()["state"][0]["n_iter"]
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

    optimizer.step(closure)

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