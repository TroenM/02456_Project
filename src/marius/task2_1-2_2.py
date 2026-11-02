from torch import nn, optim
import torch
import matplotlib.pyplot as plt

class simple_FNN(nn.Module):
    def __init__(self, N_in, N_out):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(N_in, 128),
            nn.Tanh(),
            nn.Linear(128, N_out)
        )

    def forward(self, x):
        return self.net(x)


def analytical_solution(t_eval,
                        delta,
                        omega):
    phi = torch.arctanh(-delta/omega)
    A = 1 / (2 * torch.cos(phi))

    return torch.exp(-delta * t_eval) * (2 * A * torch.cos(phi + omega * t_eval))


if __name__ == "__main__":
    # Parameters
    m = torch.tensor(1)
    mu = torch.tensor(5)
    k = torch.tensor(500)
    delta = torch.tensor(mu / (2*m))
    omega0 = torch.sqrt(k)
    omega = torch.sqrt(omega0**2 - delta**2)

    # Task 2.1
    train_points = torch.linspace(0,0.5,10)[:, None]
    train_targets = analytical_solution(train_points,delta, omega)

    # Define model, loss function and optimizer
    model = simple_FNN(1, 1)
    optmizer = optim.LBFGS(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    def closure():
        optmizer.zero_grad()
        output = model(train_points)
        loss = loss_fn(output, train_targets)
        loss.backward()
        return loss

    # Task 2.2
    # Train Network
    num_epochs = 1001

    model.train()
    train_accuracies = []

    time_domain = torch.linspace(0,1, 100)

    for epoch in range(num_epochs):

        # Forward pass
        output = model(train_points)

        # Compute loss
        loss = loss_fn(output,train_targets)

        # zero grad
        optmizer.zero_grad()

        # backpropagation
        loss.backward()

        # Take a step
        optmizer.step(closure)

        if epoch % 50 == 0:
            print(f"Epoch {epoch}: Loss = {loss.item()}")

            # with torch.no_grad():
            #     t_eval = torch.linspace(0,1,500)[:, None]
            #     u_pred = model(t_eval).numpy()
            #     plt.clf()
            #     plt.plot(t_eval, u_pred)
            #     plt.plot(train_points, train_targets, "o")
            #     plt.ylim((-5,5))
            #     plt.pause(0.005)


    # Last plot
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
