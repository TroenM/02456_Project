from torch import Tensor, cat
import torch.nn as nn

class FNN(nn.Module):
    def __init__(self, layers: int, hidden_size: int):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(3, hidden_size),
            nn.Tanh(),
        )

        # Fill hidden layers
        for _ in range(layers):
            self.net.append(nn.Linear(hidden_size, hidden_size))
            self.net.append(nn.Tanh())

        # Add output layer
        self.net.append(
            nn.Linear(hidden_size, 1)
        )

    def forward(self, t: Tensor, x: Tensor, alpha: Tensor):
        txa = cat([t, x, alpha], dim = 1)
        return self.net(txa)

if __name__ == "__main__":
    import torch
    pinn = FNN(3, 10)
    print(pinn.net)

    N = 3
    t_nodes = torch.linspace(0, 1, N)
    x_nodes = torch.linspace(0, 1, N)
    alpha = torch.randint(1, 10, (N**2,)).unsqueeze(-1)

    T, X = torch.meshgrid(t_nodes, x_nodes, indexing="ij")
    t = T.flatten().unsqueeze(-1)
    x = X.flatten().unsqueeze(-1)


    test_output = pinn(t,x, alpha).reshape(N, N)
    print(test_output)
    
        

