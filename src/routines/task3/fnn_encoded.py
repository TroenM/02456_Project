from torch import Tensor, cat, arange, pi, cos, sin, tensor, float32, rand
import torch.nn as nn

class FourierEncoding(nn.Module):
    def __init__(self, num_modes: int, L: float):
        super().__init__()

        # Generate the step modes
        self.projection_mat = arange(1, num_modes + 1, 1, dtype=float32)[None, ] * 0.5
        # self.projection_mat = rand(num_modes)[None, ] * 10

        # Make the projection 2L-periodic
        self.projection_mat *= pi / L

    def to(self, device):
        self.projection_mat = self.projection_mat.to(device)

    def forward(self, x: Tensor) -> Tensor:
        proj = x @ self.projection_mat
        return cat([cos(proj), sin(proj)], dim = -1)


class EncodedFNN(nn.Module):
    def __init__(self, layers: int, hidden_size: int, num_modes, L):
        super().__init__()

        self.encoder = FourierEncoding(num_modes, L)
        self.net = nn.Sequential(
            nn.Linear(2 + 2*num_modes, hidden_size),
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
        x_enc = self.encoder(x)
        txa = cat([t, x_enc, alpha], dim = 1)
        return self.net(txa)

if __name__ == "__main__":
    pinn = EncodedFNN(3, 10, 5, 10)
    print(pinn(tensor([1.0]), tensor(2.0), tensor([3.0])))