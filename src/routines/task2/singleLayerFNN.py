import torch.nn as nn
from torch import tensor

class SingleLayerFNN(nn.Module):
    def __init__(self, hidde_size: int = 10):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1, hidde_size),
            nn.Tanh(),
            nn.Linear(hidde_size, 1)
        )

    def forward(self, t: tensor):
        return self.net(t)