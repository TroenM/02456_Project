import torch
import matplotlib.pyplot as plt
from routines.task2.analytical import Analytical

# Physical Constant
m = torch.Tensor([1.0])
mu = torch.Tensor([5.0])
k = torch.Tensor([500.0])

analytical_sol = Analytical(m, mu, k)

# Define 10 points on (0, 0.5)
t = torch.linspace(0.0, 0.5, 12)[1:-2]

plt.plot(t, analytical_sol(t), marker = ".")
plt.xlabel("t")
plt.ylabel("x(t)")
plt.grid()
plt.show()


