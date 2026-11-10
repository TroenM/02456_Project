from routines.task3.analytical import analytical
import matplotlib.pyplot as plt

import torch

# Settings
N = 1000 # Spatial sample points
fontsize = 25

# Physical constants
diffusive_constants = [0.1, 0.5, 1.0, 2.0, 5.0]
L = 10.0

# Snapshots
t = torch.tensor([0.0, 3.0, 9.0])

# Spatial domain
x = torch.linspace(0.0, L, N)

# Meshgrid for one sweep plotting
X, T = torch.meshgrid(x, t, indexing="ij")

# Plotting
fig, ax = plt.subplots(figsize = (15, 6))
linestyles = ["-", "--", "-."]

for idx, alpha in enumerate(diffusive_constants):
    sol = analytical(T, X, alpha)
    lines = ax.plot(x, sol, color = f"C{idx}")

    # Different linestyles for each time stamp
    for line, style in zip(lines, linestyles):
        line.set_linestyle(style)
        if style == "-":
            line.set_label(r"$\alpha$ = " + f"{alpha}")

# Add timing labels
for time, style in zip(t, linestyles):
    ax.plot([], [], color = "Black", linestyle = style, label = f"t = {time.item()}")


ax.set_xlabel("x", fontsize=fontsize)
ax.set_ylabel("u(t,x)", fontsize=fontsize)
# ax.set_title("5 Selected Trajectories of Analytical 1d Heat eq.", fontsize=fontsize)
fig.legend(fontsize = fontsize, loc="upper right")
fig.savefig("./figures/task3/ex3_1.png", dpi = 600, transparent=True)
# plt.show()



