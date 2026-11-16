from torch import tensor, Tensor, sin, exp, pi

def analytical(t: Tensor, x: Tensor, alpha: float | Tensor) -> Tensor:
    if type(alpha) != Tensor:
        alpha = tensor([alpha])

    L = x.max()

    return sin(pi*x/L) * exp(-alpha * (pi/L)**2 * t)

def intial_condition(x: Tensor, L: float) -> Tensor:
    return sin(pi * x/L)