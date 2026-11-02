from torch import Tensor, cos, sqrt, arctan, exp

class Analytical:
    def __init__(self, m: Tensor, mu: Tensor, k: Tensor):
        self.delta = mu/(2 * m)
        
        omega0 = sqrt(k)
        self.omega = sqrt(omega0**2 - self.delta**2)

        self.phi = arctan(-self.delta/self.omega)
        self.A = 1 / (2 * cos(self.phi))

    def __call__(self, t: Tensor):
        return exp(-self.delta * t) * 2 * self.A * cos(self.phi + self.omega * t)

    


