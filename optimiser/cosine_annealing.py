import numpy as np


# Returns the learning rate at each step of a cosine annealing
# learning rate schedule, keeping track of time steps.
class CosineAnnealing:
    def __init__(self, *, lr_max: float, lr_min: float, t_max: int):
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.t_max = t_max
        self.t_cur = 0

    # Calculates the learning rate for a particular time step
    # using the closed form formula.
    def get_lr(self) -> float:
        cos_term = 1 + np.cos(self.t_cur * np.pi / self.t_max)
        lr = self.lr_min + 0.5 * (self.lr_max - self.lr_min) * cos_term
        self.t_cur += 1
        return lr
