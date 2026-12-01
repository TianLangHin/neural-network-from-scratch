import numpy as np

from nn import BatchNormalisation, Convolution, Flatten, Linear, NeuralNetwork, ReLU


def mnist_nn(seed: int) -> NeuralNetwork:
    rng = np.random.Generator(np.random.MT19937(seed))

    return NeuralNetwork([
        Convolution(1, 32, (3, 3), (3, 3), (1, 1), random_state=rng),
        ReLU(),
        BatchNormalisation(32),
        Convolution(32, 16, (5, 5), (1, 1), (0, 0), random_state=rng),
        ReLU(),
        BatchNormalisation(16),
        Flatten(),
        Linear(576, 10, random_state=rng)
    ])
