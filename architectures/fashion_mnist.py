import numpy as np

from nn import BatchNormalisation, Convolution, Dropout, Flatten, Linear, MaxPooling, NeuralNetwork, ReLU


def fashion_mnist_nn(seed: int) -> NeuralNetwork:
    rng = np.random.Generator(np.random.MT19937(seed))

    return NeuralNetwork([
        Convolution(1, 16, (3, 3), (1, 1), (1, 1), random_state=rng),
        BatchNormalisation(16),
        ReLU(),
        MaxPooling(2),
        Convolution(16, 32, (3, 3), (1, 1), (1, 1), random_state=rng),
        BatchNormalisation(32),
        ReLU(),
        MaxPooling(2),
        Convolution(32, 64, (3, 3), (1, 1), (1, 1), random_state=rng),
        BatchNormalisation(64),
        ReLU(),
        Flatten(),
        Dropout(0.3, seed=seed),
        Linear(3136, 128, random_state=rng),
        ReLU(),
        Dropout(0.3, seed=seed + 1),
        Linear(128, 10, random_state=rng)
    ])
