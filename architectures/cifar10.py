import numpy as np

from nn import BatchNormalisation, Convolution, Dropout, Flatten, Linear, MaxPooling, NeuralNetwork, ReLU, ResidualBlock

def cifar10_nn(seed: int) -> NeuralNetwork:
    rng = np.random.Generator(np.random.MT19937(seed))

    return NeuralNetwork([
        # Downsample from 32x32x3 to 16x16x16.
        Convolution(3, 16, (3, 3), (1, 1), (1, 1), random_state=rng),
        MaxPooling(2),
        ReLU(),
        BatchNormalisation(16),
        # Two residual blocks keeping the image at 16x16x16.
        ResidualBlock([
            Convolution(16, 16, (3, 3), (1, 1), (1, 1), random_state=rng),
            ReLU(),
            Convolution(16, 16, (3, 3), (1, 1), (1, 1), random_state=rng),
        ]),
        ReLU(),
        BatchNormalisation(16),
        ResidualBlock([
            Convolution(16, 16, (3, 3), (1, 1), (1, 1), random_state=rng),
            ReLU(),
            Convolution(16, 16, (3, 3), (1, 1), (1, 1), random_state=rng),
        ]),
        ReLU(),
        BatchNormalisation(16),
        # Upsample to 16x16x32.
        Convolution(16, 32, (3, 3), (1, 1), (1, 1), random_state=rng),
        ReLU(),
        BatchNormalisation(32),
        # Two residual blocks keeping the image at 16x16x32.
        ResidualBlock([
            Convolution(32, 32, (3, 3), (1, 1), (1, 1), random_state=rng),
            ReLU(),
            Convolution(32, 32, (3, 3), (1, 1), (1, 1), random_state=rng),
        ]),
        ReLU(),
        BatchNormalisation(32),
        ResidualBlock([
            Convolution(32, 32, (3, 3), (1, 1), (1, 1), random_state=rng),
            ReLU(),
            Convolution(32, 32, (3, 3), (1, 1), (1, 1), random_state=rng),
        ]),
        ReLU(),
        BatchNormalisation(32),
        Flatten(),
        # Shrink the representation from 8192 dimensions to 2048 with dropout probability of 0.5.
        Linear(8192, 2048, random_state=rng),
        Dropout(0.5, seed=seed),
        ReLU(),
        # Shrink the representation from 2048 dimensions to 512 with dropout probability of 0.5.
        Linear(2048, 512, random_state=rng),
        Dropout(0.5, seed=seed + 1),
        ReLU(),
        # Shrink the representation from 512 dimensions to a one-hot vector of 10 output classes.
        Linear(512, 10, random_state=rng)
    ])
