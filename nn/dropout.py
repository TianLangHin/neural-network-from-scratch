from .base import Layer, np


class Dropout(Layer):
    def __init__(self, prob: float, *, seed: int):
        # Internal random number generator state is preserved
        # to create random masks on the fly.
        self.rng = np.random.Generator(np.random.MT19937(seed))

        # Dropout probability for each neuron.
        self.dropout_prob = prob

        # Cache for the mask generated during a training forward pass
        # to facilitate backpropagation.
        self.mask = np.array([])

    def forward(self, x: np.ndarray, *, training: bool = True) -> np.ndarray:
        if training:
            # The dropout mask is only created during training.
            # A neuron is dropped with a probability of `dropout_prob`,
            # modelled by a continuous uniform random variable over [0, 1]
            # thresholded *under* the probability.
            # Hence, neurons are kept (value of `1`) if the corresponding
            # uniform variable is *above* the value of `dropout_prob`.
            self.mask = (self.rng.uniform(size=x.shape) > self.dropout_prob)

            # The output is normalised by 1-p since
            # that is the expected proportion of surviving neurons.
            return x * self.mask / (1 - self.dropout_prob)
        else:
            # During evaluation and inference, do not mask any neurons.
            return x

    def backward(self, dl_dz: np.ndarray) -> np.ndarray:
        # The same coefficient and mask appears in the gradient.
        return dl_dz * self.mask / (1 - self.dropout_prob)

    def parameters(self) -> list[np.ndarray]:
        return []

    def gradients(self) -> list[np.ndarray]:
        return []
