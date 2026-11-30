from .base import Layer, np


class Flatten(Layer):
    def __init__(self):
        # To reshape the gradients for backpropagation correctly,
        # the shape of the input data needs to be remembered
        # after each forward pass in training.
        self.input_shape = (0, 0, 0, 0)

    def forward(self, x: np.ndarray, *, training: bool = True) -> np.ndarray:
        # During training mode, the shape is recorded.
        # This layer works as an interface between
        # a convolutional and fully connected layer.
        if training:
            self.input_shape = x.shape
        batches, channels, height, width = x.shape
        return x.reshape(batches, channels * height * width)

    def backward(self, dl_dx: np.ndarray) -> np.ndarray:
        return dl_dx.reshape(self.input_shape)

    def parameters(self) -> list[np.ndarray]:
        return []

    def gradients(self) -> list[np.ndarray]:
        return []
