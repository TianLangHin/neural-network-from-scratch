from .base import Layer, np


class ResidualBlock(Layer):
    def __init__(self, layers: list[Layer]):
        self.layers = layers

    def forward(self, x: np.ndarray, *, training: bool = True) -> np.ndarray:
        # Pass one copy of the input through the layers.
        fx = x
        for layer in self.layers:
            # Each step does not modify the original input.
            fx = layer.forward(fx, training=training)
        # Add the original input to the layers' output.
        return x + fx

    def backward(self, dl_dz: np.ndarray) -> np.ndarray:
        dl_dx = dl_dz
        # Conduct backpropagation through the layers.
        # The backward passes do not modify the method's input.
        for layer in reversed(self.layers):
            dl_dx = layer.backward(dl_dx)
        # Add the gradient on to that of the skip connection image.
        return dl_dz + dl_dx

    def parameters(self) -> list[np.ndarray]:
        return [
            param
            for layer in self.layers
            for param in layer.parameters()]

    def gradients(self) -> list[np.ndarray]:
        # Gradients are returned in the same order that the parameters are.
        return [gradient
            for layer in self.layers
            for gradient in layer.gradients()]
