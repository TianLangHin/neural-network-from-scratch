from .base import Layer, np


class MaxPooling(Layer):
    def __init__(self, size: int):
        # The size of the pooling kernel.
        self.size = size

        # We initialise the dilation mask based on the size
        # to easily support backpropagation.
        self.dilation_mask = np.ones([1, 1, size, size])

        # The cache for tracking which input pixels contribute to the output.
        self.contribution = np.array([])

    def forward(self, x: np.ndarray, *, training: bool = True) -> np.ndarray:
        # We define our dimensions and the dimensions of the required output.
        b, c, n, m = x.shape
        s = self.size
        h, w = n // s, m // s

        # First, we create the im2col representation of the input image.

        # The following is equivalent to:
        # col_x = np.zeros([b, c, h * w, s * s])
        # for i, j in itertools.product(range(h), range(w)):
        #     col_x[:, :, i*w+j, :] = x[:, :, i*s:i*s+s, j*s:j*s+s].reshape(b, c, s * s)

        col_x = np.lib.stride_tricks.sliding_window_view(x, (s, s), axis=(2, 3))
        col_x = col_x[:, :, ::s, ::s, :, :].reshape(b, c, h * w, s * s)

        # Then we max-pool by taking the maximum over the last dimension.
        pooled_x = col_x.max(axis=3, keepdims=True).reshape(b, c, h, w)

        if training:
            # To prepare for backpropagation, we dilate the pooled result
            # to create the mask of pixel contributions.
            self.contribution = (x == np.kron(pooled_x, self.dilation_mask))

        return pooled_x

    def backward(self, dl_dz: np.ndarray) -> np.ndarray:
        # Using the cached locations of contributing pixels,
        # the error gradients can be found by dilating using Kronecker product.
        return np.kron(dl_dz, self.dilation_mask) * self.contribution

    def parameters(self) -> list[np.ndarray]:
        return []

    def gradients(self) -> list[np.ndarray]:
        return []
