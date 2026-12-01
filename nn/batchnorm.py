from .base import Layer, RandomState, np


class BatchNormalisation(Layer):
    def __init__(self, channels: int,
                 *, momentum: float = 0.9, eps: float = 1e-5):
        # Learnable parameters (gamma and beta),
        # the target standard deviation and mean.
        self.gamma = np.ones([1, channels, 1, 1])
        self.beta = np.zeros([1, channels, 1, 1])

        # Loss gradients for the learnable parameters,
        # initialised to zero.
        self.dl_dgamma = np.zeros([1, channels, 1, 1])
        self.dl_dbeta = np.zeros([1, channels, 1, 1])

        # Input data cache for backpropagation calculation.
        self.x = np.zeros([])

        # Fixed settings for this layer.
        self.eps = eps
        self.channels = channels

        # Running statistics to be used during inference time,
        # and the momentum factor for estimates.
        self.acc_mean = np.zeros([1, channels, 1, 1])
        self.acc_var = np.ones([1, channels, 1, 1])
        self.m = momentum

    def forward(self, x: np.ndarray, *, training: bool = True) -> np.ndarray:
        if training:
            # Calculate the mean and variance for each channel for this batch.
            # The biased variance is used for forward computation in training,
            # while the unbiased variance estimator is accumulated.
            mu = x.mean(axis=(0, 2, 3), keepdims=True)
            var = x.var(axis=(0, 2, 3), keepdims=True)
            unbiased_var = x.var(axis=(0, 2, 3), keepdims=True, ddof=1)

            # Record the input (for backpropagation)
            # and accumulate the running statistics.
            self.x = x
            self.acc_mean = self.m * self.acc_mean + (1 - self.m) * mu
            self.acc_var = self.m * self.acc_var + (1 - self.m) * unbiased_var
        else:
            # During inference, the running estimates are used instead
            # of the per-batch statistics.
            mu = self.acc_mean
            var = self.acc_var

        # Conduct the forward computation by centring and scaling,
        # then re-scaling using gamma and beta.
        x_centred = (x - mu) / np.sqrt(self.eps + var)
        return x_centred * self.gamma + self.beta

    def backward(self, dl_dy: np.ndarray) -> np.ndarray:
        # Helper lambda to calculate the mean of a given tensor
        # across all non-channel dimensions.
        channel_mean = lambda t: t.mean(axis=(0, 2, 3), keepdims=True)

        # Calculate the standard deviation of X adjusted by epsilon
        # and the standardised X.
        s = np.sqrt(self.eps + self.x.var(axis=(0, 2, 3), keepdims=True))
        z = (self.x - channel_mean(self.x)) / s

        # Then, the gradients with respect to gamma and beta are calculated,
        self.dl_dgamma[:] = (dl_dy * z).sum(axis=(0, 2, 3), keepdims=True)
        self.dl_dbeta[:] = dl_dy.sum(axis=(0, 2, 3), keepdims=True)

        # Followed finally by the gradients with respect to the input.
        centred_dy = dl_dy - channel_mean(dl_dy)
        return (self.gamma / s) * (centred_dy - z * channel_mean(dl_dy * z))

    def parameters(self) -> list[np.ndarray]:
        return [self.gamma, self.beta]

    def gradients(self) -> list[np.ndarray]:
        return [self.dl_dgamma, self.dl_dbeta]
