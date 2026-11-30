from .base import Layer, RandomState, kaiming_init, np


class Convolution(Layer):
    type Pair = tuple[int, int]

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: Pair, stride: Pair, padding: Pair,
                 *, random_state: RandomState):
        # Learnable parameters (filters and biases).
        p, q = kernel_size
        self.f = kaiming_init(p * q * in_channels,
                              [out_channels, in_channels, p, q],
                              random_state=random_state)
        self.b = np.zeros([out_channels])

        # Loss gradients for the learnable parameters, initialised to zero.
        self.dl_df = np.zeros([out_channels, in_channels, p, q])
        self.dl_db = np.zeros([out_channels])

        # Fixed settings for the convolutions of this layer.
        self.stride = stride
        self.padding = padding

        # Input data cache for backpropagation calculation.
        self.x = np.zeros([])

    def forward(self, x: np.ndarray, *, training: bool = True) -> np.ndarray:
        # First, we identify the dimensions of the input image.
        b, c_in, n, m = x.shape
        p_h, p_w = self.padding

        # Then, from the stored padding settings, we create a larger array
        # within which the image `x` will sit.
        padded_x = np.zeros([b, c_in, n + 2*p_h, m + 2*p_w])
        padded_x[:, :, p_h : n + p_h, p_w : m + p_w] = x

        # In training mode, the padded image is cached for backpropagation.
        if training:
            self.x = padded_x

        # We conduct the convolution and add the bias via broadcasting.
        # Dimensionality assertions are conducted in `convolve_im2col`.
        conv = convolve_im2col(img=padded_x, f=self.f, stride=self.stride)

        return conv + self.b.reshape([1, self.b.shape[0], 1, 1])

    def backward(self, dl_dz: np.ndarray) -> np.ndarray:
        # The `dl_dz` batch dimension must match that of `self.x`,
        # and the `dl_dz` channel dimension must match that of `self.f`.
        assert dl_dz.shape[0] == self.x.shape[0]
        assert dl_dz.shape[1] == self.f.shape[0]

        # We can then unpack the dimensions of the relevant values,
        # with the overlapping definitions covered by the above assertions.
        b, c_out, h, w, = dl_dz.shape
        b, c_in, n, m = self.x.shape
        c_out, c_in, p, q = self.f.shape
        s, t = self.stride
        p_h, p_w = self.padding

        # This unit matrix used to dilate filters for the convolutions here.
        unit_matrix = np.zeros([1, 1, s, t])
        unit_matrix[0, 0, 0, 0] = 1

        # Gradient calculation for the filters.
        padded_x = np.zeros([b, c_in, h*s + p - 1, w*t + q - 1])
        padded_x[:, :, 0 : (h-1)*s + p, 0 : (w-1)*t + q] = self.x
        padded_x = padded_x.transpose([1, 0, 2, 3])

        dilated_dl_dz = np.kron(dl_dz.transpose([1, 0, 2, 3]), unit_matrix)
        self.dl_df[:] = convolve_im2col(img=padded_x,
                                        f=dilated_dl_dz,
                                        stride=(1, 1)).transpose([1, 0, 2, 3])

        # Gradient calculation for the biases.
        self.dl_db[:] = dl_dz.sum(axis=(0, 2, 3))

        # Gradient calculation for the input image.
        padded_f = np.zeros([c_out, c_in, n + h*s - 1, m + w*t - 1])
        padded_f[:, :, h*s - 1 : p + h*s - 1, w*t - 1 : q + w*t - 1] = self.f
        padded_f = padded_f.transpose([1, 0, 2, 3])

        dilated_flipped_dl_dz = np.rot90(np.kron(dl_dz, unit_matrix),
                                         k=2, axes=(2, 3))
        dl_dx = convolve_im2col(img=padded_f,
                                f=dilated_flipped_dl_dz,
                                stride=(1, 1)).transpose([1, 0, 2, 3])

        # The returned gradients with respect to the image is sliced
        # since the calculated `dl_dx` matrix includes the image's padding.
        return dl_dx[:, :, p_h : n - p_h, p_w : m - p_w]

    def parameters(self) -> list[np.ndarray]:
        return [self.f, self.b]

    def gradients(self) -> list[np.ndarray]:
        return [self.dl_df, self.dl_db]


# Helper function to conduct a convolution (without adding a bias) using
# an explicit im2col method. All arguments are keywords to prevent confusion.
def convolve_im2col(*,
                    img: np.ndarray, f: np.ndarray,
                    stride: tuple[int, int]) -> np.ndarray:
    # The channels (second) dimension of both `img` and `f` must match.
    assert img.shape[1] == f.shape[1]

    # We define our dimensions and determine the output tensor dimension.
    batches, c_in, n, m = img.shape
    c_out, c_in, p, q = f.shape
    s, t = stride
    h, w = (n - p) // s + 1, (m - q) // t + 1

    # We reshape our image `img` and filter stack `f` to their im2col layouts.

    # For `col_img`, the below is equivalent to:
    # col_img = np.zeros([batches * h * w, c_in * p * q])
    # for b, i, j in itertools.product(range(batches), range(h), range(w)):
    #     col_img[b*h*w + i*w + j] = img[b, :, i*s:i*s+p, j*t:j*t+q].flatten()

    # First, we extract all receptive fields with stride `(1, 1)`,
    # then use `::s` and `::t` to extract the fields with stride `(s, t)`.
    # The output is of shape [b, c, h, w, p, q].
    windows = np.lib.stride_tricks.sliding_window_view(
        img, (p, q), axis=(2, 3)) # type: ignore[call-overload]
    windows = windows[:, :, ::s, ::t, :, :] 

    # We move the channel dimension nearer to the receptive fields
    # then reshape the matrix to group the first and last three dimensions.
    col_img = windows.transpose([0, 2, 3, 1, 4, 5])
    col_img = col_img.reshape(batches * h * w, c_in * p * q)

    # The stack of filters are then reshaped to flatten the receptive fields.
    col_f = f.reshape([c_out, c_in * p * q]).T

    # Finally, we conduct the matrix multiplication, reshape,
    # and transpose back to the correct arrangement.
    # The output shape is `(batches, c_out, h, w)`.
    conv = np.matmul(col_img, col_f).reshape([batches, h, w, c_out])
    return conv.transpose([0, 3, 1, 2])
