from dataclasses import dataclass
from .finite import vector


@dataclass(frozen=True)
class Conv1D:
    """Causal multi-channel convolution over a sequence of integer vectors.

    weights[channel][tap][input] holds one finite tap vector per kernel
    position. The left boundary is real zero, encoded as the input zero
    point. With residual enabled the strided input merges with the
    convolution at the same absolute sample position, so input and output
    channel counts must agree.
    """

    weights: tuple
    bias: tuple
    dilation: int = 1
    stride: int = 1
    residual: bool = True

    def __post_init__(self):
        if type(self.dilation) is not int or self.dilation < 1 or type(self.stride) is not int or self.stride < 1:
            raise ValueError('dilation and stride must be positive integers')
        if type(self.residual) is not bool:
            raise ValueError('residual must be a boolean')
        weights = tuple(tuple(vector(tap) for tap in channel) for channel in self.weights)
        if not weights or any(not channel for channel in weights):
            raise ValueError('convolution requires nonempty taps per output channel')
        taps = len(weights[0])
        if any(len(channel) != taps for channel in weights):
            raise ValueError('all output channels share the kernel size')
        width = len(weights[0][0])
        if any(len(tap) != width for channel in weights for tap in channel):
            raise ValueError('all taps share the input channel width')
        bias = vector(self.bias, len(weights))
        if self.residual and width != len(weights):
            raise ValueError('convolution-free residual requires equal input and output channels')
        object.__setattr__(self, 'weights', weights)
        object.__setattr__(self, 'bias', bias)

    @property
    def channels_out(self):
        return len(self.weights)

    @property
    def channels_in(self):
        return len(self.weights[0][0])

    @property
    def kernel_size(self):
        return len(self.weights[0])

    @property
    def receptive_field(self):
        return (self.kernel_size - 1) * self.dilation + 1
