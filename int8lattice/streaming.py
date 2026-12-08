from collections import deque
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType

from .accumulators import dot
from .packed import ConvPlan
from .requant import apply
from .saturation import bound
from .tensor import Tensor, quantize


@dataclass(frozen=True)
class NodeTrace:
    codes: tuple[int, ...]
    saturated: int
    samples: tuple[int, ...]


@dataclass(frozen=True)
class StreamOutput:
    position: int
    sample: int
    nodes: object
    output: Tensor


@dataclass(frozen=True)
class Delivery:
    outputs: tuple[StreamOutput, ...]
    saturated: int


def _coerce(sample, params, width):
    if isinstance(sample, Tensor):
        if sample.params != params:
            raise ValueError('input tensor uses different quantization parameters')
        codes, clipped = sample.values, 0
    else:
        tensor, clipped = quantize(sample, params)
        codes = tensor.values
    if len(codes) != width:
        raise ValueError('sample width differs from convolution input channels')
    return codes, clipped


def _conv_node(plan, window):
    values = [apply(((dot(window, plan.input.zero, channel.values, bias), scale),)) + plan.convolution.zero
              for channel, bias, scale in zip(plan.channels, plan.bias, plan.scales, strict=True)]
    return bound(values)


def _add_node(plan, conv_codes, anchor):
    values = [apply(((a - plan.convolution.zero, plan.left), (b - plan.input.zero, plan.right))) + plan.output.zero
              for a, b in zip(conv_codes, anchor, strict=True)]
    return bound(values)


def _window(plan, rows):
    spec = plan.spec
    return tuple(chain.from_iterable(rows[k * spec.dilation] for k in range(spec.kernel_size)))


def _position(plan, window, anchor, n, position):
    spec = plan.spec
    conv_codes, conv_saturated = _conv_node(plan, window)
    nodes = {'conv': NodeTrace(conv_codes, conv_saturated,
                               tuple(n - (spec.kernel_size - 1 - k) * spec.dilation for k in range(spec.kernel_size)))}
    if spec.residual:
        add_codes, add_saturated = _add_node(plan, conv_codes, anchor)
        nodes['residual'] = NodeTrace(tuple(anchor), 0, (n,))
        nodes['add'] = NodeTrace(add_codes, add_saturated, (n,))
        output = Tensor(add_codes, plan.output)
    else:
        output = Tensor(conv_codes, plan.convolution)
    return StreamOutput(position, n, MappingProxyType(nodes), output)


class ConvStream:
    """Independent streaming state for one interleaved sequence.

    Only the receptive field of recent samples is retained between
    fragments, so resident memory is bounded by the configured receptive
    field and channel count, never by the received sequence length.
    """

    def __init__(self, plan):
        if not isinstance(plan, ConvPlan):
            raise ValueError('expected a compiled convolution plan')
        self._plan = plan
        self._pending = deque(maxlen=plan.receptive_field)
        self._received = 0
        self._emitted = 0

    @property
    def plan(self):
        return self._plan

    @property
    def received(self):
        return self._received

    @property
    def emitted(self):
        return self._emitted

    @property
    def buffered(self):
        return len(self._pending)

    def push(self, fragment):
        plan = self._plan
        spec = plan.spec
        zero_row = (plan.input.zero,) * spec.channels_in
        outputs = []
        saturated = 0
        for sample in fragment:
            codes, clipped = _coerce(sample, plan.input, spec.channels_in)
            saturated += clipped
            self._pending.append(codes)
            n = self._received
            self._received += 1
            if n % spec.stride:
                continue
            pad = plan.receptive_field - len(self._pending)
            window = _window(plan, [zero_row] * pad + list(self._pending))
            outputs.append(_position(plan, window, codes, n, self._emitted))
            self._emitted += 1
        return Delivery(tuple(outputs), saturated)


def open_stream(plan):
    return ConvStream(plan)


def run_sequence(plan, samples):
    """Full-sequence reference: every output position by direct indexing."""
    if not isinstance(plan, ConvPlan):
        raise ValueError('expected a compiled convolution plan')
    rows = []
    saturated = 0
    for sample in samples:
        codes, clipped = _coerce(sample, plan.input, plan.spec.channels_in)
        rows.append(codes)
        saturated += clipped
    spec = plan.spec
    field = plan.receptive_field
    zero_row = (plan.input.zero,) * spec.channels_in
    outputs = []
    for position, n in enumerate(range(0, len(rows), spec.stride)):
        padded = [rows[m] if m >= 0 else zero_row for m in range(n - field + 1, n + 1)]
        outputs.append(_position(plan, _window(plan, padded), rows[n], n, position))
    return Delivery(tuple(outputs), saturated)
