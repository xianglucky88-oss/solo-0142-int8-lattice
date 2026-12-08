from dataclasses import dataclass
from math import fsum, isfinite
from types import MappingProxyType

from .accumulators import dot
from .arithmetic import QMAX, QMIN
from .finite import vector
from .node import Dense
from .packed import AddPlan, DensePlan
from .plan import Instruction, Plan
from .requant import apply
from .rounding import round_real
from .saturation import bound
from .tensor import Tensor, quantize
from .weights import WeightChannel


@dataclass(frozen=True)
class FineTuneStep:
    """One published step: batch loss before the update, latent weights and codes after it."""
    loss: float
    weights: object
    codes: object


@dataclass(frozen=True)
class FineTuning:
    steps: tuple
    plan: Plan


def _quantize_weights(weights, kernels):
    codes = {}
    for name, rows in weights.items():
        packed = []
        for row, channel in zip(rows, kernels[name].channels, strict=True):
            limit = (1 << (channel.bits - 1)) - 1
            packed.append(tuple(max(-limit, min(limit, round_real(value / channel.scale))) for value in row))
        codes[name] = tuple(packed)
    return codes


def _forward(plan, codes, source):
    """Replay the integer kernels, keeping pre-saturation values for sensitivity masks."""
    values, pre = {'input': source}, {}
    for instruction in plan.instructions:
        kernel = instruction.kernel
        arguments = tuple(values[name] for name in instruction.sources)
        if isinstance(kernel, DensePlan):
            raw = [apply(((dot(arguments[0].values, arguments[0].params.zero, channel, bias), scale),)) + kernel.output.zero
                   for channel, bias, scale in zip(codes[instruction.name], kernel.bias, kernel.scales, strict=True)]
        elif isinstance(kernel, AddPlan):
            left, right = arguments
            raw = [apply(((a - left.params.zero, kernel.left), (b - right.params.zero, kernel.right))) + kernel.output.zero
                   for a, b in zip(left.values, right.values, strict=True)]
        else:
            raw = [apply(((max(0, value - arguments[0].params.zero), kernel.scale),)) + kernel.output.zero
                   for value in arguments[0].values]
        clipped, _ = bound(raw)
        values[instruction.name], pre[instruction.name] = Tensor(clipped, kernel.output), raw
    return values, pre


def _backward(plan, codes, values, pre, target, gradients):
    """Straight-through sensitivities in dequantized units for one sample."""
    output = values[plan.graph.output]
    deltas = {plan.graph.output: [actual - goal for actual, goal in zip(output.real(), target, strict=True)]}
    for instruction in reversed(plan.instructions):
        delta = deltas[instruction.name]
        kernel = instruction.kernel
        saturated = tuple(not QMIN <= value <= QMAX for value in pre[instruction.name])
        if isinstance(kernel, DensePlan):
            source = values[instruction.sources[0]]
            real = source.real()
            rows = codes[instruction.name]
            scales = tuple(channel.scale for channel in kernel.channels)
            gradient, contribution = gradients[instruction.name], deltas.get(instruction.sources[0])
            if contribution is None:
                contribution = deltas[instruction.sources[0]] = [0.0] * len(real)
            for j, row in enumerate(rows):
                derivative = 0.0 if saturated[j] else delta[j]
                for i in range(len(real)):
                    gradient[j][i] += derivative * real[i]
                    contribution[i] += derivative * row[i] * scales[j]
        elif isinstance(kernel, AddPlan):
            for name in instruction.sources:
                contribution = deltas.get(name)
                if contribution is None:
                    contribution = deltas[name] = [0.0] * len(delta)
                for i in range(len(delta)):
                    contribution[i] += 0.0 if saturated[i] else delta[i]
        else:
            source = values[instruction.sources[0]]
            contribution = deltas.get(instruction.sources[0])
            if contribution is None:
                contribution = deltas[instruction.sources[0]] = [0.0] * len(delta)
            for i in range(len(delta)):
                if not saturated[i] and source.values[i] - source.params.zero > 0:
                    contribution[i] += delta[i]


def _materialize(plan, dataset):
    width = plan.graph.widths[plan.graph.output]
    samples = []
    for item in dataset:
        source, target = item
        if isinstance(source, Tensor):
            if source.params != plan.input_params:
                raise ValueError('input tensor uses different quantization parameters')
            tensor = source
        else:
            tensor, _ = quantize(source, plan.input_params)
        if len(tensor.values) != plan.graph.input_width:
            raise ValueError('input tensor width differs from graph input')
        samples.append((tensor, vector(target, width)))
    if not samples:
        raise ValueError('training set is empty')
    return samples


def _rebuild(plan, codes):
    instructions = []
    for instruction in plan.instructions:
        kernel = instruction.kernel
        if isinstance(kernel, DensePlan):
            channels = tuple(WeightChannel(tuple(row), channel.scale, channel.bits)
                             for row, channel in zip(codes[instruction.name], kernel.channels, strict=True))
            kernel = DensePlan(channels, kernel.bias, kernel.output, kernel.scales)
        instructions.append(Instruction(instruction.name, instruction.sources, kernel))
    return Plan(plan.graph, plan.input_params, tuple(instructions))


def _snapshot(weights):
    return MappingProxyType({name: tuple(tuple(row) for row in rows) for name, rows in weights.items()})


def finetune(plan, dataset, *, learning_rate, steps):
    """Supervised fine-tuning of latent real weights under the deployed integer semantics.

    Activation parameters, per-channel weight scales and biases stay frozen at the
    caller's plan values. Each step publishes the batch mean half squared error of the
    dequantized device output, then applies the batch-averaged straight-through gradient.
    """
    if not isfinite(learning_rate) or learning_rate < 0:
        raise ValueError('learning rate must be a nonnegative finite number')
    if type(steps) is not int or steps < 1:
        raise ValueError('fine-tuning requires a positive integer step count')
    samples = _materialize(plan, dataset)
    kernels = {instruction.name: instruction.kernel for instruction in plan.instructions
               if isinstance(instruction.kernel, DensePlan)}
    weights = {name: [list(row) for row in operator.weights]
               for name, operator in plan.graph.active if isinstance(operator, Dense) and name in kernels}
    records = []
    for _ in range(steps):
        codes = _quantize_weights(weights, kernels)
        gradients = {name: [[0.0] * len(row) for row in weights[name]] for name in weights}
        losses = []
        for source, target in samples:
            values, pre = _forward(plan, codes, source)
            output = values[plan.graph.output]
            losses.append(0.5 * fsum((actual - goal) ** 2 for actual, goal in zip(output.real(), target, strict=True)))
            _backward(plan, codes, values, pre, target, gradients)
        count = len(samples)
        for name, rows in weights.items():
            channels = kernels[name].channels
            for j, row in enumerate(rows):
                limit = (1 << (channels[j].bits - 1)) - 1
                scale = channels[j].scale
                for i in range(len(row)):
                    if -limit <= round_real(row[i] / scale) <= limit:
                        row[i] -= learning_rate * gradients[name][j][i] / count
        loss = fsum(value / count for value in losses)
        codes = _quantize_weights(weights, kernels)
        records.append(FineTuneStep(loss, _snapshot(weights), MappingProxyType(codes)))
    return FineTuning(tuple(records), _rebuild(plan, codes))
