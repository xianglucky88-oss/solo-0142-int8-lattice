"""Host-side packaging of compiled plans for initial and incremental deployment."""
import struct
from dataclasses import dataclass
from math import isfinite

from .artifact import (BIAS_MIN, BIAS_MAX, ChannelData, MAX_UPDATE_CHANNELS, NodeMeta,
                       OP_ADD, OP_DENSE, OP_RELU, TensorMeta, build_index, check_bias_range,
                       pack_record, version_of_index, write_package, write_update_package)
from .packed import AddPlan, DensePlan
from .plan import Instruction, Plan
from .requant import Multiplier
from .weights import WeightChannel


@dataclass(frozen=True)
class ChannelPatch:
    """Replacement integer state for one Dense output channel."""
    codes: tuple
    bits: int
    scale: float
    bias: int
    multiplier: Multiplier


@dataclass(frozen=True)
class InstallReceipt:
    version: str
    package_bytes: int
    payload_bytes: int
    nodes: int
    channels: int


@dataclass(frozen=True)
class UpdatePackageReceipt:
    base_version: str
    target_version: str
    channels: tuple
    package_bytes: int


def _plan_meta(plan):
    tensors = [TensorMeta('input', plan.input_params.scale, plan.input_params.zero)]
    tensor_index = {'input': 0}
    for instruction in plan.instructions:
        tensor_index[instruction.name] = len(tensors)
        tensors.append(TensorMeta(instruction.name, instruction.kernel.output.scale,
                                  instruction.kernel.output.zero))
    nodes = []
    first_channel = 0
    for instruction in plan.instructions:
        kernel = instruction.kernel
        sources = tuple(tensor_index[source] for source in instruction.sources)
        width = plan.graph.widths[instruction.name]
        output = tensor_index[instruction.name]
        if isinstance(kernel, DensePlan):
            nodes.append(NodeMeta(output, OP_DENSE, sources, width, first_channel, len(kernel.channels), ()))
            first_channel += len(kernel.channels)
        elif isinstance(kernel, AddPlan):
            params = (kernel.left.mantissa, kernel.left.shift, kernel.right.mantissa, kernel.right.shift)
            nodes.append(NodeMeta(output, OP_ADD, sources, width, 0, 0, params))
        else:
            nodes.append(NodeMeta(output, OP_RELU, sources, width, 0, 0,
                                  (kernel.scale.mantissa, kernel.scale.shift)))
    return tensors, nodes, tensor_index[plan.graph.output]


def _plan_stream(plan):
    def generate():
        for instruction in plan.instructions:
            kernel = instruction.kernel
            if isinstance(kernel, DensePlan):
                for channel, bias, scale in zip(kernel.channels, kernel.bias, kernel.scales, strict=True):
                    kind = 'b' if channel.bits == 8 else 'h'
                    codes = struct.pack(f'<{len(channel.values)}{kind}', *channel.values)
                    yield (channel.bits, channel.scale, bias, scale.mantissa, scale.shift, codes)
    return generate


def _plan_index(plan):
    records = bytearray()
    for bits, scale, bias, mantissa, shift, codes in _plan_stream(plan)():
        records += pack_record(bits, scale, bias, mantissa, shift, codes)
    tensors, nodes, _ = _plan_meta(plan)
    return build_index(tensors, nodes, bytes(records))


def plan_version(plan):
    """Version a compiled plan exactly as the deployment format sees it."""
    return version_of_index(_plan_index(plan))


def _check_plan_biases(plan):
    for instruction in plan.instructions:
        kernel = instruction.kernel
        if isinstance(kernel, DensePlan):
            for bias in kernel.bias:
                check_bias_range(bias)


def package_initial(plan, path):
    """Write an installable initial package for a compiled plan."""
    _check_plan_biases(plan)
    tensors, nodes, output_tensor = _plan_meta(plan)
    summary = write_package(path, input_width=plan.graph.input_width, tensors=tensors, nodes=nodes,
                            channel_stream=_plan_stream(plan), output_tensor=output_tensor)
    return InstallReceipt(summary.version, summary.package_bytes, summary.payload_bytes,
                          summary.nodes, summary.channels)


def replace_channels(plan, patches):
    """Build a new plan with the given Dense output channels replaced.

    Topology, shapes and activation quantization parameters are preserved; only
    the listed channels change weight codes, bit width, scale, bias and integer
    rescale multiplier.
    """
    if not patches:
        raise ValueError('at least one channel patch is required')
    dense = {instruction.name: instruction.kernel for instruction in plan.instructions
             if isinstance(instruction.kernel, DensePlan)}
    prepared = {}
    for key, patch in patches.items():
        if (not isinstance(key, tuple) or len(key) != 2 or key[0] not in dense
                or type(key[1]) is not int or not 0 <= key[1] < len(dense[key[0]].channels)):
            raise ValueError('channel patches require a reachable Dense output channel')
        kernel = dense[key[0]]
        width = len(kernel.channels[key[1]].values)
        codes = tuple(patch.codes)
        limit = (1 << (patch.bits - 1)) - 1 if patch.bits in (8, 16) else 0
        if not limit:
            raise ValueError('weight precision must specify 8 or 16 bits per output channel')
        if len(codes) != width or any(type(code) is not int or not -limit <= code <= limit for code in codes):
            raise ValueError('channel codes must match the channel width and bit width')
        if not isfinite(patch.scale) or patch.scale <= 0:
            raise ValueError('channel scale must be positive and finite')
        check_bias_range(patch.bias)
        multiplier = patch.multiplier
        if (not isinstance(multiplier, Multiplier) or type(multiplier.mantissa) is not int
                or not 0 < multiplier.mantissa <= BIAS_MAX
                or type(multiplier.shift) is not int or not -(1 << 31) <= multiplier.shift < 1 << 31):
            raise ValueError('channel rescale multiplier is outside the supported range')
        prepared[key] = ChannelPatch(codes, patch.bits, patch.scale, patch.bias, multiplier)
    instructions = []
    for instruction in plan.instructions:
        kernel = instruction.kernel
        relevant = [(channel, patch) for (name, channel), patch in prepared.items() if name == instruction.name]
        if not relevant:
            instructions.append(instruction)
            continue
        channels = list(kernel.channels)
        bias = list(kernel.bias)
        scales = list(kernel.scales)
        for channel, patch in relevant:
            channels[channel] = WeightChannel(patch.codes, patch.scale, patch.bits)
            bias[channel] = patch.bias
            scales[channel] = patch.multiplier
        instructions.append(Instruction(instruction.name, instruction.sources,
                                        DensePlan(tuple(channels), tuple(bias), kernel.output, tuple(scales))))
    return Plan(plan.graph, plan.input_params, tuple(instructions))


def _check_structure(base_plan, new_plan):
    if base_plan.input_params != new_plan.input_params:
        raise ValueError('activation quantization parameters must stay identical')
    graph, other = base_plan.graph, new_plan.graph
    if graph.input_width != other.input_width or graph.output != other.output:
        raise ValueError('graph shapes must stay identical')
    if len(base_plan.instructions) != len(new_plan.instructions):
        raise ValueError('graph topology must stay identical')
    for base, new in zip(base_plan.instructions, new_plan.instructions, strict=True):
        if base.name != new.name or base.sources != new.sources:
            raise ValueError('graph topology must stay identical')
        base_kernel, new_kernel = base.kernel, new.kernel
        if isinstance(base_kernel, DensePlan):
            if not isinstance(new_kernel, DensePlan):
                raise ValueError('graph topology must stay identical')
            if base_kernel.output != new_kernel.output or len(base_kernel.channels) != len(new_kernel.channels):
                raise ValueError('activation quantization parameters and shapes must stay identical')
        elif base_kernel != new_kernel:
            raise ValueError('activation quantization parameters must stay identical')


def _diff_channels(base_plan, new_plan):
    changes = []
    for node, (base, new) in enumerate(zip(base_plan.instructions, new_plan.instructions, strict=True)):
        base_kernel, new_kernel = base.kernel, new.kernel
        if not isinstance(base_kernel, DensePlan):
            continue
        for channel, (base_channel, new_channel) in enumerate(zip(base_kernel.channels, new_kernel.channels, strict=True)):
            if (base_channel != new_channel or base_kernel.bias[channel] != new_kernel.bias[channel]
                    or base_kernel.scales[channel] != new_kernel.scales[channel]):
                changes.append((node, channel))
    return changes


def package_update(base_plan, new_plan, path):
    """Write an incremental update package moving ``base_plan`` to ``new_plan``.

    Only Dense output channels may differ, at most eight per package; topology,
    shapes and activation quantization parameters must be identical.
    """
    _check_structure(base_plan, new_plan)
    _check_plan_biases(new_plan)
    changes = _diff_channels(base_plan, new_plan)
    if not changes:
        raise ValueError('no channel differences to deploy')
    if len(changes) > MAX_UPDATE_CHANNELS:
        raise ValueError('an update package must touch between 1 and 8 channels')
    base_version = plan_version(base_plan)
    target_version = plan_version(new_plan)
    channels = []
    for node, channel in changes:
        kernel = new_plan.instructions[node].kernel
        packed = kernel.channels[channel]
        kind = 'b' if packed.bits == 8 else 'h'
        codes = struct.pack(f'<{len(packed.values)}{kind}', *packed.values)
        multiplier = kernel.scales[channel]
        channels.append(ChannelData(node, channel, packed.bits, packed.scale, kernel.bias[channel],
                                    multiplier.mantissa, multiplier.shift, codes))
    size = write_update_package(path, base_version=base_version, target_version=target_version,
                                channels=channels)
    names = tuple((new_plan.instructions[node].name, channel) for node, channel in changes)
    return UpdatePackageReceipt(base_version, target_version, names, size)
