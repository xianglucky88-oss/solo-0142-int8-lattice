from dataclasses import dataclass
from struct import pack

from .feature_packed import FeatureDensePlan
from .node import Dense
from .packed import DensePlan
from .weights import WeightChannel


@dataclass(frozen=True)
class WeightLayout:
    promoted: tuple[tuple[str, int], ...]
    payload_bytes: int


def dense_sizes(graph):
    return {(name, index): len(row) for name, op in graph.active if isinstance(op, Dense)
            for index, row in enumerate(op.weights)}


def feasible_layouts(graph, byte_budget, max_layouts):
    if any(type(value) is not int or value < 1 for value in (byte_budget, max_layouts)):
        raise ValueError('layout search budget and limit must be positive integers')
    sizes = dense_sizes(graph)
    baseline = sum(sizes.values())
    if baseline > byte_budget:
        raise ValueError(f'INT8 weights require {baseline} bytes')
    names = tuple(sorted(name for name in sizes if baseline + sizes[name] <= byte_budget))
    layouts = [WeightLayout((), baseline)]
    # Enumerate only feasible prefixes to bound work even for very wide graphs.
    stack = [((), 0, baseline)]
    while stack:
        chosen, start, total = stack.pop()
        for index in range(start, len(names)):
            name = names[index]
            size = total + sizes[name]
            if size <= byte_budget:
                promoted = (*chosen, name)
                layouts.append(WeightLayout(promoted, size))
                if len(layouts) > max_layouts:
                    raise ValueError('feasible layout count exceeds the explicit search limit')
                stack.append((promoted, index + 1, size))
    return tuple(sorted(layouts, key=lambda layout: (layout.payload_bytes, layout.promoted)))


def encode_weights(plan):
    """Serialize integer weight codes in execution order, excluding scales and bias."""
    payload = bytearray()
    for instruction in plan.instructions:
        if isinstance(instruction.kernel, (DensePlan, FeatureDensePlan)):
            for channel in instruction.kernel.channels:
                values = channel.values if isinstance(channel, WeightChannel) else channel.weights
                bits = channel.bits if isinstance(channel, WeightChannel) else channel.weight_bits
                kind = 'b' if bits == 8 else 'h'
                payload.extend(pack(f'<{len(values)}{kind}', *values))
    return bytes(payload)
