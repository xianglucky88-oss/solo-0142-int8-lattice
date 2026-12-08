"""Bounded single-sample execution over a preassigned activation workspace."""

from dataclasses import dataclass
from types import MappingProxyType

from .bounded import live_byte_peak
from .kernel import dispatch
from .tensor import Tensor, quantize


@dataclass(frozen=True)
class BoundedPrediction:
    output: Tensor
    saturation: object
    observed_peak_bytes: int
    execution_count: int


def _quantization(bounded):
    params = {instruction.name: instruction.kernel.output
              for instruction in bounded.plan.instructions}
    params['input'] = bounded.plan.input_params
    return params


def _read(arena, offset, width, params):
    return Tensor(tuple(value - 256 if value > 127 else value
                        for value in arena[offset:offset + width]), params)


def _write(arena, offset, tensor):
    for index, code in enumerate(tensor.values):
        arena[offset + index] = code & 0xFF


def _width(graph, name):
    return graph.input_width if name == 'input' else graph.widths[name]


def run_bounded(bounded, sample):
    plan = bounded.plan
    if isinstance(sample, Tensor):
        if sample.params != plan.input_params:
            raise ValueError('input tensor uses different quantization parameters')
        source, clipped = sample, 0
    else:
        source, clipped = quantize(sample, plan.input_params)
    if len(source.values) != plan.graph.input_width:
        raise ValueError('input tensor width differs from graph input')

    arena = bytearray(bounded.arena_bytes)
    params = _quantization(bounded)
    input_event = next(event for event in bounded.events
                       if event.kind == 'alloc' and event.name == 'input')
    _write(arena, input_event.offset, source)

    saturation = {'input': clipped}
    executed = 0
    for step in bounded.steps:
        arguments = tuple(_read(arena, slot, _width(plan.graph, name), params[name])
                          for name, slot in zip(step.sources, step.source_slots, strict=True))
        output, count = dispatch(step.kernel, arguments)
        _write(arena, step.output_slot, output)
        saturation[step.name] = saturation.get(step.name, 0) + count
        executed += 1

    output_step = next(step for step in reversed(bounded.steps)
                       if step.name == plan.graph.output)
    output = _read(arena, output_step.output_slot,
                   _width(plan.graph, plan.graph.output), params[plan.graph.output])
    observed_peak = live_byte_peak(bounded.events)
    if observed_peak > bounded.activation_byte_budget or executed != bounded.execution_count:
        raise RuntimeError('bounded execution exceeded its published limits')
    if len(arena) != bounded.arena_bytes:
        raise RuntimeError('bounded execution exceeded its preassigned arena')
    return BoundedPrediction(output, MappingProxyType(saturation), observed_peak, executed)
