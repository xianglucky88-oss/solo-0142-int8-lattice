from types import MappingProxyType
from .kernel import dispatch
from .result import Prediction
from .tensor import Tensor, quantize


def predict(plan, sample):
    if isinstance(sample, Tensor):
        if sample.params != plan.input_params:
            raise ValueError('input tensor uses different quantization parameters')
        source, clipped = sample, 0
    else:
        source, clipped = quantize(sample, plan.input_params)
    if len(source.values) != plan.graph.input_width:
        raise ValueError('input tensor width differs from graph input')
    values, saturation = {'input': source}, {'input': clipped}
    for instruction in plan.instructions:
        output, count = dispatch(instruction.kernel, tuple(values[name] for name in instruction.sources))
        values[instruction.name], saturation[instruction.name] = output, count
    return Prediction(values[plan.graph.output], MappingProxyType(values), MappingProxyType(saturation))


def predict_many(plan, samples):
    """Run samples one by one; alignment by index makes this order and batching invariant."""
    rows = tuple(tuple(sample) for sample in samples)
    if not rows:
        raise ValueError('prediction set is empty')
    return tuple(predict(plan, row) for row in rows)
