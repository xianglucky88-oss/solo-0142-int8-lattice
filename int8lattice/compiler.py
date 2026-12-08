from .feature_params import FeatureQuantization
from .lowering import lower, lower_feature
from .node import Dense
from .plan import Instruction, Plan
from .qparams import Quantization
from .topology import dependencies


def compile_graph(graph, calibration, *, weight_bits=None):
    if graph != calibration.graph:
        raise ValueError('calibration belongs to a different graph')
    precision = {} if weight_bits is None else dict(weight_bits)
    dense = {name: len(op.weights) for name, op in graph.active if isinstance(op, Dense)}
    channels = {name: [8] * count for name, count in dense.items()}
    for key, bits in precision.items():
        if (not isinstance(key, tuple) or len(key) != 2 or not isinstance(key[0], str) or key[0] not in dense
                or type(key[1]) is not int or not 0 <= key[1] < dense[key[0]]):
            raise ValueError('weight precision requires a reachable Dense output channel')
        channels[key[0]][key[1]] = bits
    parameters = calibration.quantization
    required = {'input', *(name for name, _ in graph.active)}
    if any(name not in parameters for name in required):
        raise ValueError('missing activation quantization parameters')
    feature_nodes = calibration.feature_nodes
    instructions = []
    for name, operator in graph.active:
        sources = dependencies(operator)
        source_params = tuple(parameters[source] for source in sources)
        output_params = parameters[name]
        width = graph.widths[name]
        if name in feature_nodes:
            if not isinstance(output_params, FeatureQuantization) or output_params.width != width:
                raise ValueError('feature activation requires per-feature output parameters')
            if any(not isinstance(item, FeatureQuantization) or item.width != graph.widths[source]
                   for item, source in zip(source_params, sources)):
                raise ValueError('feature activation requires per-feature source parameters')
            kernel = lower_feature(operator, source_params, output_params,
                                   tuple(channels[name]) if name in channels else 8)
        else:
            if isinstance(output_params, FeatureQuantization):
                raise ValueError('per-feature parameters found for a per-tensor node')
            if any(isinstance(item, FeatureQuantization) for item in source_params):
                raise ValueError('per-tensor node cannot consume per-feature activation parameters')
            if not isinstance(output_params, Quantization):
                raise ValueError('missing activation quantization parameters')
            kernel = lower(operator, source_params, output_params,
                           tuple(channels[name]) if name in channels else 8)
        instructions.append(Instruction(name, sources, kernel))
    input_params = parameters['input']
    if 'input' in feature_nodes and (not isinstance(input_params, FeatureQuantization)
                                     or input_params.width != graph.input_width):
        raise ValueError('feature input requires per-feature input parameters')
    return Plan(graph, input_params, tuple(instructions))
