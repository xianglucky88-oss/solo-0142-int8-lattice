from .lowering import lower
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
    if any(not isinstance(parameters.get(name), Quantization) for name in required):
        raise ValueError('missing activation quantization parameters')
    instructions = []
    for name, operator in graph.active:
        sources = dependencies(operator)
        kernel = lower(operator, tuple(parameters[source] for source in sources), parameters[name], tuple(channels[name]) if name in channels else 8)
        instructions.append(Instruction(name, sources, kernel))
    return Plan(graph, parameters['input'], tuple(instructions))
