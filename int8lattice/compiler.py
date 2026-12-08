from .lowering import lower
from .plan import Instruction, Plan
from .qparams import Quantization
from .topology import dependencies


def compile_graph(graph, calibration):
    if graph != calibration.graph:
        raise ValueError('calibration belongs to a different graph')
    parameters = calibration.quantization
    required = {'input', *(name for name, _ in graph.active)}
    if any(not isinstance(parameters.get(name), Quantization) for name in required):
        raise ValueError('missing activation quantization parameters')
    instructions = []
    for name, operator in graph.active:
        sources = dependencies(operator)
        kernel = lower(operator, tuple(parameters[source] for source in sources), parameters[name])
        instructions.append(Instruction(name, sources, kernel))
    return Plan(graph, parameters['input'], tuple(instructions))
