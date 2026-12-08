from dataclasses import dataclass, field
from types import MappingProxyType
from .shapes import infer_width
from .topology import reachable


@dataclass(frozen=True)
class Graph:
    input_width: int
    nodes: tuple
    output: str
    widths: object = field(init=False, repr=False, compare=False)
    active: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if type(self.input_width) is not int or self.input_width < 1:
            raise ValueError('input width must be a positive integer')
        known = {'input': self.input_width}
        nodes = tuple((name, op) for name, op in self.nodes)
        for name, op in nodes:
            if not isinstance(name, str) or not name or name in known:
                raise ValueError('operator names must be nonempty and unique')
            known[name] = infer_width(op, known)
        if not isinstance(self.output, str) or self.output not in known:
            raise ValueError('unknown output name')
        object.__setattr__(self, 'nodes', nodes)
        object.__setattr__(self, 'widths', MappingProxyType(known))
        object.__setattr__(self, 'active', reachable(nodes, self.output))
