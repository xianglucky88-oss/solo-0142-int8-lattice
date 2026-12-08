from .requant import apply
from .saturation import bound
from .tensor import Tensor


def run_add(plan, left, right):
    values = [apply(((a - left.params.zero, plan.left), (b - right.params.zero, plan.right))) + plan.output.zero
              for a, b in zip(left.values, right.values, strict=True)]
    codes, saturated = bound(values)
    return Tensor(codes, plan.output), saturated
