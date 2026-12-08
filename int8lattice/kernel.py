from .add import run_add
from .dense import run_dense
from .packed import AddPlan, DensePlan
from .relu import run_relu


def dispatch(plan, arguments):
    if isinstance(plan, DensePlan):
        return run_dense(plan, *arguments)
    if isinstance(plan, AddPlan):
        return run_add(plan, *arguments)
    return run_relu(plan, *arguments)
