from .add import run_add
from .dense import run_dense
from .feature_kernel import dispatch_feature
from .feature_packed import FeatureAddPlan, FeatureDensePlan, FeatureReluPlan
from .packed import AddPlan, DensePlan
from .relu import run_relu

FEATURE_PLANS = (FeatureDensePlan, FeatureAddPlan, FeatureReluPlan)


def dispatch(plan, arguments):
    if isinstance(plan, FEATURE_PLANS):
        return dispatch_feature(plan, arguments)
    if isinstance(plan, DensePlan):
        return run_dense(plan, *arguments)
    if isinstance(plan, AddPlan):
        return run_add(plan, *arguments)
    return run_relu(plan, *arguments)
