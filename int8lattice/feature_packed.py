from dataclasses import dataclass
from .feature_params import FeatureQuantization
from .requant import Multiplier


@dataclass(frozen=True)
class FeatureDenseChannel:
    weights: tuple[int, ...]
    weight_bits: int
    anchor_index: int
    bias: int
    output_multiplier: Multiplier


@dataclass(frozen=True)
class FeatureDensePlan:
    """Integer-only per-feature Dense with a single rounding per output channel.

    The bias is packed in the per-channel anchor feature domain. At runtime every weighted
    input term, the anchor term and the bias are normalized onto one common fixed-point scale
    using only integer multiply and shift, summed exactly, and converted to the output feature
    code with one nearest (ties away from zero) rounding. Python integers provide unlimited
    accumulator width, so no intermediate value wraps or saturates before the output clamp.
    """

    channels: tuple[FeatureDenseChannel, ...]
    input: FeatureQuantization
    output: FeatureQuantization
    input_multipliers: tuple[Multiplier, ...]


@dataclass(frozen=True)
class FeatureAddPlan:
    output: FeatureQuantization
    left: FeatureQuantization
    right: FeatureQuantization
    left_multipliers: tuple[Multiplier, ...]
    right_multipliers: tuple[Multiplier, ...]


@dataclass(frozen=True)
class FeatureReluPlan:
    output: FeatureQuantization
    source: FeatureQuantization
    multipliers: tuple[Multiplier, ...]
