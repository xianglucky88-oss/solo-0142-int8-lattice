"""Multiple fully-connected experts over a shared INT8 residual window.

The single gated dense branch of :mod:`int8lattice.fixtures` is generalised
to a bank of ``E`` fully-connected experts.  A whole inference window is routed
once by :func:`assign_experts` (max gate-code sum, lexicographic tie break,
per-expert window capacities).  Each row then consumes exactly two expert
computations; the two expert outputs are decoded to their real values, their
mean is added to the shared skip branch real value, and the fused vector goes
through the library's existing single rounding and saturation path
(:func:`int8lattice.tensor.quantize`).

Each expert owns activation quantization parameters derived from the float
reference outputs of exactly the calibration rows the same routing rule
assigns to it, plus its own per-channel weight scales.  An expert without any
calibration row blocks publication of the artifact.
"""

from dataclasses import dataclass
from types import MappingProxyType

from .dense import run_dense
from .expert_routing import (
    ExpertAllocationError,
    ExpertAssignment,
    assign_experts,
)
from .finite import vector
from .float_ops import apply_float
from .lowering import lower
from .node import Dense
from .qparams import Quantization, from_range
from .ranges import Extrema
from .tensor import Tensor, quantize


@dataclass(frozen=True)
class Expert:
    """One fully-connected expert definition (float weights and bias).

    It carries the same contract as :class:`int8lattice.node.Dense` without the
    graph source name: every expert consumes the shared ``input`` tensor.
    """

    weights: tuple[tuple[float, ...], ...]
    bias: tuple[float, ...]
    name: str = ''

    def __post_init__(self):
        if not isinstance(self.name, str):
            raise ValueError('expert name must be a string')
        object.__setattr__(self, 'weights',
                           tuple(vector(row) for row in self.weights))
        object.__setattr__(self, 'bias',
                           vector(self.bias, len(self.weights)))

    def as_dense(self):
        return Dense('input', self.weights, self.bias)


def _as_dense(op, what):
    if isinstance(op, Expert):
        return op.as_dense()
    if isinstance(op, Dense):
        return op
    raise ValueError(f'{what} must be a Dense or Expert definition')


@dataclass(frozen=True)
class ExpertBank:
    """A residual network whose gated branch is a bank of FC experts.

    All experts and the shared skip dense layer share the input width and the
    output width.  At least two experts are required because every input is
    routed to two different experts.
    """

    input_width: int
    experts: tuple
    skip: object

    def __post_init__(self):
        if type(self.input_width) is not int or self.input_width < 1:
            raise ValueError('input width must be a positive integer')
        experts = tuple(_as_dense(op, 'expert') for op in self.experts)
        if len(experts) < 2:
            raise ValueError('expert bank requires at least two experts')
        skip = _as_dense(self.skip, 'skip')
        output_widths = set()
        for index, op in enumerate(experts):
            if op.source != 'input':
                raise ValueError('every expert must consume the input tensor')
            if any(len(row) != self.input_width for row in op.weights):
                raise ValueError(
                    f'expert {index} weight shape differs from the input width')
            output_widths.add(len(op.weights))
        if skip.source != 'input':
            raise ValueError('the skip branch must consume the input tensor')
        if any(len(row) != self.input_width for row in skip.weights):
            raise ValueError('skip weight shape differs from the input width')
        output_widths.add(len(skip.weights))
        if len(output_widths) != 1:
            raise ValueError('experts and skip must share one output width')
        object.__setattr__(self, 'experts', experts)
        object.__setattr__(self, 'skip', skip)

    @property
    def expert_count(self):
        return len(self.experts)

    @property
    def output_width(self):
        return len(self.experts[0].weights)


class ExpertMeter:
    """Counters for expert computations in one window execution."""

    def __init__(self):
        self.rows = 0
        self.expert_computations = 0
        self.skip_computations = 0

    def record_row(self):
        self.rows += 1
        self.expert_computations += 2
        self.skip_computations += 1

    def as_dict(self):
        return {'rows': self.rows,
                'expert_computations': self.expert_computations,
                'skip_computations': self.skip_computations}


@dataclass(frozen=True)
class ExpertCalibration:
    """Per-expert ranges/qparams plus the calibration-window assignment."""

    bank: ExpertBank
    samples: int
    capacities: tuple[int, ...]
    assignment: ExpertAssignment
    ranges: object
    quantization: object


@dataclass(frozen=True)
class ExpertArtifact:
    """Published, compiled expert window plan (the deployable artifact)."""

    bank: ExpertBank
    input_params: Quantization
    output_params: Quantization
    expert_plans: tuple
    skip_plan: object
    capacities: tuple[int, ...]
    calibration: object = None

    @property
    def expert_count(self):
        return self.bank.expert_count


@dataclass(frozen=True)
class ExpertWindowPrediction:
    """Result of executing one whole routed window."""

    artifact: ExpertArtifact
    assignment: ExpertAssignment
    outputs: tuple
    saturation: object
    meter: ExpertMeter
    batch_size: object

    @property
    def codes(self):
        return tuple(tensor.values for tensor in self.outputs)

    @property
    def output(self):
        """Single-row view is unavailable for a window; returns the code matrix."""
        return self.codes

    @property
    def expert_computations(self):
        return self.meter.expert_computations


def gate_code_matrix(gate, samples, params):
    """Quantise a float gate dense layer into an ``N x E`` integer code matrix."""
    op = _as_dense(gate, 'gate')
    matrix = []
    saturated = 0
    for sample in samples:
        row = vector(sample, None)
        scores = apply_float(op, {'input': row})
        tensor, count = quantize(scores, params)
        matrix.append(tensor.values)
        saturated += count
    return tuple(matrix), saturated


def calibrate_experts(bank, samples, gate_codes, capacities):
    """Calibrate every expert using the same window routing rule.

    The calibration rows are routed with :func:`assign_experts`; each expert's
    activation range comes from the float reference outputs of the rows it is
    assigned.  An expert with no assigned row makes publication impossible and
    raises ``ValueError``.  An infeasible calibration window raises
    :class:`ExpertAllocationError` before any artifact exists.
    """
    rows = tuple(vector(sample, bank.input_width) for sample in samples)
    if not rows:
        raise ValueError('expert calibration set is empty')
    gates = tuple(tuple(row) for row in gate_codes)
    if len(gates) != len(rows):
        raise ValueError('gate code rows must align with calibration samples')

    assignment = assign_experts(gates, capacities)

    extrema = Extrema()
    for index, row in enumerate(rows):
        extrema.observe({'input': row})
        expert_outputs = tuple(
            apply_float(expert, {'input': row}) for expert in bank.experts)
        skip_output = apply_float(bank.skip, {'input': row})
        for expert in assignment.pairs[index]:
            extrema.observe({f'expert:{expert}': expert_outputs[expert]})
        first, second = assignment.pairs[index]
        fused = tuple(
            (expert_outputs[first][channel] + expert_outputs[second][channel])
            / 2.0 + skip_output[channel]
            for channel in range(bank.output_width))
        extrema.observe({'skip': skip_output})
        extrema.observe({'output': fused})

    unused = tuple(expert for expert, count in enumerate(assignment.counts)
                   if count == 0)
    if unused:
        raise ValueError(
            f'expert(s) {unused} received no calibration rows under the gate '
            'assignment; refusing to publish the expert artifact')

    quantization = {name: from_range(*limits)
                    for name, limits in extrema.bounds.items()}
    return ExpertCalibration(
        bank=bank,
        samples=len(rows),
        capacities=assignment.capacities,
        assignment=assignment,
        ranges=MappingProxyType(dict(extrema.bounds)),
        quantization=MappingProxyType(quantization),
    )


def _normalize_expert_bits(weight_bits, expert_count):
    """Split ``weight_bits`` into whole-specs and single-channel overrides.

    Returns ``(expert_specs, skip_spec, overrides)`` where each whole spec is
    ``8``/``16`` or a per-channel tuple, and ``overrides`` maps a target
    ``('expert', index)`` / ``('skip',)`` to ``{channel: bits}``.
    """
    expert_specs = [8] * expert_count
    skip_spec = 8
    overrides = {}

    def add_override(target, channel, bits):
        if type(bits) is not int or bits not in (8, 16):
            raise ValueError('weight precision must specify 8 or 16 bits')
        overrides.setdefault(target, {})[channel] = bits

    if weight_bits is None:
        return tuple(expert_specs), skip_spec, overrides
    if isinstance(weight_bits, dict):
        for key, bits in weight_bits.items():
            if key == 'skip':
                skip_spec = bits
            elif type(key) is int:
                if not 0 <= key < expert_count:
                    raise ValueError('weight precision expert index is out of range')
                expert_specs[key] = bits
            elif (isinstance(key, tuple) and len(key) == 2
                  and key[0] == 'skip' and type(key[1]) is int):
                add_override(('skip',), key[1], bits)
            elif (isinstance(key, tuple) and len(key) == 2
                  and type(key[0]) is int and type(key[1]) is int):
                expert, channel = key
                if not 0 <= expert < expert_count:
                    raise ValueError('weight precision expert index is out of range')
                add_override(('expert', expert), channel, bits)
            else:
                raise ValueError('unsupported expert weight precision key')
        return tuple(expert_specs), skip_spec, overrides
    if isinstance(weight_bits, (tuple, list)):
        if len(weight_bits) != expert_count:
            raise ValueError('weight_bits sequence must give one spec per expert')
        return tuple(weight_bits), skip_spec, overrides
    raise ValueError('weight_bits must be a mapping or a sequence')


def _apply_overrides(spec, channel_count, channel_overrides):
    """Apply single-channel bit overrides for one target and validate the spec."""
    if type(spec) is int:
        if spec not in (8, 16):
            raise ValueError('weight precision must specify 8 or 16 bits')
        widths = [spec] * channel_count
    else:
        widths = list(spec)
        if len(widths) != channel_count:
            raise ValueError('per-channel weight precision must match output channels')
    for channel, bits in channel_overrides.items():
        if not 0 <= channel < channel_count:
            raise ValueError('weight precision channel is out of range')
        widths[channel] = bits
    return tuple(widths)


def compile_experts(bank, calibration, *, weight_bits=None,
                    skip_weight_bits=8):
    """Compile a calibrated expert bank into a published :class:`ExpertArtifact`."""
    if calibration.bank != bank:
        raise ValueError('expert calibration belongs to a different expert bank')
    params = calibration.quantization
    required = {'input', 'output', 'skip',
                *(f'expert:{e}' for e in range(bank.expert_count))}
    if any(not isinstance(params.get(name), Quantization) for name in required):
        raise ValueError('missing expert activation quantization parameters')
    if any(count == 0 for count in calibration.assignment.counts):
        raise ValueError('every expert must receive calibration rows before publication')

    expert_specs, skip_spec, overrides = _normalize_expert_bits(
        weight_bits, bank.expert_count)
    if skip_weight_bits != 8:
        skip_spec = skip_weight_bits

    expert_bit_specs = tuple(
        _apply_overrides(spec, len(op.weights),
                         overrides.get(('expert', e), {}))
        for e, (op, spec) in enumerate(zip(bank.experts, expert_specs, strict=True)))
    skip_bit_spec = _apply_overrides(
        skip_spec, len(bank.skip.weights), overrides.get(('skip',), {}))

    expert_plans = tuple(
        lower(op, (params['input'],), params[f'expert:{e}'], spec)
        for e, (op, spec) in enumerate(zip(bank.experts, expert_bit_specs, strict=True)))
    skip_plan = lower(bank.skip, (params['input'],), params['skip'], skip_bit_spec)
    return ExpertArtifact(
        bank=bank,
        input_params=params['input'],
        output_params=params['output'],
        expert_plans=expert_plans,
        skip_plan=skip_plan,
        capacities=calibration.capacities,
        calibration=calibration,
    )


def publish_experts(bank, samples, gate_codes, capacities, *, weight_bits=None,
                    skip_weight_bits=8):
    """Calibrate and compile in one step; returns the published artifact."""
    calibration = calibrate_experts(bank, samples, gate_codes, capacities)
    return compile_experts(bank, calibration, weight_bits=weight_bits,
                           skip_weight_bits=skip_weight_bits)


def _prepare_inputs(artifact, samples):
    prepared = []
    input_saturation = 0
    for sample in samples:
        if isinstance(sample, Tensor):
            if sample.params != artifact.input_params:
                raise ValueError('input tensor uses different quantization parameters')
            if len(sample.values) != artifact.bank.input_width:
                raise ValueError('input tensor width differs from expert bank input')
            prepared.append(sample)
        else:
            row = vector(sample, artifact.bank.input_width)
            tensor, clipped = quantize(row, artifact.input_params)
            input_saturation += clipped
            prepared.append(tensor)
    return tuple(prepared), input_saturation


def _run_assigned_rows(artifact, inputs, assignment, meter, saturation,
                       start, stop):
    for index in range(start, stop):
        source = inputs[index]
        first, second = assignment.pairs[index]
        left, left_sat = run_dense(artifact.expert_plans[first], source)
        right, right_sat = run_dense(artifact.expert_plans[second], source)
        skip, skip_sat = run_dense(artifact.skip_plan, source)
        meter.record_row()

        saturation[f'expert:{first}'] += left_sat
        saturation[f'expert:{second}'] += right_sat
        saturation['skip'] += skip_sat

        left_real = left.real()
        right_real = right.real()
        skip_real = skip.real()
        fused = tuple(
            (left_real[channel] + right_real[channel]) / 2.0
            + skip_real[channel]
            for channel in range(artifact.bank.output_width))
        output, output_sat = quantize(fused, artifact.output_params)
        saturation['output'] += output_sat
        yield output


def execute_expert_window(artifact, samples, assignment, *, batch_size=None,
                          meter=None):
    """Execute an already assigned window; chunking never changes results.

    ``batch_size`` only slices the independent per-row execution loop; the
    global assignment is supplied by the caller and is never recomputed.
    """
    if not isinstance(assignment, ExpertAssignment):
        raise ValueError('execute_expert_window requires an ExpertAssignment')
    inputs, input_saturation = _prepare_inputs(artifact, samples)
    if len(inputs) != len(assignment.pairs):
        raise ValueError('sample count differs from the assignment window size')
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError('batch_size must be a positive integer')
    if meter is None:
        meter = ExpertMeter()
    saturation = {name: 0 for name in (
        'input', 'output', 'skip',
        *(f'expert:{e}' for e in range(artifact.expert_count)))}
    saturation['input'] = input_saturation

    outputs = []
    size = len(inputs)
    step = size if batch_size is None else batch_size
    for start in range(0, size, step):
        outputs.extend(_run_assigned_rows(
            artifact, inputs, assignment, meter, saturation,
            start, min(start + step, size)))
    return ExpertWindowPrediction(
        artifact=artifact,
        assignment=assignment,
        outputs=tuple(outputs),
        saturation=MappingProxyType(dict(saturation)),
        meter=meter,
        batch_size=batch_size,
    )


def predict_expert_window(artifact, samples, gate_codes, capacities=None, *,
                          batch_size=None, meter=None):
    """Route a whole window and execute it as one expert residual window.

    The assignment is solved once over the full window (max gate-code sum,
    lex tie break, per-expert capacity).  An infeasible window raises
    :class:`ExpertAllocationError` before any expert computation is metered.
    """
    if capacities is None:
        capacities = artifact.capacities
    samples = tuple(samples)
    gates = tuple(tuple(row) for row in gate_codes)
    if len(gates) != len(samples):
        raise ValueError('gate code rows must align with the inference window')
    # Routing first: rejection must leave the expert meter at zero.
    assignment = assign_experts(gates, capacities)
    return execute_expert_window(artifact, samples, assignment,
                                 batch_size=batch_size, meter=meter)


# Descriptive aliases for callers that prefer the workflow vocabulary.
predict_experts = predict_expert_window
predict_window = predict_expert_window
run_expert_window = predict_expert_window
allocate_expert_window = assign_experts
calibrate_expert_bank = calibrate_experts
compile_expert_plan = compile_experts
publish_expert_artifact = publish_experts
ExpertPlan = ExpertArtifact
Assignment = ExpertAssignment
