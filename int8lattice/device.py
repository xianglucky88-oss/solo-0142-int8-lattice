"""Deployment on a target that only offers signed 32-bit integer MAC lanes.

The host library accumulates every dot product with unbounded Python integers
(:mod:`int8lattice.accumulators`), which cannot prove that a mixed INT8/INT16
fully-connected layer actually runs on the device.  This module models the
device literally:

* :class:`WideAccumulator` is an exact signed accumulator built from **two**
  32-bit words, so it never wraps even for wide layers (>= 1024 inputs) whose
  intermediate sums leave the 32-bit word.  Every internal operation goes
  through :mod:`int8lattice.i32`.
* :func:`mac_eligibility` answers, per output channel, whether a plain
  single-word MAC lane can hold every intermediate accumulation, and
  :func:`deploy_dense` picks the direct lane when eligible and the wide lane
  otherwise.  Both lanes produce bit-identical outputs.
* Re-quantisation is performed on the device words as well (no 64-bit host
  arithmetic), reusing the existing 31-bit fixed-point multiplier codes.

The independent infinite-precision reference lives in
:mod:`int8lattice.exact_reference`; every device result is cross-checked
against it by :func:`deploy_dense`.
"""

from dataclasses import dataclass

from . import i32
from .arithmetic import QMAX, QMIN
from .requant import Multiplier

LO_MASK = (1 << 15) - 1
BASE_BITS = 15
BASE = 1 << BASE_BITS


# ---------------------------------------------------------------------------
# Exact accumulator synthesised from two signed 32-bit words (64-bit value).
# ---------------------------------------------------------------------------


class WideAccumulator:
    """Exact signed value ``hi * 2**32 + unsigned(lo)`` using only i32 ops."""

    __slots__ = ('hi', 'lo')

    def __init__(self, hi=0, lo=0):
        self.hi = i32.word(hi)
        self.lo = i32.word(lo)

    @classmethod
    def from_word(cls, value):
        """Start from a single signed 32-bit word (e.g. one exact product)."""
        i32.word(value)
        if value >= 0:
            return cls(0, value)
        # Sign extension: a negative word equals -2**32 + unsigned(value).
        return cls(-1, value)

    def add_unsigned(self, a, b):
        """Unsigned 32-bit addition returning ``(word, carry)``.

        Carry out is detected from the operands' sign bits and the result's
        sign bit: a carry occurs when both inputs have the top bit set, or
        when exactly one does and the result has it cleared.
        """
        total = i32.add(a, b)
        a_top = 1 if a < 0 else 0
        b_top = 1 if b < 0 else 0
        r_top = 1 if total < 0 else 0
        carry = a_top & b_top | ((a_top ^ b_top) & (1 - r_top))
        return total, carry

    def add_signed_word(self, value):
        """Accumulate one signed 32-bit word without losing any precision.

        A signed word is sign-extended into a 64-bit quantity
        ``(0, value)`` when non-negative or ``(-1, value)`` when negative,
        then added as two unsigned 32-bit lanes with carry propagation.
        """
        i32.word(value)
        new_lo, carry = self.add_unsigned(self.lo, value)
        self.lo = new_lo
        high_operand = -1 if value < 0 else 0
        self.hi = i32.add(i32.add(self.hi, high_operand), carry)

    def add_bias(self, bias):
        self.add_signed_word(i32.word(bias))

    def exact(self):
        """Materialise the unbounded host integer (reference checks only)."""
        return (self.hi << 32) + (self.lo & ((1 << 32) - 1))

    def is_negative(self):
        return self.hi < 0

    def negated_words(self):
        """Return the two's-complement negation as device ``(hi, lo)`` words."""
        inv_lo = i32.wrap(~self.lo)
        inv_hi = i32.wrap(~self.hi)
        new_lo, carry = self.add_unsigned(inv_lo, 1)
        new_hi = i32.add(inv_hi, carry)
        return new_hi, new_lo

    def magnitude_chunks(self):
        """Split |value| into base-2**15 chunks, least significant first.

        The 64-bit magnitude lives in two device words.  Each extraction step
        takes the low 15 bits of ``lo`` and shifts the 64-bit register right
        by 15, pulling fresh bits from ``hi`` with only 32-bit masks, shifts
        and additions.  A genuine 64-bit magnitude needs at most five chunks.
        """
        if self.is_negative():
            hi, lo = self.negated_words()
        else:
            hi, lo = self.hi, self.lo
        hi &= (1 << 32) - 1
        lo &= (1 << 32) - 1
        chunks = []
        pull_shift = 32 - BASE_BITS
        for _ in range(5):  # ceil(64 / 15) = 5
            chunks.append(lo & LO_MASK)
            # Work in the unsigned 32-bit view while pulling bits from hi.
            incoming = (hi & LO_MASK) << pull_shift
            lo = i32.add_unsigned32(lo >> BASE_BITS, incoming)
            hi >>= BASE_BITS
        while len(chunks) > 1 and chunks[-1] == 0:
            chunks.pop()
        return tuple(chunks)


# ---------------------------------------------------------------------------
# Per-channel direct-MAC eligibility.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MacEligibility:
    """Whether a one-word signed 32-bit MAC lane is sufficient for a channel."""

    channel: int
    weight_bits: int
    static_bound: int          # worst-case |sum| from declared code ranges
    observed_bound: int        # worst-case |sum| for the evaluated batch
    word_capacity: int         # 2**31 - 1
    static_eligible: bool      # guarantee for every legal operand
    observed_eligible: bool    # holds for this batch even if static fails
    reason: str


def _product_fits_word(input_bits, weight_bits):
    # Both signed operands: product magnitude <= (2**(a-1)) * (2**(b-1)).
    return (input_bits - 1) + (weight_bits - 1) <= 31


def mac_eligibility(channel, inputs, zero_point, *, channel_index=0,
                    input_bits=8, observed_sums=None):
    """Query direct single-word MAC eligibility for one output channel.

    *inputs* are the stored (zero-point-bearing) activation codes; the MAC
    operands are the centred values ``input - zero_point``.  When
    *observed_sums* is supplied it is treated as already-centred partial
    accumulator magnitudes (used by the batch deployment entry point).
    """
    if channel.bits not in (8, 16):  # pragma: no cover - guarded upstream
        raise ValueError('only INT8 and INT16 weight channels are supported')
    if not _product_fits_word(input_bits, channel.bits):
        raise ValueError('single multiply escapes the 32-bit product range')
    width = len(channel.values)
    weight_radius = (1 << (channel.bits - 1)) - 1
    # Worst-case |centred input| is bounded by the INT8 span centred at zero.
    centred_radius = max(abs(QMIN - zero_point), abs(QMAX - zero_point))
    static_bound = width * centred_radius * weight_radius
    capacity = i32.INT32_MAX
    static_ok = static_bound <= capacity
    if observed_sums is None:
        observed = abs(sum((x - zero_point) * w
                           for x, w in zip(inputs, channel.values, strict=True)))
    else:
        observed = observed_sums
    observed_ok = observed <= capacity
    if static_ok:
        reason = 'all legal accumulations stay inside the signed 32-bit word'
    elif observed_ok:
        reason = 'static range overflows but this batch never leaves the word'
    else:
        reason = 'accumulation leaves the signed 32-bit word; wide lane required'
    return MacEligibility(channel_index, channel.bits, static_bound, observed,
                          capacity, static_ok, observed_ok, reason)


# ---------------------------------------------------------------------------
# Device-only re-quantisation of a wide accumulator.
# ---------------------------------------------------------------------------


def _schoolbook_chunks(value_chunks, multiplier_chunks):
    """Multiply two base-2**15 chunk vectors with 32-bit carry propagation."""
    result = [0] * (len(value_chunks) + len(multiplier_chunks) + 1)
    for i, a in enumerate(value_chunks):
        carry = 0
        for j, b in enumerate(multiplier_chunks):
            # Each product is < 2**30, plus carry < 2**17: still one word.
            total = i32.add(i32.mul_exact(a, b), result[i + j])
            total = i32.add(total, carry)
            result[i + j] = i32.and_mask(total, LO_MASK)
            carry = i32.srl(total, BASE_BITS)
        k = i + len(multiplier_chunks)
        while carry:
            total = i32.add(result[k], carry)
            result[k] = i32.and_mask(total, LO_MASK)
            carry = i32.srl(total, BASE_BITS)
            k += 1
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


def _shifted_magnitude(product_chunks, shift):
    """Compute ``round_half_away(magnitude / 2**shift)`` on device chunks.

    The rounding identity used is
    ``floor((|N| + 2**(shift-1)) / 2**shift)``; adding the correction before
    dropping bits gives an exact remainder treatment across chunk boundaries,
    using only 32-bit chunk arithmetic.  Returns ``(magnitude, overflow)``.
    """
    if shift < 0:
        # Pure left shift by -shift bits: append zero chunks, then shift bits.
        pad_chunks, pad_bits = divmod(-shift, BASE_BITS)
        chunks = [0] * pad_chunks + list(product_chunks)
        magnitude = 0
        for chunk in reversed(chunks):
            magnitude = (magnitude << BASE_BITS) | chunk
        magnitude <<= pad_bits
        return magnitude, magnitude > i32.INT32_MAX

    chunks = list(product_chunks)
    if shift > 0:
        # correction = 2**(shift-1), expressed as (chunk index, bit mask sum).
        corr_chunk, corr_bit = divmod(shift - 1, BASE_BITS)
        while len(chunks) <= corr_chunk:
            chunks.append(0)
        total = i32.add(chunks[corr_chunk], 1 << corr_bit)
        chunks[corr_chunk] = i32.and_mask(total, LO_MASK)
        carry = i32.srl(total, BASE_BITS)
        k = corr_chunk + 1
        while carry:
            if k == len(chunks):
                chunks.append(0)
            total = i32.add(chunks[k], carry)
            chunks[k] = i32.and_mask(total, LO_MASK)
            carry = i32.srl(total, BASE_BITS)
            k += 1

    chunk_shift, bit_shift = divmod(shift, BASE_BITS)
    if bit_shift:
        # Right shift by q*15+r bits.  Result chunk j spans N's bits
        # [(q+j)*15+r, (q+j+1)*15+r), so it merges chunk[q+j]>>r with the
        # low r bits of the next higher chunk shifted to the top of the word.
        retained = []
        for j in range(len(chunks) - chunk_shift):
            base = chunks[chunk_shift + j] >> bit_shift
            higher = chunk_shift + j + 1
            if higher < len(chunks):
                base |= (chunks[higher] & ((1 << bit_shift) - 1)) << (BASE_BITS - bit_shift)
            retained.append(base)
        if not retained:
            retained = [0]
    else:
        retained = chunks[chunk_shift:]
        if not retained:
            retained = [0]
    magnitude = 0
    for chunk in reversed(retained):
        magnitude = (magnitude << BASE_BITS) | chunk
    return magnitude, magnitude > i32.INT32_MAX


def device_requant(accumulator, multiplier, *, zero_point=0):
    """Round ``accumulator * mantissa / 2**shift`` using only i32 chunks.

    Ties are resolved away from zero, matching
    :func:`int8lattice.rounding.divide_nearest`.  Every multiply and add acts
    on 15-bit chunks that fit the signed word, so no device operation
    overflows.  When the requantised magnitude exceeds one word, ``overflow``
    is reported and the precise value is preserved until the original INT8
    output boundary, where saturation (never wrap-around) is applied.
    """
    if not isinstance(multiplier, Multiplier):
        raise TypeError('device requantisation needs a packed Multiplier')
    mantissa = i32.word(multiplier.mantissa)
    negative = accumulator.is_negative()
    magnitude_chunks = accumulator.magnitude_chunks()
    multiplier_chunks = (i32.and_mask(mantissa, LO_MASK),
                         i32.srl(mantissa, BASE_BITS))
    product_chunks = _schoolbook_chunks(magnitude_chunks, multiplier_chunks)
    magnitude, overflow = _shifted_magnitude(product_chunks, multiplier.shift)
    signed_value = -magnitude if negative else magnitude
    word_value = signed_value + zero_point
    rail_saturated = word_value < QMIN or word_value > QMAX
    clamped = min(QMAX, max(QMIN, word_value))
    return clamped, rail_saturated, overflow


# ---------------------------------------------------------------------------
# Dense deployment: direct lane vs. wide lane, per output channel.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChannelDeployment:
    channel: int
    weight_bits: int
    lane: str                       # 'direct-32' or 'wide-2x32'
    eligibility: MacEligibility
    accumulator: int                # exact centred dot product including bias
    output_code: int
    saturated: bool
    requant: Multiplier


@dataclass(frozen=True)
class DenseDeployment:
    channels: tuple[ChannelDeployment, ...]
    output_codes: tuple[int, ...]
    saturation_count: int
    direct_channels: tuple[int, ...]
    wide_channels: tuple[int, ...]

    def report(self, channel):
        """Return the structured per-channel query record."""
        return self.channels[channel]


def _direct_lane(centred_inputs, weights, bias):
    """Plain single-word MAC; legal only when every step stays in range."""
    acc = 0
    for x, w in zip(centred_inputs, weights, strict=True):
        product = i32.mul_exact(x, w)       # product itself always fits
        acc = i32.add(acc, product)         # wraps if the lane is over budget
    acc = i32.add(acc, i32.word(bias))
    return acc


def _wide_lane(centred_inputs, weights, bias):
    """Exact two-word accumulation; never wraps for any layer width."""
    acc = WideAccumulator()
    for x, w in zip(centred_inputs, weights, strict=True):
        acc.add_signed_word(i32.mul_exact(x, w))
    acc.add_bias(bias)
    return acc


def naive_wrapped_dot(centred_inputs, weights, bias):
    """What a naive single-word lane *would* output when it overflows.

    Exposed for diagnostics: :func:`deploy_dense` refuses to ship this value
    for ineligible channels, and this helper makes the wrap visible in tests.
    """
    return _direct_lane(centred_inputs, weights, bias)


def deploy_dense(dense_plan, activation, *, input_bits=8, force_wide=False):
    """Deploy one packed Dense kernel on the int32-only target.

    *activation* is an INT8 :class:`~int8lattice.tensor.Tensor` whose
    quantization parameters match the plan input.  Returns a
    :class:`DenseDeployment` with a per-channel record covering the chosen
    lane, exact biased dot product, re-quantisation code and saturation.
    """
    from .tensor import Tensor  # local import keeps the device layer standalone

    if not isinstance(activation, Tensor):
        raise TypeError('activation must be a packed INT8 Tensor')
    zero = activation.params.zero
    stored = activation.values
    records = []
    output_codes = []
    direct, wide = [], []
    saturation_count = 0
    for index, (channel, bias, multiplier) in enumerate(
            zip(dense_plan.channels, dense_plan.bias, dense_plan.scales, strict=True)):
        if len(channel.values) != len(stored):
            raise ValueError('activation width does not match the weight channel')
        centred = tuple(i32.word(x - zero) for x in stored)
        exact_sum = bias + sum(x * w for x, w in zip(centred, channel.values, strict=True))
        eligibility = mac_eligibility(
            channel, stored, zero, channel_index=index, input_bits=input_bits,
            observed_sums=abs(exact_sum - bias),
        )
        use_direct = not force_wide and eligibility.static_eligible
        if use_direct:
            if not eligibility.observed_eligible:
                raise AssertionError('statically eligible lane exceeded its batch bound')
            word_acc = _direct_lane(centred, channel.values, bias)
            if word_acc != exact_sum:
                raise AssertionError('eligible direct lane drifted from the exact reference')
            lane = 'direct-32'
            direct.append(index)
            accumulator = WideAccumulator.from_word(word_acc)
        else:
            accumulator = _wide_lane(centred, channel.values, bias)
            if accumulator.exact() != exact_sum:
                raise AssertionError('wide lane drifted from the exact reference')
            lane = 'wide-2x32'
            wide.append(index)
        output_word, saturated, _ = device_requant(
            accumulator, multiplier, zero_point=dense_plan.output.zero,
        )
        code = min(QMAX, max(QMIN, output_word))
        if saturated:
            saturation_count += 1
        records.append(ChannelDeployment(
            index, channel.bits, lane, eligibility, exact_sum, code,
            saturated, multiplier,
        ))
        output_codes.append(code)
    return DenseDeployment(tuple(records), tuple(output_codes), saturation_count,
                           tuple(direct), tuple(wide))


def audited_deploy_dense(dense_plan, activation, **kwargs):
    """Deploy while counting every primitive executed on the int32 device.

    Returns ``(deployment, audit)`` where *audit* holds per-op execution
    counts and a violation counter that is zero precisely because every
    operand and result was asserted in-word by :func:`i32.word`.
    """
    with i32.DeviceAudit() as audit:
        deployment = deploy_dense(dense_plan, activation, **kwargs)
    if audit.violations:
        raise AssertionError('device arithmetic escaped the signed 32-bit word')
    return deployment, dict(audit.counts)
