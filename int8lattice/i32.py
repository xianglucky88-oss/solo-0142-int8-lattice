"""Signed 32-bit device word model.

Every value that flows through this module is a Python ``int`` that is provably
inside the signed 32-bit range.  The primitives below are the *only* operations
the target device offers: wrap-around 32-bit add/sub, a multiply that is only
legal when the exact product also fits in 32 bits, and shift/mask helpers.
There is deliberately no 64-bit arithmetic anywhere in the device path; a
wider accumulator is synthesised out of two 32-bit words in
:mod:`int8lattice.device`.
"""

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
_MASK = (1 << 32) - 1


class DeviceAudit:
    """Optional counter proving every executed device op stayed in-word.

    ``word()`` already raises on any out-of-range operand or result; while an
    audit is active each primitive additionally records its op kind, so a
    deployment can report concrete operation counts alongside zero violations.
    """

    _active = None

    def __init__(self):
        self.counts = {}
        self.violations = 0

    def __enter__(self):
        DeviceAudit._active = self
        return self

    def __exit__(self, *exc):
        DeviceAudit._active = None
        return False

    @classmethod
    def _record(cls, kind):
        active = cls._active
        if active is not None:
            active.counts[kind] = active.counts.get(kind, 0) + 1

    @classmethod
    def _record_violation(cls):
        active = cls._active
        if active is not None:
            active.violations += 1


def word(value):
    """Assert that *value* is representable as a signed 32-bit device word."""
    if type(value) is not int or not INT32_MIN <= value <= INT32_MAX:
        DeviceAudit._record_violation()
        raise OverflowError('device operand escapes the signed 32-bit word')
    return value


def wrap(value):
    """Reduce an arbitrary host integer to its 32-bit two's-complement word."""
    wrapped = value & _MASK
    return wrapped - (1 << 32) if wrapped >> 31 else wrapped


def add(a, b):
    """Wrap-around signed 32-bit addition (the native ``+`` of the device)."""
    word(a)
    word(b)
    DeviceAudit._record('add')
    return wrap(a + b)


def add_unsigned32(a, b):
    """Add two non-negative quantities whose sum fits in unsigned 32 bits."""
    if type(a) is not int or type(b) is not int or a < 0 or b < 0 or a > _MASK or b > _MASK:
        DeviceAudit._record_violation()
        raise OverflowError('unsigned 32-bit operand out of range')
    total = a + b
    if total > _MASK:
        DeviceAudit._record_violation()
        raise OverflowError('unsigned 32-bit addition overflowed')
    DeviceAudit._record('add_unsigned32')
    return total


def sub(a, b):
    word(a)
    word(b)
    DeviceAudit._record('sub')
    return wrap(a - b)


def neg(a):
    word(a)
    DeviceAudit._record('neg')
    return wrap(-a)


def mul_exact(a, b):
    """Multiply two words, refusing any product that cannot fit in a word."""
    word(a)
    word(b)
    DeviceAudit._record('mul_exact')
    product = a * b
    return word(product)


def sra(a, shift):
    """Arithmetic right shift on a signed 32-bit word."""
    word(a)
    if type(shift) is not int or not 0 <= shift <= 31:
        raise ValueError('shift amount must be a non-negative 32-bit quantity')
    DeviceAudit._record('sra')
    if shift == 0:
        return a
    # Floor division gives the arithmetic (sign-extending) shift for negatives.
    return word(a // (1 << shift))


def srl(a, shift):
    """Logical right shift; the result is always non-negative and fits."""
    word(a)
    if type(shift) is not int or not 0 <= shift <= 31:
        raise ValueError('shift amount must be a non-negative 32-bit quantity')
    DeviceAudit._record('srl')
    return (a & _MASK) >> shift


def shl(a, shift):
    """Left shift whose masked result stays inside the signed word."""
    word(a)
    if type(shift) is not int or not 0 <= shift <= 31:
        raise ValueError('shift amount must be a non-negative 32-bit quantity')
    DeviceAudit._record('shl')
    return word((a << shift) & _MASK)


def and_mask(a, mask):
    word(a)
    word(mask)
    DeviceAudit._record('and_mask')
    return a & mask


def unsigned_less(a, b):
    """Unsigned comparison ``a < b`` using only signed word comparisons.

    Unsigned order differs from signed order solely by the top (sign) bit:
    a word whose top bit is set is the larger unsigned number.  When the top
    bits agree, signed and unsigned ordering coincide.
    """
    word(a)
    word(b)
    DeviceAudit._record('unsigned_less')
    a_top = a < 0
    b_top = b < 0
    if a_top != b_top:
        return b_top  # b carries the sign bit, hence b is the larger unsigned
    return a < b
