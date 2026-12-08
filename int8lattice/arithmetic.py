QMIN = -128
QMAX = 127
MIN_SCALE = 2.0 ** -200


def clamp(value):
    return min(QMAX, max(QMIN, value))
