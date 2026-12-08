def divide_nearest(numerator, denominator):
    """Round an integer ratio to nearest, breaking ties away from zero."""
    magnitude, remainder = divmod(abs(numerator), denominator)
    magnitude += 2 * remainder >= denominator
    return -magnitude if numerator < 0 else magnitude


def round_real(number):
    return divide_nearest(*number.as_integer_ratio())
