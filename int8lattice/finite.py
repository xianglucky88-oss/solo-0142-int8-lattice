from math import isfinite


def vector(values, width=None):
    value = tuple(float(element) for element in values)
    if not value or (width is not None and len(value) != width) or not all(map(isfinite, value)):
        raise ValueError('expected a finite vector with the declared width')
    return value
