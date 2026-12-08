def dot(values, zero, weights, bias):
    return bias + sum((value - zero) * weight for value, weight in zip(values, weights, strict=True))
