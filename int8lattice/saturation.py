from .arithmetic import clamp


def bound(values):
    codes = tuple(clamp(value) for value in values)
    return codes, sum(code != original for code, original in zip(codes, values, strict=True))
