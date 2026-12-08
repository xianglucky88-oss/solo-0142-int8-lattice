class FeatureExtrema:
    """Collect per-feature (low, high) extrema; every feature interval keeps zero inside."""

    def __init__(self):
        self.bounds = {}

    def observe(self, values):
        observe(self.bounds, values)


def observe(bounds, values):
    for name, vector in values.items():
        width = len(vector)
        current = bounds.get(name)
        if current is None:
            current = [(0.0, 0.0)] * width
        if len(current) != width:
            raise ValueError('feature width changed across samples')
        bounds[name] = [
            (min(low, float(value)), max(high, float(value)))
            for (low, high), value in zip(current, vector, strict=True)
        ]
