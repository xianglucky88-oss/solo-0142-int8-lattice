class Extrema:
    def __init__(self):
        self.bounds = {}

    def observe(self, values):
        observe(self.bounds, values)


def observe(bounds, values):
    for name, vector in values.items():
        low, high = bounds.get(name, (0.0, 0.0))
        bounds[name] = (min(low, min(vector)), max(high, max(vector)))
