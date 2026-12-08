from .rounding import divide_nearest


def pack_bias(bias, input_scale, channel_scale):
    bn, bd = bias.as_integer_ratio()
    xn, xd = input_scale.as_integer_ratio()
    wn, wd = channel_scale.as_integer_ratio()
    return divide_nearest(bn * xd * wd, bd * xn * wn)
