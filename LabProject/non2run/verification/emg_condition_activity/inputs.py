"""Synthetic subject log-ratios. Expected answers are in the tests."""


def build():
    return [dict(name='mixed_directions', args=([-1., 0., 1., 2.],)),
            dict(name='positive_directions', args=([.1, .2, .4, .8],))]
