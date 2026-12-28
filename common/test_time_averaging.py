"""Test-time averaging over antithetic residual perturbations of the input."""

import torch

_GAMMA = 2.2


def _invgamma(y): return torch.clamp(y, min=0.) ** _GAMMA


def _gamma(x):    return torch.clamp(x, min=0.) ** (1. / _GAMMA)


def residual_antithetic(denoise_fn, y, alphas=(0.25, 0.5), w0=0.4, domain='srgb', clip=True):
    x0 = denoise_fn(y)
    y_b, x0_b = (_invgamma(y), _invgamma(x0)) if domain == 'invgamma' else (y, x0)
    r = y_b - x0_b
    zbar = 0
    for a in alphas:
        pair = []
        for s in (1.0, -1.0):
            v = x0_b + s * a * r
            v = _gamma(v) if domain == 'invgamma' else v
            pair.append(denoise_fn(v.clamp(0, 1) if clip else v))
        zbar = zbar + 0.5 * (pair[0] + pair[1])
    return w0 * x0 + (1.0 - w0) / len(alphas) * zbar
