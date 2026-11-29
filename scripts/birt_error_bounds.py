"""Largest gap between the BIRT update and the exact posterior mean, for one and two probes.

Compares the corrected update (src.scoring.birt) and the pre-fix formula against a
grid posterior over the ranges the pipeline uses. No API calls.
Usage: python scripts/birt_error_bounds.py
"""
import itertools

import numpy as np


def sig(z):
    return 1 / (1 + np.exp(-z))


def exact(mu, s, items):
    t = np.linspace(mu - 10 * s, mu + 10 * s, 100001)
    lp = -0.5 * ((t - mu) / s) ** 2
    for d, a, x in items:
        p = sig(a * (t - d))
        lp = lp + x * np.log(p) + (1 - x) * np.log1p(-p)
    w = np.exp(lp - lp.max())
    w /= w.sum()
    return (w * t).sum()


def sequential(mu, s, items, fixed):
    P, m = 1 / s**2, mu
    for d, a, x in items:
        p = sig(a * (m - d))
        Pn = P + a * a * p * (1 - p)
        m = m + a * (x - p) / Pn if fixed else (m * P + a * (x - p)) / Pn
        P = Pn
    return m


MU, A, D, X = [0.05, 0.3, 0.5, 0.7, 0.95], [0.5, 1, 1.5, 2], [0, 0.25, 0.5, 0.75, 1], [0, 1]
for s in (0.3, 0.5):
    one = [(mu, [(d, a, x)]) for mu, a, d, x in itertools.product(MU, A, D, X)]
    two = [(mu, [(d1, a1, x1), (d2, a2, x2)]) for mu, a1, d1, x1, a2, d2, x2
           in itertools.product(MU, [0.5, 2], [0, 0.5, 1], X, [0.5, 2], [0, 0.5, 1], X)]
    for label, cases in (("one probe", one), ("two probes", two)):
        old = max(abs(sequential(mu, s, it, False) - exact(mu, s, it)) for mu, it in cases)
        new = max(abs(sequential(mu, s, it, True) - exact(mu, s, it)) for mu, it in cases)
        print(f"sigma0={s} {label}: old update max error {old:.3f}, corrected {new:.3f}")
