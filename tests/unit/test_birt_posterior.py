"""Check the BIRT update against a brute-force posterior.

The update in ``src.scoring.birt`` is a one-step Laplace (Newton) approximation
to the posterior of a 2PL model with a Gaussian prior:

    theta ~ N(mu, sigma^2)
    P(pass | theta) = sigmoid(a * (theta - d))

These tests compute the exact posterior on a dense grid and check that the
approximation stays close to it. They also check two properties any correct
update must have: an observation equal to its prediction leaves the mean where
it was, and a pass never lowers the mean.
"""

from __future__ import annotations

import itertools


import numpy as np
import pytest

from src.models.probe import Probe, RubricDimension
from src.models.scoring import GaussianPrior
from src.scoring.birt import _sigmoid, bayesian_update, score_agent


def _probe(d: float, a: float, probe_id: str = "P1") -> Probe:
    rubric = [
        RubricDimension(name="r1", weight=0.5, criteria="c", pass_threshold="p"),
        RubricDimension(name="r2", weight=0.5, criteria="c", pass_threshold="p"),
    ]
    return Probe(
        probe_id=probe_id, targets_subtask="S1", tool="t", arguments={},
        estimated_difficulty=d, discrimination=a, rubric=rubric,
        timeout_seconds=15, priority="PRIMARY",
    )


def _brute_force(mu: float, sigma: float, items: list[tuple[float, float, float]]):
    """Exact posterior mean and sd on a grid. items = [(d, a, x), ...]."""
    theta = np.linspace(mu - 10 * sigma, mu + 10 * sigma, 200_001)
    log_post = -0.5 * ((theta - mu) / sigma) ** 2
    for d, a, x in items:
        p = 1.0 / (1.0 + np.exp(-a * (theta - d)))
        log_post = log_post + x * np.log(p) + (1 - x) * np.log1p(-p)
    w = np.exp(log_post - log_post.max())
    w /= w.sum()
    mean = float((w * theta).sum())
    sd = float(np.sqrt((w * (theta - mean) ** 2).sum()))
    return mean, sd


# Ranges used by the pipeline: prior mu in [0.05, 0.95], prior sigma 0.3 or 0.5,
# difficulty in [0, 1], discrimination in [0.5, 2.0], binary or fractional score.
_GRID = list(itertools.product(
    [0.05, 0.3, 0.5, 0.7, 0.95],   # mu
    [0.3, 0.5],                    # sigma
    [0.5, 1.0, 2.0],               # a
    [0.0, 0.5, 1.0],               # d
    [0.0, 0.5, 1.0],               # x
))


@pytest.mark.parametrize("mu,sigma,a,d,x", _GRID)
def test_single_update_matches_brute_force(mu, sigma, a, d, x):
    post = bayesian_update(GaussianPrior(mu=mu, sigma=sigma), _probe(d, a), x)
    bf_mean, bf_sd = _brute_force(mu, sigma, [(d, a, x)])
    if not 0.0 <= bf_mean <= 1.0:
        pytest.skip("exact mean leaves [0, 1]; the in-update clamp is handled separately")
    assert post.mu == pytest.approx(bf_mean, abs=0.03)
    assert post.sigma == pytest.approx(bf_sd, abs=0.015)


@pytest.mark.parametrize("mu,sigma", [(0.2, 0.3), (0.5, 0.3), (0.8, 0.3), (0.5, 0.5)])
@pytest.mark.parametrize("x1,x2", [(1.0, 1.0), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)])
def test_two_probe_sequence_matches_brute_force(mu, sigma, x1, x2):
    probes = [_probe(0.4, 1.5, "P1"), _probe(0.7, 1.0, "P2")]
    est = score_agent(GaussianPrior(mu=mu, sigma=sigma), probes, [x1, x2])
    bf_mean, bf_sd = _brute_force(mu, sigma, [(0.4, 1.5, x1), (0.7, 1.0, x2)])
    if not 0.0 <= bf_mean <= 1.0:
        pytest.skip("exact mean leaves [0, 1]; the in-update clamp is handled separately")
    assert est.theta == pytest.approx(bf_mean, abs=0.04)
    assert est.sigma == pytest.approx(bf_sd, abs=0.02)


@pytest.mark.parametrize("mu", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("a,d", [(1.0, 0.5), (2.0, 0.2), (0.5, 0.9)])
def test_unsurprising_observation_leaves_mean_unchanged(mu, a, d):
    """If the observed score equals the predicted probability, the mean must not move."""
    p = _sigmoid(a * (mu - d))
    post = bayesian_update(GaussianPrior(mu=mu, sigma=0.3), _probe(d, a), p)
    assert post.mu == pytest.approx(mu, abs=1e-9)


def test_pass_never_lowers_mean_for_strong_agent():
    """Regression for the dropped prior term: this pass used to lower the mean."""
    prior = GaussianPrior(mu=0.9, sigma=0.3)
    post = bayesian_update(prior, _probe(d=0.2, a=2.0), 1.0)
    assert post.mu > prior.mu


@pytest.mark.parametrize("mu", [0.05, 0.5, 0.95])
@pytest.mark.parametrize("a,d", [(0.5, 0.0), (1.0, 0.5), (2.0, 1.0)])
def test_pass_raises_and_fail_lowers(mu, a, d):
    prior = GaussianPrior(mu=mu, sigma=0.3)
    assert bayesian_update(prior, _probe(d, a), 1.0).mu > mu
    assert bayesian_update(prior, _probe(d, a), 0.0).mu < mu


def test_precision_adds_information():
    prior = GaussianPrior(mu=0.5, sigma=0.3)
    a, d = 1.5, 0.4
    p = _sigmoid(a * (0.5 - d))
    post = bayesian_update(prior, _probe(d, a), 1.0)
    assert 1 / post.sigma**2 == pytest.approx(1 / 0.3**2 + a * a * p * (1 - p))
