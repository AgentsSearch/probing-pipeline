"""Scale and clamp behaviour of the BIRT update.

theta and the probe difficulty d share the [0, 1] scale used by the prior.
The 2PL update itself is unbounded, so it must not clamp: a clamp inside the
update would feed a distorted mean into the next probe. The final estimate is
reported on [0, 1] because downstream code blends it with cosine scores and
bins it for calibration.
"""

from __future__ import annotations

import pytest

from src.models.scoring import GaussianPrior
from src.scoring.birt import bayesian_update, score_agent
from tests.unit.test_birt_posterior import _brute_force, _probe


def test_update_is_not_clamped():
    """The 2PL ability is unbounded. A clamp inside the update would bias later updates."""
    prior = GaussianPrior(mu=0.95, sigma=0.5)
    post = bayesian_update(prior, _probe(d=0.9, a=2.0), 1.0)
    bf_mean, _ = _brute_force(0.95, 0.5, [(0.9, 2.0, 1.0)])
    assert bf_mean > 1.0
    assert post.mu > 1.0
    assert post.mu == pytest.approx(bf_mean, abs=0.03)


def test_final_theta_is_reported_on_unit_interval():
    """Downstream code (blending with cosine scores, ECE bins) expects theta in [0, 1]."""
    prior = GaussianPrior(mu=0.95, sigma=0.5)
    probes = [_probe(0.0, 0.5, "P1"), _probe(0.0, 0.5, "P2")]
    est = score_agent(prior, probes, [1.0, 1.0])
    assert 0.0 <= est.theta <= 1.0
