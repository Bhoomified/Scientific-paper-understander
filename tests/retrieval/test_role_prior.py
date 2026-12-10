
import pytest

from papertrace.retrieval.role_prior import RolePrior


def test_role_prior_fit_and_effect(tmp_path):
    prior = RolePrior.fit([("results", {"result": 1.0}), ("results", {"result": 0.5, "method": 0.5})], alpha=1.0)
    t = prior.table["results"]
    assert t["result"] == pytest.approx((1.5 + 1) / (2 + 5)) and sum(t.values()) == pytest.approx(1.0)
    assert prior.log_prior("results", {"result": 1.0}) > prior.log_prior("results", {"background": 1.0})
    assert prior.log_prior("unknown", {"result": 1.0}) == 0.0 and prior.log_prior("results", None) == 0.0
    prior.save(tmp_path / "p.json")
    assert RolePrior.load(tmp_path / "p.json").table == prior.table
