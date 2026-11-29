"""score_agent_results must return what is needed to re-score and to compare
prior and posterior calibration on the same pairs."""

from __future__ import annotations

import pytest

from src.models.alignment import AlignmentMap
from src.models.integration import ActionStep, CandidateAgent, ProbeExecutionResult
from src.models.probe import Probe, ProbePlan, RubricDimension
from src.models.scoring import GaussianPrior
from src.pipeline import AgentPipelineResult, ProbePipeline
from src.scoring.birt import score_agent
from src.scoring.prior import construct_prior


def _probe(pid: str, d: float, a: float) -> Probe:
    rubric = [
        RubricDimension(name="r1", weight=0.5, criteria="c", pass_threshold="p"),
        RubricDimension(name="r2", weight=0.5, criteria="c", pass_threshold="p"),
    ]
    return Probe(
        probe_id=pid, targets_subtask="S1", tool="t", arguments={},
        estimated_difficulty=d, discrimination=a, rubric=rubric,
        timeout_seconds=15, priority="PRIMARY",
    )


def _exec(pid: str, success: bool) -> ProbeExecutionResult:
    return ProbeExecutionResult(
        agent_id="ag1", probe_id=pid,
        output={"ok": True} if success else None,
        trajectory=[ActionStep(action="call_tool", tool_name="t",
                               result="ok" if success else None,
                               error=None if success else "boom", latency_ms=5)],
        latency_ms=5, success=success,
        error_info=None if success else "tool error",
    )


@pytest.fixture
def pipeline_result():
    agent = CandidateAgent(agent_id="ag1", score=0.6, documentation_quality=0.5)
    probes = [_probe("P1", 0.4, 1.5), _probe("P2", 0.7, 1.0)]
    plan = ProbePlan(query="q", agent_id="ag1", strategy="s", probes=probes, total_budget_seconds=30)
    alignment = AlignmentMap(agent_id="ag1", server_tool_count=1, tools_evaluated=1,
                             alignments=[], coverage_score=0.8)
    return AgentPipelineResult(agent=agent, alignment=alignment, probe_plan=plan, validated_plan=plan)


def test_prior_and_probe_parameters_are_returned(pipeline_result):
    pipe = ProbePipeline(llm=None, retriever=None)
    ranked = pipe.score_agent_results(pipeline_result, [_exec("P1", True), _exec("P2", False)])

    prior = construct_prior(retrieval_score=0.6, coverage_score=0.8, documentation_quality=0.5)
    assert ranked.prior_theta == pytest.approx(prior.mu)
    assert ranked.prior_sigma == pytest.approx(prior.sigma)
    assert ranked.scored_probes == [
        {"probe_id": "P1", "difficulty": 0.4, "discrimination": 1.5, "score": 1.0,
         "origin": "aligned", "grade_reason": "call returned without error"},
        {"probe_id": "P2", "difficulty": 0.7, "discrimination": 1.0, "score": 0.0,
         "origin": "aligned", "grade_reason": "call failed: tool error"},
    ]


def test_returned_record_reproduces_theta(pipeline_result):
    """The prior and the scored probes are enough to recompute theta exactly."""
    pipe = ProbePipeline(llm=None, retriever=None)
    ranked = pipe.score_agent_results(pipeline_result, [_exec("P1", True), _exec("P2", True)])
    probes = [_probe(r["probe_id"], r["difficulty"], r["discrimination"]) for r in ranked.scored_probes]
    est = score_agent(GaussianPrior(mu=ranked.prior_theta, sigma=ranked.prior_sigma),
                      probes, [r["score"] for r in ranked.scored_probes])
    assert est.theta == pytest.approx(ranked.theta)
    assert est.sigma == pytest.approx(ranked.sigma)
