"""Coverage changes (29 Nov 2026): task-level fallback probes, graded probe
outcomes, configurable prior sigma and discrimination, presets.

All LLM calls use fakes. Nothing here touches a network.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import src.pipeline as pipeline_module
from src.models.alignment import AlignmentMap
from src.models.integration import ActionStep, CandidateAgent, InlineTool, ProbeExecutionResult
from src.models.probe import Probe, ProbePlan, RubricDimension
from src.models.scoring import GaussianPrior
from src.models.task import SubtaskNode, TaskDAG
from src.pipeline import AgentPipelineResult, PipelineConfig, ProbePipeline
from src.scoring.birt import score_agent
from src.scoring.grader import (
    GradingError,
    LLMProbeGrader,
    ProbeGrade,
    SuccessGrader,
)
from src.scoring.prior import construct_prior
from src.stages.probe_generation import FALLBACK_SUBTASK_ID, generate_probe_plan


# ── helpers ──


class FakeLLM:
    """Returns queued JSON responses and records prompts."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.call_log: list = []

    def complete_json(self, prompt, *, system=None, max_tokens=4096):
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError("unexpected LLM call")
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _dag() -> TaskDAG:
    return TaskDAG(
        query="Find open issues about memory leaks in the repo",
        intent="search",
        domain="software",
        nodes=[
            SubtaskNode(id="S1", description="Search issues by keyword", capability="search",
                        difficulty=0.4, is_discriminative=True),
            SubtaskNode(id="S2", description="Filter to open issues", capability="filter",
                        difficulty=0.3, is_discriminative=False),
        ],
        edges=[("S1", "S2")],
        critical_path=["S1", "S2"],
        estimated_difficulty=0.45,
    )


def _empty_alignment(agent_id="srv") -> AlignmentMap:
    return AlignmentMap(agent_id=agent_id, server_tool_count=2, tools_evaluated=0,
                        alignments=[], coverage_score=0.0, unmatched_subtasks=["S1", "S2"])


_TOOLS = [
    {"name": "search_issues", "description": "Search issues",
     "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}},
    {"name": "list_repos", "description": "List repositories", "input_schema": {}},
]


def _rubric_json():
    return [
        {"name": "relevance", "weight": 0.5, "criteria": "c", "pass_threshold": "p"},
        {"name": "correctness", "weight": 0.5, "criteria": "c", "pass_threshold": "p"},
    ]


def _fallback_item(tool="search_issues", args=None, target="S1", **kw):
    item = {"targets_subtask": target, "tool": tool,
            "arguments": {"q": "memory leak"} if args is None else args,
            "estimated_difficulty": 0.5, "discrimination": 1.2,
            "rubric": _rubric_json(), "timeout_seconds": 20, "priority": "PRIMARY"}
    item.update(kw)
    return item


def _rubric():
    return [RubricDimension(name="r1", weight=0.5, criteria="c", pass_threshold="p"),
            RubricDimension(name="r2", weight=0.5, criteria="c", pass_threshold="p")]


def _probe(pid, d=0.5, a=1.0, origin="aligned", target="S1"):
    return Probe(probe_id=pid, targets_subtask=target, tool="t", arguments={"q": "x"},
                 estimated_difficulty=d, discrimination=a, rubric=_rubric(),
                 timeout_seconds=15, priority="PRIMARY", origin=origin)


def _exec(pid, success=True, output=None):
    return ProbeExecutionResult(
        agent_id="ag1", probe_id=pid,
        output=output if output is not None else ({"items": [1]} if success else None),
        trajectory=[ActionStep(action="call_tool", tool_name="t",
                               result="ok" if success else None,
                               error=None if success else "boom", latency_ms=5)],
        latency_ms=5, success=success, error_info=None if success else "tool error",
    )


def _scored_result(probes):
    agent = CandidateAgent(agent_id="ag1", score=0.6, documentation_quality=0.5)
    plan = ProbePlan(query=_dag().query, agent_id="ag1", strategy="s", probes=probes,
                     total_budget_seconds=30)
    alignment = AlignmentMap(agent_id="ag1", server_tool_count=1, tools_evaluated=1,
                             alignments=[], coverage_score=0.8)
    return AgentPipelineResult(agent=agent, alignment=alignment, probe_plan=plan,
                               validated_plan=plan, dag=_dag())


class FixedGrader:
    def __init__(self, scores):
        self.scores = list(scores)
        self.calls = []

    def grade(self, query, subtask, tool, arguments, output, *, error=None, rubric=None):
        self.calls.append((query, subtask, tool, error))
        s = self.scores[len(self.calls) - 1]
        if isinstance(s, Exception):
            raise s
        return ProbeGrade(s, f"fixed {s}")


# ── Probe origin ──


def test_probe_origin_defaults_to_aligned_and_is_checked():
    assert _probe("P1").origin == "aligned"
    with pytest.raises(ValueError):
        _probe("P1", origin="other")


# ── Task-level fallback in Stage 3 ──


def test_no_fallback_keeps_march_empty_plan():
    llm = FakeLLM()
    plan = generate_probe_plan(_dag().query, _dag(), _empty_alignment(), llm,
                               server_tools=_TOOLS)
    assert plan.probes == []
    assert plan.strategy == "discriminative_critical_path"
    assert llm.prompts == []


def test_fallback_plans_from_whole_query_and_all_tools():
    llm = FakeLLM({"probes": [_fallback_item(), _fallback_item("list_repos", args={}, target="S9")]})
    plan = generate_probe_plan(_dag().query, _dag(), _empty_alignment(), llm,
                               budget=2, fallback=True, server_tools=_TOOLS)
    assert plan.strategy == "task_level_fallback"
    assert [p.origin for p in plan.probes] == ["fallback", "fallback"]
    assert [p.tool for p in plan.probes] == ["search_issues", "list_repos"]
    # Unknown subtask ids fall back to the whole task.
    assert plan.probes[0].targets_subtask == "S1"
    assert plan.probes[1].targets_subtask == FALLBACK_SUBTASK_ID
    # The planner saw the whole query and every tool.
    prompt = llm.prompts[0]
    assert _dag().query in prompt
    assert "search_issues" in prompt and "list_repos" in prompt


def test_fallback_drops_unknown_tools_duplicates_and_respects_budget():
    llm = FakeLLM({"probes": [
        _fallback_item("delete_everything"),
        _fallback_item(),
        _fallback_item(),  # duplicate
        _fallback_item(args={"q": "leak"}),
        _fallback_item(args={"q": "third"}),
    ]})
    plan = generate_probe_plan(_dag().query, _dag(), _empty_alignment(), llm,
                               budget=2, fallback=True, server_tools=_TOOLS)
    assert [p.arguments for p in plan.probes] == [{"q": "memory leak"}, {"q": "leak"}]


def test_fallback_without_tools_makes_no_llm_call():
    llm = FakeLLM()
    plan = generate_probe_plan(_dag().query, _dag(), _empty_alignment(), llm,
                               fallback=True, server_tools=[])
    assert plan.probes == [] and llm.prompts == []


def test_fallback_rejects_out_of_range_difficulty():
    llm = FakeLLM({"probes": [_fallback_item(estimated_difficulty=3.0)]})
    plan = generate_probe_plan(_dag().query, _dag(), _empty_alignment(), llm,
                               fallback=True, server_tools=_TOOLS)
    assert plan.probes == []


# ── Fallback through the pipeline (Stages 2-4) ──


def _agent_with_tools():
    return CandidateAgent(
        agent_id="srv", score=0.5,
        tools=[InlineTool(name=t["name"], description=t["description"], input_schema=t["input_schema"])
               for t in _TOOLS],
    )


def test_pipeline_fallback_probe_survives_validation(monkeypatch):
    monkeypatch.setattr(pipeline_module, "align_tools_for_agent",
                        lambda *a, **k: _empty_alignment())
    llm = FakeLLM({"probes": [
        _fallback_item(),                       # valid
        _fallback_item(args={"wrong": "x"}),    # missing required "q"
        _fallback_item("list_repos", args={}),  # no parameters needed
    ]})
    pipe = ProbePipeline(llm=llm, retriever=MagicMock(),
                         config=PipelineConfig(fallback_probe=True, probe_budget=3))
    result = pipe.run_stages_2_to_4_for_agent(_dag(), _agent_with_tools())
    assert result.error_code is None
    assert [p.tool for p in result.validated_plan.probes] == ["search_issues", "list_repos"]
    assert all(p.origin == "fallback" for p in result.validated_plan.probes)


def test_pipeline_march_config_leaves_unmatched_agent_unprobed(monkeypatch):
    monkeypatch.setattr(pipeline_module, "align_tools_for_agent",
                        lambda *a, **k: _empty_alignment())
    pipe = ProbePipeline(llm=FakeLLM(), retriever=MagicMock())
    result = pipe.run_stages_2_to_4_for_agent(_dag(), _agent_with_tools())
    assert result.validated_plan.probes == []


def test_server_tools_fall_back_to_tool_index():
    from src.tool_index.indexer import ToolRecord
    retriever = MagicMock()
    retriever.tools = [ToolRecord(tool_name="a", server_id="srv", description="d"),
                       ToolRecord(tool_name="b", server_id="other", description="d")]
    pipe = ProbePipeline(llm=None, retriever=retriever)
    tools = pipe._server_tools(CandidateAgent(agent_id="srv", score=0.5))
    assert [t["name"] for t in tools] == ["a"]


# ── Graders ──


def test_success_grader_is_the_march_rule():
    g = SuccessGrader()
    assert g.grade("q", "s", "t", {}, {"x": 1}).score == 1.0
    assert g.grade("q", "s", "t", {}, None, error="boom").score == 0.0


def test_llm_grader_scores_and_clamps():
    llm = FakeLLM({"score": 0.7, "reason": "relevant but partial"}, {"score": 1.4, "reason": "x"})
    g = LLMProbeGrader(llm)
    first = g.grade("find leaks", "search issues", "search_issues", {"q": "leak"},
                    {"items": ["#12 memory leak"]}, rubric=_rubric())
    assert first == ProbeGrade(0.7, "relevant but partial")
    assert g.grade("q", "s", "t", {}, "out").score == 1.0
    prompt = llm.prompts[0]
    assert "find leaks" in prompt and "search issues" in prompt and "#12 memory leak" in prompt
    assert '"r1"' in prompt  # rubric shown


def test_llm_grader_failed_call_scores_zero_without_llm():
    llm = FakeLLM()
    grade = LLMProbeGrader(llm).grade("q", "s", "t", {}, None, error="timeout")
    assert grade.score == 0.0 and llm.prompts == []


@pytest.mark.parametrize("response", [{"reason": "no score"}, {"score": "high"},
                                      {"score": float("nan")}, RuntimeError("provider down")])
def test_llm_grader_raises_when_it_cannot_grade(response):
    with pytest.raises(GradingError):
        LLMProbeGrader(FakeLLM(response)).grade("q", "s", "t", {}, "out")


def test_llm_grader_truncates_long_output():
    llm = FakeLLM({"score": 0.5, "reason": ""})
    LLMProbeGrader(llm, max_output_chars=100).grade("q", "s", "t", {}, "x" * 5000)
    assert "x" * 101 not in llm.prompts[0]
    assert "truncated, 4900 more characters" in llm.prompts[0]


# ── Scoring with graders and overrides ──


def test_graded_scores_feed_birt():
    probes = [_probe("P1", 0.4, 1.5), _probe("P2", 0.7, 1.0, origin="fallback", target="TASK")]
    grader = FixedGrader([0.8, 0.3])
    pipe = ProbePipeline(llm=None, retriever=None, grader=grader)
    ranked = pipe.score_agent_results(_scored_result(probes), [_exec("P1"), _exec("P2")])

    assert [r["score"] for r in ranked.scored_probes] == [0.8, 0.3]
    assert [r["origin"] for r in ranked.scored_probes] == ["aligned", "fallback"]
    assert [r["grade_reason"] for r in ranked.scored_probes] == ["fixed 0.8", "fixed 0.3"]
    assert grader.calls[0][1] == "Search issues by keyword"
    assert grader.calls[1][1] == "the query as a whole"
    expected = score_agent(GaussianPrior(ranked.prior_theta, ranked.prior_sigma), probes, [0.8, 0.3])
    assert ranked.theta == pytest.approx(expected.theta)
    assert ranked.probe_summary == "P1: PASS; P2: FAIL"


def test_grading_failure_discards_the_probe():
    grader = FixedGrader([GradingError("judge down"), 1.0])
    pipe = ProbePipeline(llm=None, retriever=None, grader=grader)
    ranked = pipe.score_agent_results(_scored_result([_probe("P1"), _probe("P2")]),
                                      [_exec("P1"), _exec("P2")])
    assert [r["probe_id"] for r in ranked.scored_probes] == ["P2"]
    assert "P1: discarded (grading failed)" in ranked.probe_summary
    assert ranked.testability_tier == "PARTIALLY_PROBED"


def test_failed_call_is_passed_to_grader_as_error():
    grader = FixedGrader([0.0])
    pipe = ProbePipeline(llm=None, retriever=None, grader=grader)
    pipe.score_agent_results(_scored_result([_probe("P1")]), [_exec("P1", success=False)])
    assert grader.calls[0][3] == "tool error"


def test_discrimination_override():
    pipe = ProbePipeline(llm=None, retriever=None, config=PipelineConfig(discrimination=2.5))
    ranked = pipe.score_agent_results(_scored_result([_probe("P1", a=1.0)]), [_exec("P1")])
    assert ranked.scored_probes[0]["discrimination"] == 2.5


def test_prior_sigma_override():
    # documentation_quality + retrieval + coverage = 3 signals -> tight sigma
    pipe = ProbePipeline(llm=None, retriever=None, config=PipelineConfig(prior_sigma_tight=1.0))
    ranked = pipe.score_agent_results(_scored_result([]), [])
    assert ranked.prior_sigma == 1.0
    march = ProbePipeline(llm=None, retriever=None).score_agent_results(_scored_result([]), [])
    assert march.prior_sigma == 0.3


def test_construct_prior_overrides_and_march_defaults():
    assert construct_prior(0.5, 0.5, documentation_quality=0.5).sigma == 0.3
    assert construct_prior(0.5, 0.5).sigma == 0.5
    assert construct_prior(0.5, 0.5, documentation_quality=0.5, sigma_tight=0.9).sigma == 0.9
    assert construct_prior(0.5, 0.5, sigma_diffuse=1.2).sigma == 1.2


# ── Config presets ──


def test_presets():
    march = PipelineConfig.march()
    assert (march.fallback_probe, march.grading, march.prior_sigma_tight, march.discrimination) == \
        (False, "success", None, None)
    full = PipelineConfig.full_coverage(prior_sigma_tight=1.0)
    assert (full.fallback_probe, full.grading, full.prior_sigma_tight) == (True, "llm", 1.0)


@pytest.mark.parametrize("kwargs", [{"grading": "vibes"}, {"prior_sigma_tight": 0.0},
                                    {"discrimination": -1.0}])
def test_config_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        PipelineConfig(**kwargs)


def test_llm_grading_builds_grader_on_pipeline_llm():
    llm = FakeLLM()
    pipe = ProbePipeline(llm=llm, retriever=None, config=PipelineConfig.full_coverage())
    assert isinstance(pipe.grader, LLMProbeGrader) and pipe.grader.llm is llm
    with pytest.raises(ValueError):
        ProbePipeline(llm=None, retriever=None, config=PipelineConfig.full_coverage())
