"""Probe grading: turn one executed probe into a score in [0, 1].

The March runs scored a probe 1 if the tool call returned without error and 0
otherwise (``SuccessGrader``). That rewards any output, relevant or not.
``LLMProbeGrader`` asks a judge model whether the output does what the probe
was for, using the probe's rubric.

Interface: ``grade(query, subtask, tool, arguments, output, *, error, rubric)``
returns a ``ProbeGrade``. ``error`` is None when the call succeeded. A grader
raises ``GradingError`` when it cannot grade; the caller then discards the
probe instead of guessing a score.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from src.llm.client import LLMClient
from src.models.probe import RubricDimension

logger = logging.getLogger(__name__)

_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "config"
    / "prompts"
    / "probe_grading.txt"
)


@dataclass(frozen=True)
class ProbeGrade:
    """Score in [0, 1] and a short reason."""

    score: float
    reason: str

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be in [0, 1], got {self.score}")


class GradingError(RuntimeError):
    """The grader could not produce a score for this probe."""


class ProbeGrader(Protocol):
    def grade(
        self,
        query: str,
        subtask: str,
        tool: str,
        arguments: dict[str, Any],
        output: Any,
        *,
        error: str | None = None,
        rubric: list[RubricDimension] | None = None,
    ) -> ProbeGrade: ...


class SuccessGrader:
    """The March rule: 1 if the call returned without error, else 0."""

    name = "success"

    def grade(
        self,
        query: str,
        subtask: str,
        tool: str,
        arguments: dict[str, Any],
        output: Any,
        *,
        error: str | None = None,
        rubric: list[RubricDimension] | None = None,
    ) -> ProbeGrade:
        if error is None:
            return ProbeGrade(1.0, "call returned without error")
        return ProbeGrade(0.0, f"call failed: {error}")


def _render_output(output: Any, max_chars: int) -> str:
    if isinstance(output, str):
        text = output
    else:
        try:
            text = json.dumps(output, indent=2, default=str)
        except (TypeError, ValueError):
            text = str(output)
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n[... truncated, {len(text) - max_chars} more characters]"
    return text


class LLMProbeGrader:
    """Judge-graded probe outcome through an OpenAI-compatible ``LLMClient``.

    A failed call scores 0 without an LLM call: the server returned nothing to
    judge. Infrastructure failures should already have been dropped by the
    interaction-confidence filter before grading.

    Args:
        llm: Client for the judge model. Its provider and model come from the
            ``grader`` section of the config (see ``LLMClient.from_config``).
        max_output_chars: Longest tool output shown to the judge.
    """

    name = "llm"

    def __init__(self, llm: LLMClient, max_output_chars: int = 6000) -> None:
        self.llm = llm
        self.max_output_chars = max_output_chars
        with open(_PROMPT_PATH) as f:
            self._template = f.read()

    def _prompt(
        self,
        query: str,
        subtask: str,
        tool: str,
        arguments: dict[str, Any],
        output: Any,
        rubric: list[RubricDimension] | None,
    ) -> str:
        rubric_data = [
            {"name": r.name, "weight": r.weight, "criteria": r.criteria,
             "pass_threshold": r.pass_threshold}
            for r in (rubric or [])
        ]
        return (
            self._template
            .replace("{query}", query)
            .replace("{subtask}", subtask)
            .replace("{tool}", tool)
            .replace("{arguments_json}", json.dumps(arguments, indent=2, default=str))
            .replace("{rubric_json}", json.dumps(rubric_data, indent=2) if rubric_data else "none given")
            .replace("{output}", _render_output(output, self.max_output_chars))
        )

    def grade(
        self,
        query: str,
        subtask: str,
        tool: str,
        arguments: dict[str, Any],
        output: Any,
        *,
        error: str | None = None,
        rubric: list[RubricDimension] | None = None,
    ) -> ProbeGrade:
        if error is not None:
            return ProbeGrade(0.0, f"call failed: {error}")

        prompt = self._prompt(query, subtask, tool, arguments, output, rubric)
        try:
            data = self.llm.complete_json(
                prompt,
                system="You grade the output of one tool call. Return only valid JSON.",
                max_tokens=1024,
            )
        except Exception as e:  # provider errors, invalid JSON after retry
            raise GradingError(f"judge call failed: {e}") from e

        try:
            score = float(data["score"])
        except (KeyError, TypeError, ValueError) as e:
            raise GradingError(f"judge returned no usable score: {data!r}") from e
        if score != score:  # NaN
            raise GradingError("judge returned NaN")
        score = max(0.0, min(1.0, score))
        reason = str(data.get("reason", "")).strip()[:500]
        return ProbeGrade(score, reason)
