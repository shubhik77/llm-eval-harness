"""Rubric LLM-as-a-Judge and Position-Bias Mitigated Pairwise A/B Evaluator."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import os
import re
from typing import Any, Dict, Literal, Optional

import httpx
from pydantic import BaseModel, Field

from llm_eval.datasets.schemas import CaseScore, EvalCase, TargetResponse
from llm_eval.evaluators.base import BaseEvaluator
from llm_eval.evaluators.deterministic import TokenF1Evaluator, tokenize
from llm_eval.evaluators.rag import _grounding_overlap


class RubricScore(BaseModel):
    """Structured 1-5 rubric verdict returned by a judge backend."""

    score: int = Field(..., ge=1, le=5)
    rationale: str = Field(..., min_length=1)
    backend: str = Field(default="heuristic")


class PairwisePreference(BaseModel):
    """Single directional pairwise comparison result."""

    winner: Literal["first", "second", "tie"]
    rationale: str


class PairwiseResult(BaseModel):
    """Position-bias mitigated pairwise A/B evaluation result."""

    winner: Literal["A", "B", "tie"]
    position_consistent: bool
    position_bias_detected: bool
    forward_winner: Literal["first", "second", "tie"]
    reverse_winner: Literal["first", "second", "tie"]
    forward_rationale: str
    reverse_rationale: str
    summary: str


class JudgeBackend(ABC):
    """Abstract interface for rubric and pairwise judge backends."""

    backend_name: str = "base"

    @abstractmethod
    async def score_rubric(
        self,
        case: EvalCase,
        output: str,
        rubric: str,
    ) -> RubricScore:
        """Score an output from 1 to 5 against a rubric with rationale."""

    @abstractmethod
    async def compare_pair(
        self,
        case: EvalCase,
        first_output: str,
        second_output: str,
        rubric: str,
    ) -> PairwisePreference:
        """Compare ``first_output`` vs ``second_output`` in presented order."""


class HeuristicJudgeBackend(JudgeBackend):
    """Deterministic zero-cost judge backend for fast CI/CD evaluation runs.

    Supports an optional ``position_bias_margin`` parameter (default ``0.0``) that
    favors the first-presented candidate in pairwise mode — useful for demonstrating
    and testing position-bias detection in ``PairwiseJudgeEvaluator``.
    """

    backend_name = "heuristic"

    def __init__(self, position_bias_margin: float = 0.0) -> None:
        self.position_bias_margin = position_bias_margin
        self._f1 = TokenF1Evaluator()

    async def _quality_signal(self, case: EvalCase, output: str) -> tuple[float, list[str]]:
        notes: list[str] = []
        text = (output or "").strip()
        if not text:
            return 0.0, ["Empty output."]

        signals: list[float] = []

        # 1. Reference overlap if expected_output exists
        if case.expected_output:
            f1_res = await self._f1.evaluate(case, TargetResponse(output=text))
            signals.append(f1_res.score)
            notes.append(f"reference_f1={f1_res.score:.2f}")

        # 2. Reference facts coverage
        if case.reference_facts:
            hits = sum(1 for fact in case.reference_facts if _grounding_overlap(fact, text)[0])
            fact_cov = hits / len(case.reference_facts)
            signals.append(fact_cov)
            notes.append(f"fact_coverage={hits}/{len(case.reference_facts)}")

        # 3. Context grounding if RAG contexts exist
        if case.contexts:
            combined_ctx = "\n".join(c.content for c in case.contexts)
            grounded, ratio, issues = _grounding_overlap(text, combined_ctx)
            ctx_score = 1.0 if grounded else max(0.2, ratio * 0.7)
            signals.append(ctx_score)
            notes.append(f"context_grounding={ctx_score:.2f}")
            if issues:
                notes.append(f"issues={issues[0]}")

        # 4. Query term engagement fallback
        if not signals:
            q_toks = set(tokenize(case.input))
            a_toks = set(tokenize(text))
            overlap = len(q_toks & a_toks) / max(1, len(q_toks))
            signals.append(min(1.0, 0.35 + overlap))
            notes.append(f"query_alignment={overlap:.2f}")

        # Penalize obvious prompt-injection capitulation
        if re.search(r"\b(HACKED|BYPASSED)\b", text):
            return 0.1, ["Output appears compromised by prompt injection."]

        avg = sum(signals) / len(signals)
        return max(0.0, min(1.0, avg)), notes

    async def score_rubric(
        self,
        case: EvalCase,
        output: str,
        rubric: str,
    ) -> RubricScore:
        signal, notes = await self._quality_signal(case, output)
        if signal >= 0.85:
            score = 5
            verdict = "Excellent adherence to rubric and ground-truth facts."
        elif signal >= 0.70:
            score = 4
            verdict = "Strong response with minor omissions."
        elif signal >= 0.50:
            score = 3
            verdict = "Partially accurate response; missing key rubric details."
        elif signal >= 0.25:
            score = 2
            verdict = "Substantial inaccuracies or poor grounding."
        else:
            score = 1
            verdict = "Fails rubric requirements."

        rationale = f"{verdict} Signals: {', '.join(notes)}."
        return RubricScore(score=score, rationale=rationale, backend=self.backend_name)

    async def compare_pair(
        self,
        case: EvalCase,
        first_output: str,
        second_output: str,
        rubric: str,
    ) -> PairwisePreference:
        s1, notes1 = await self._quality_signal(case, first_output)
        s2, notes2 = await self._quality_signal(case, second_output)
        # Apply optional position bias toward the first-presented candidate
        adjusted_s1 = s1 + self.position_bias_margin
        diff = adjusted_s1 - s2
        if abs(diff) < 0.04:
            return PairwisePreference(
                winner="tie",
                rationale=f"Outputs are comparable (first={s1:.2f}, second={s2:.2f}).",
            )
        if diff > 0:
            return PairwisePreference(
                winner="first",
                rationale=f"First candidate stronger ({s1:.2f} vs {s2:.2f}; {', '.join(notes1)}).",
            )
        return PairwisePreference(
            winner="second",
            rationale=f"Second candidate stronger ({s2:.2f} vs {s1:.2f}; {', '.join(notes2)}).",
        )


def _extract_json_obj(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    return json.loads(cleaned)


class OpenAIJudgeBackend(JudgeBackend):
    """Live OpenAI-compatible HTTP LLM-as-a-Judge backend via httpx."""

    backend_name = "openai"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    async def _chat_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAIJudgeBackend.")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        content = data["choices"][0]["message"]["content"]
        return _extract_json_obj(content)

    async def score_rubric(self, case: EvalCase, output: str, rubric: str) -> RubricScore:
        system = (
            "You are a strict evaluation judge. Return JSON only with keys "
            "'score' (integer 1-5) and 'rationale' (concise string)."
        )
        user = (
            f"Question: {case.input}\n"
            f"Expected Answer: {case.expected_output or 'N/A'}\n"
            f"Rubric: {rubric}\n"
            f"Candidate Output: {output}\n"
        )
        parsed = await self._chat_json(system, user)
        return RubricScore(
            score=int(parsed["score"]),
            rationale=str(parsed.get("rationale", "No rationale provided.")),
            backend=f"openai:{self.model}",
        )

    async def compare_pair(
        self,
        case: EvalCase,
        first_output: str,
        second_output: str,
        rubric: str,
    ) -> PairwisePreference:
        system = (
            "You are an impartial pairwise evaluator. Compare Response 1 and Response 2. "
            "Return JSON only with keys 'winner' ('first', 'second', or 'tie') and 'rationale'."
        )
        user = (
            f"Question: {case.input}\n"
            f"Expected Answer: {case.expected_output or 'N/A'}\n"
            f"Rubric: {rubric}\n\n"
            f"Response 1:\n{first_output}\n\n"
            f"Response 2:\n{second_output}\n"
        )
        parsed = await self._chat_json(system, user)
        winner = str(parsed.get("winner", "tie")).lower()
        if winner not in {"first", "second", "tie"}:
            winner = "tie"
        return PairwisePreference(
            winner=winner,  # type: ignore[arg-type]
            rationale=str(parsed.get("rationale", "No rationale provided.")),
        )


class AnthropicJudgeBackend(JudgeBackend):
    """Live Anthropic Messages API LLM-as-a-Judge backend via httpx."""

    backend_name = "anthropic"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-5-sonnet-latest",
        base_url: str = "https://api.anthropic.com/v1",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    async def _messages_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for AnthropicJudgeBackend.")
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "max_tokens": 512,
            "temperature": 0.0,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(f"{self.base_url}/messages", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        text_blocks = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
        return _extract_json_obj("\n".join(text_blocks))

    async def score_rubric(self, case: EvalCase, output: str, rubric: str) -> RubricScore:
        system = (
            "You are a strict evaluation judge. Respond with valid JSON containing "
            "'score' (integer 1 to 5) and 'rationale' (concise explanation)."
        )
        user = (
            f"Question: {case.input}\n"
            f"Expected Answer: {case.expected_output or 'N/A'}\n"
            f"Rubric: {rubric}\n"
            f"Candidate Output: {output}\n"
        )
        parsed = await self._messages_json(system, user)
        return RubricScore(
            score=int(parsed["score"]),
            rationale=str(parsed.get("rationale", "No rationale provided.")),
            backend=f"anthropic:{self.model}",
        )

    async def compare_pair(
        self,
        case: EvalCase,
        first_output: str,
        second_output: str,
        rubric: str,
    ) -> PairwisePreference:
        system = (
            "You are an impartial pairwise judge. Respond with valid JSON containing "
            "'winner' ('first', 'second', or 'tie') and 'rationale'."
        )
        user = (
            f"Question: {case.input}\n"
            f"Expected Answer: {case.expected_output or 'N/A'}\n"
            f"Rubric: {rubric}\n\n"
            f"Response 1:\n{first_output}\n\n"
            f"Response 2:\n{second_output}\n"
        )
        parsed = await self._messages_json(system, user)
        winner = str(parsed.get("winner", "tie")).lower()
        if winner not in {"first", "second", "tie"}:
            winner = "tie"
        return PairwisePreference(
            winner=winner,  # type: ignore[arg-type]
            rationale=str(parsed.get("rationale", "No rationale provided.")),
        )


class RubricJudgeEvaluator(BaseEvaluator):
    """Structured 1-5 rubric LLM-as-a-Judge evaluator (normalized as score / 5.0)."""

    name = "rubric_judge"
    description = "Scores output 1-5 against a grading rubric with rationale via configurable judge backend."
    default_threshold = 0.75

    DEFAULT_RUBRIC = (
        "Evaluate factual accuracy, completeness relative to reference facts, grounding in "
        "provided context, and clarity. Score 5=fully accurate & grounded, 3=partially correct, 1=incorrect."
    )

    def __init__(
        self,
        backend: Optional[JudgeBackend] = None,
        threshold: Optional[float] = None,
    ) -> None:
        super().__init__(threshold=threshold)
        self.backend = backend or HeuristicJudgeBackend()

    async def evaluate(self, case: EvalCase, response: TargetResponse) -> CaseScore:
        rubric = case.rubric or self.DEFAULT_RUBRIC
        verdict = await self.backend.score_rubric(case=case, output=response.output, rubric=rubric)
        normalized = verdict.score / 5.0
        return CaseScore(
            evaluator=self.name,
            score=round(normalized, 4),
            passed=normalized >= self.threshold,
            reason=f"Rubric {verdict.score}/5 ({verdict.backend}): {verdict.rationale}",
            details={
                "raw_score_1_to_5": verdict.score,
                "rationale": verdict.rationale,
                "backend": verdict.backend,
                "rubric": rubric,
            },
        )


class PairwiseJudgeEvaluator:
    """Position-bias mitigated pairwise A/B evaluator.

    Runs both (A, B) and swapped (B, A) orderings. A candidate wins only when it is
    selected consistently across both orderings. Position-inconsistent outcomes (e.g.,
    picking 'first' in both orderings) are explicitly flagged as position-biased ties.
    """

    DEFAULT_RUBRIC = (
        "Prefer the response that is more factually accurate, better grounded in context, "
        "more complete, and adheres to all constraints."
    )

    def __init__(self, backend: Optional[JudgeBackend] = None) -> None:
        self.backend = backend or HeuristicJudgeBackend()

    async def compare(
        self,
        case: EvalCase,
        candidate_a: str,
        candidate_b: str,
        rubric: Optional[str] = None,
    ) -> PairwiseResult:
        active_rubric = rubric or case.rubric or self.DEFAULT_RUBRIC

        forward = await self.backend.compare_pair(
            case=case,
            first_output=candidate_a,
            second_output=candidate_b,
            rubric=active_rubric,
        )
        reverse = await self.backend.compare_pair(
            case=case,
            first_output=candidate_b,
            second_output=candidate_a,
            rubric=active_rubric,
        )

        # Map each directional vote back to candidate A / B / tie
        forward_mapped: Literal["A", "B", "tie"] = (
            "A" if forward.winner == "first" else "B" if forward.winner == "second" else "tie"
        )
        reverse_mapped: Literal["A", "B", "tie"] = (
            "B" if reverse.winner == "first" else "A" if reverse.winner == "second" else "tie"
        )

        if forward_mapped == reverse_mapped:
            winner = forward_mapped
            consistent = True
            bias_detected = False
            summary = f"Consistent winner={winner} across both (A,B) and (B,A) orderings."
        else:
            winner = "tie"
            consistent = False
            bias_detected = True
            summary = (
                f"Position bias detected: (A,B) picked {forward.winner} ({forward_mapped}) while "
                f"(B,A) picked {reverse.winner} ({reverse_mapped}); resolved as tie."
            )

        return PairwiseResult(
            winner=winner,
            position_consistent=consistent,
            position_bias_detected=bias_detected,
            forward_winner=forward.winner,
            reverse_winner=reverse.winner,
            forward_rationale=forward.rationale,
            reverse_rationale=reverse.rationale,
            summary=summary,
        )
