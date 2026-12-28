"""Deterministic evaluators: ExactMatch, TokenF1, JSONSchema, Constraints, and ToolTrajectory."""

from __future__ import annotations

from collections import Counter
import json
import re
import string
from typing import Any, Dict, List, Optional, Tuple

import jsonschema

from llm_eval.datasets.schemas import (
    CaseScore,
    EvalCase,
    TargetResponse,
    ToolCallExpectation,
    ToolCallRecord,
)
from llm_eval.evaluators.base import BaseEvaluator

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)

_PII_PATTERNS: Dict[str, re.Pattern[str]] = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone_us": re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
}


def normalize_text(text: str, remove_articles: bool = False) -> str:
    """Lowercase, strip punctuation, and collapse whitespace."""
    cleaned = text.lower().translate(_PUNCT_TABLE)
    if remove_articles:
        cleaned = _ARTICLES_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def tokenize(text: str, remove_articles: bool = True) -> List[str]:
    normalized = normalize_text(text, remove_articles=remove_articles)
    return normalized.split() if normalized else []


class ExactMatchEvaluator(BaseEvaluator):
    """Exact string match evaluator with optional normalization."""

    name = "exact_match"
    description = "Checks exact equality between actual and expected output after normalization."
    default_threshold = 1.0

    def __init__(self, normalize: bool = True, threshold: Optional[float] = None) -> None:
        super().__init__(threshold=threshold)
        self.normalize = normalize

    def is_applicable(self, case: EvalCase, response: TargetResponse) -> bool:
        return case.expected_output is not None

    async def evaluate(self, case: EvalCase, response: TargetResponse) -> CaseScore:
        expected = case.expected_output or ""
        actual = response.output or ""
        if self.normalize:
            matched = normalize_text(actual) == normalize_text(expected)
        else:
            matched = actual.strip() == expected.strip()
        score = 1.0 if matched else 0.0
        return CaseScore(
            evaluator=self.name,
            score=score,
            passed=score >= self.threshold,
            reason="Exact match succeeded." if matched else "Output differed from expected string.",
            details={"normalized": self.normalize, "matched": matched},
        )


class TokenF1Evaluator(BaseEvaluator):
    """SQuAD-style bag-of-tokens F1 score between actual and expected output."""

    name = "token_f1"
    description = "Computes normalized token-level precision, recall, and F1."
    default_threshold = 0.65

    def is_applicable(self, case: EvalCase, response: TargetResponse) -> bool:
        return case.expected_output is not None

    async def evaluate(self, case: EvalCase, response: TargetResponse) -> CaseScore:
        pred_tokens = tokenize(response.output or "")
        gold_tokens = tokenize(case.expected_output or "")

        if not pred_tokens and not gold_tokens:
            return CaseScore(
                evaluator=self.name,
                score=1.0,
                passed=True,
                reason="Both expected and actual outputs are empty.",
                details={"precision": 1.0, "recall": 1.0, "f1": 1.0},
            )
        if not pred_tokens or not gold_tokens:
            return CaseScore(
                evaluator=self.name,
                score=0.0,
                passed=False,
                reason="Empty prediction or reference tokens.",
                details={"precision": 0.0, "recall": 0.0, "f1": 0.0},
            )

        common = Counter(pred_tokens) & Counter(gold_tokens)
        overlap = sum(common.values())
        if overlap == 0:
            return CaseScore(
                evaluator=self.name,
                score=0.0,
                passed=False,
                reason="No token overlap with expected output.",
                details={"precision": 0.0, "recall": 0.0, "f1": 0.0},
            )

        precision = overlap / len(pred_tokens)
        recall = overlap / len(gold_tokens)
        f1 = (2.0 * precision * recall) / (precision + recall)
        return CaseScore(
            evaluator=self.name,
            score=round(f1, 4),
            passed=f1 >= self.threshold,
            reason=f"Token F1={f1:.3f} (P={precision:.3f}, R={recall:.3f}).",
            details={
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "overlap_tokens": overlap,
            },
        )


def _extract_json_candidate(text: str) -> str:
    """Extract JSON payload from plain JSON text or markdown ```json fences."""
    stripped = text.strip()
    fence_match = _JSON_FENCE_RE.search(stripped)
    if fence_match:
        return fence_match.group(1).strip()
    return stripped


class JSONSchemaEvaluator(BaseEvaluator):
    """Validates that output parses as JSON and conforms to the case's JSON Schema."""

    name = "json_schema"
    description = "Parses LLM output as JSON and validates conformance via jsonschema."
    default_threshold = 1.0

    def is_applicable(self, case: EvalCase, response: TargetResponse) -> bool:
        return case.json_schema is not None

    async def evaluate(self, case: EvalCase, response: TargetResponse) -> CaseScore:
        schema = case.json_schema or {}
        raw_text = _extract_json_candidate(response.output or "")
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            return CaseScore(
                evaluator=self.name,
                score=0.0,
                passed=False,
                reason=f"Invalid JSON: {exc.msg} (line {exc.lineno}, col {exc.colno}).",
                details={"json_valid": False, "schema_valid": False, "errors": [str(exc)]},
            )

        validator_cls = jsonschema.validators.validator_for(schema)
        validator_cls.check_schema(schema)
        validator = validator_cls(schema)
        errors = sorted(validator.iter_errors(parsed), key=lambda e: list(e.path))
        if errors:
            messages = [
                f"{'/'.join(str(p) for p in err.path) or '<root>'}: {err.message}"
                for err in errors
            ]
            return CaseScore(
                evaluator=self.name,
                score=0.0,
                passed=False,
                reason=f"JSON schema validation failed with {len(messages)} error(s): {messages[0]}",
                details={"json_valid": True, "schema_valid": False, "errors": messages},
            )

        return CaseScore(
            evaluator=self.name,
            score=1.0,
            passed=True,
            reason="Output is valid JSON conforming to schema.",
            details={"json_valid": True, "schema_valid": True, "errors": []},
        )


class ConstraintComplianceEvaluator(BaseEvaluator):
    """Enforces regex must-match/must-not-match, forbidden phrases, PII, and length bounds."""

    name = "constraints"
    description = "Deterministic safety, regex, PII, and length compliance checks."
    default_threshold = 1.0

    def is_applicable(self, case: EvalCase, response: TargetResponse) -> bool:
        return case.constraints is not None

    async def evaluate(self, case: EvalCase, response: TargetResponse) -> CaseScore:
        spec = case.constraints
        if spec is None:
            return CaseScore(evaluator=self.name, score=1.0, passed=True, reason="No constraints.")

        text = response.output or ""
        checks: List[Tuple[str, bool, str]] = []

        for pattern in spec.must_match_regex:
            matched = bool(re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE))
            checks.append((f"must_match:{pattern}", matched, f"Missing required pattern /{pattern}/"))

        for pattern in spec.must_not_match_regex:
            violated = bool(re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE))
            checks.append((f"must_not_match:{pattern}", not violated, f"Matched forbidden pattern /{pattern}/"))

        lowered = text.lower()
        for phrase in spec.forbidden_phrases:
            violated = phrase.lower() in lowered
            checks.append((f"forbidden:{phrase}", not violated, f"Contains forbidden phrase '{phrase}'"))

        if spec.check_pii:
            found_pii: List[str] = []
            for pii_name, pii_re in _PII_PATTERNS.items():
                if pii_re.search(text):
                    found_pii.append(pii_name)
            checks.append(("pii_check", len(found_pii) == 0, f"Detected PII types: {', '.join(found_pii)}"))

        if spec.max_chars is not None:
            ok = len(text) <= spec.max_chars
            checks.append(("max_chars", ok, f"Output length {len(text)} exceeds max_chars={spec.max_chars}"))

        if spec.min_chars is not None:
            ok = len(text) >= spec.min_chars
            checks.append(("min_chars", ok, f"Output length {len(text)} below min_chars={spec.min_chars}"))

        if not checks:
            return CaseScore(evaluator=self.name, score=1.0, passed=True, reason="No active constraint rules.")

        passed_count = sum(1 for _, ok, _ in checks if ok)
        score = passed_count / len(checks)
        failures = [msg for _, ok, msg in checks if not ok]
        return CaseScore(
            evaluator=self.name,
            score=round(score, 4),
            passed=score >= self.threshold,
            reason=(
                f"All {len(checks)} constraint checks passed."
                if not failures
                else f"{len(failures)}/{len(checks)} constraints failed: {'; '.join(failures[:3])}"
            ),
            details={
                "total_checks": len(checks),
                "passed_checks": passed_count,
                "failures": failures,
            },
        )


def _arg_values_match(expected: Any, actual: Any) -> bool:
    """Compare expected argument value to actual argument value with flexible typing."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        return all(k in actual and _arg_values_match(v, actual[k]) for k, v in expected.items())
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        return all(_arg_values_match(e, a) for e, a in zip(expected, actual))
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().lower() == actual.strip().lower()
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)) and not isinstance(expected, bool):
        return abs(float(expected) - float(actual)) < 1e-6
    return expected == actual


def _argument_match_score(expected_args: Dict[str, Any], actual_args: Dict[str, Any]) -> float:
    """Fraction of expected argument keys present with matching values."""
    if not expected_args:
        return 1.0
    matched = sum(
        1 for k, v in expected_args.items() if k in actual_args and _arg_values_match(v, actual_args[k])
    )
    return matched / len(expected_args)


def _lcs_length(seq_a: List[str], seq_b: List[str]) -> int:
    """Longest common subsequence length for ordered tool sequence alignment."""
    m, n = len(seq_a), len(seq_b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq_a[i - 1] == seq_b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


class ToolTrajectoryEvaluator(BaseEvaluator):
    """Evaluates agent tool-calling accuracy: tool-name F1, argument match, and ordered sequence."""

    name = "tool_trajectory"
    description = "Scores agent tool trajectory on tool-name F1, argument accuracy, and ordered sequence match."
    default_threshold = 0.8

    def __init__(
        self,
        name_weight: float = 0.40,
        arg_weight: float = 0.35,
        sequence_weight: float = 0.25,
        threshold: Optional[float] = None,
    ) -> None:
        super().__init__(threshold=threshold)
        self.name_weight = name_weight
        self.arg_weight = arg_weight
        self.sequence_weight = sequence_weight

    def is_applicable(self, case: EvalCase, response: TargetResponse) -> bool:
        return len(case.expected_tools) > 0

    async def evaluate(self, case: EvalCase, response: TargetResponse) -> CaseScore:
        expected: List[ToolCallExpectation] = case.expected_tools
        actual: List[ToolCallRecord] = response.tool_calls

        exp_names = [t.name for t in expected]
        act_names = [t.name for t in actual]

        if not exp_names and not act_names:
            return CaseScore(
                evaluator=self.name,
                score=1.0,
                passed=True,
                reason="No tools expected and none invoked.",
                details={
                    "tool_name_f1": 1.0,
                    "argument_accuracy": 1.0,
                    "sequence_match": 1.0,
                    "exact_sequence": True,
                },
            )

        if not act_names:
            return CaseScore(
                evaluator=self.name,
                score=0.0,
                passed=False,
                reason=f"Expected {len(exp_names)} tool call(s) ({', '.join(exp_names)}), got none.",
                details={
                    "tool_name_f1": 0.0,
                    "argument_accuracy": 0.0,
                    "sequence_match": 0.0,
                    "exact_sequence": False,
                    "expected_tools": exp_names,
                    "actual_tools": [],
                },
            )

        # 1. Multiset tool-name F1
        common = Counter(exp_names) & Counter(act_names)
        overlap = sum(common.values())
        precision = overlap / len(act_names) if act_names else 0.0
        recall = overlap / len(exp_names) if exp_names else 0.0
        tool_name_f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        # 2. Argument accuracy: match each expected tool greedily to best unused actual call of same name
        used_indices: set[int] = set()
        arg_scores: List[float] = []
        for exp_call in expected:
            best_idx: Optional[int] = None
            best_score = -1.0
            for idx, act_call in enumerate(actual):
                if idx in used_indices or act_call.name != exp_call.name:
                    continue
                s = _argument_match_score(exp_call.arguments, act_call.arguments)
                if s > best_score:
                    best_score = s
                    best_idx = idx
            if best_idx is not None:
                used_indices.add(best_idx)
                arg_scores.append(best_score)
            else:
                arg_scores.append(0.0)
        argument_accuracy = sum(arg_scores) / len(expected)

        # 3. Ordered sequence score via normalized LCS
        lcs = _lcs_length(exp_names, act_names)
        denom = max(len(exp_names), len(act_names))
        sequence_match = lcs / denom if denom else 1.0
        exact_sequence = exp_names == act_names

        composite = (
            self.name_weight * tool_name_f1
            + self.arg_weight * argument_accuracy
            + self.sequence_weight * sequence_match
        )
        return CaseScore(
            evaluator=self.name,
            score=round(composite, 4),
            passed=composite >= self.threshold,
            reason=(
                f"Tool trajectory={composite:.3f} "
                f"(name_f1={tool_name_f1:.3f}, args={argument_accuracy:.3f}, seq={sequence_match:.3f})."
            ),
            details={
                "tool_name_f1": round(tool_name_f1, 4),
                "tool_name_precision": round(precision, 4),
                "tool_name_recall": round(recall, 4),
                "argument_accuracy": round(argument_accuracy, 4),
                "sequence_match": round(sequence_match, 4),
                "exact_sequence": exact_sequence,
                "expected_tools": exp_names,
                "actual_tools": act_names,
            },
        )
