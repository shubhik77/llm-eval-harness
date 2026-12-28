"""RAGAS-inspired RAG quality evaluators: Faithfulness, ContextRecall, ContextPrecision, AnswerRelevancy."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

from llm_eval.datasets.schemas import CaseScore, EvalCase, RAGContext, TargetResponse
from llm_eval.evaluators.base import BaseEvaluator

_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_REFUSAL_RE = re.compile(
    r"\b(i don'?t know|cannot answer|no information|unable to determine|not provided in the context|does not specify)\b",
    re.IGNORECASE,
)


def _stem_token(token: str) -> str:
    """Lightweight suffix stripper for English inflection normalization."""
    if len(token) <= 4:
        return token
    for suffix in ("ing", "ies", "ied", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def _content_tokens(text: str) -> List[str]:
    tokens = [m.group(0).lower() for m in _WORD_RE.finditer(text)]
    return [t for t in tokens if t not in _STOPWORDS and (len(t) > 1 or t.isdigit())]


def _tokens_match(token: str, vocab: Set[str], stemmed_vocab: Set[str]) -> bool:
    if token in vocab:
        return True
    stem = _stem_token(token)
    if stem in stemmed_vocab:
        return True
    if len(token) >= 4:
        prefix = token[:4]
        return any(len(v) >= 4 and v.startswith(prefix) for v in vocab)
    return False


def _extract_numbers(text: str) -> Set[str]:
    return {m.group(0).rstrip("%") for m in _NUMBER_RE.finditer(text)}


def _split_claims(text: str) -> List[str]:
    """Decompose an answer into atomic sentence-level claims."""
    raw_segments = _SENTENCE_SPLIT_RE.split(text.strip())
    claims: List[str] = []
    for seg in raw_segments:
        cleaned = seg.strip(" -*\t")
        if len(cleaned) < 6:
            continue
        # Further split compound sentences joined by '; '
        subparts = [p.strip() for p in cleaned.split(";") if len(p.strip()) >= 6]
        claims.extend(subparts or [cleaned])
    return claims


def _grounding_overlap(claim: str, context_text: str) -> Tuple[bool, float, List[str]]:
    """Determine if a claim is grounded in context text.

    Checks both lexical content-token recall and strict numeric fidelity (numbers in the
    claim must appear in context so hallucinated statistics/dates are penalized).
    """
    claim_tokens = _content_tokens(claim)
    if not claim_tokens:
        return True, 1.0, []

    ctx_tokens = set(_content_tokens(context_text))
    if not ctx_tokens:
        return False, 0.0, ["Empty context"]
    ctx_stems = {_stem_token(t) for t in ctx_tokens}

    claim_numbers = _extract_numbers(claim)
    ctx_numbers = _extract_numbers(context_text)
    missing_numbers = sorted(claim_numbers - ctx_numbers)

    matched = [t for t in claim_tokens if _tokens_match(t, ctx_tokens, ctx_stems)]
    token_recall = len(matched) / len(claim_tokens)

    issues: List[str] = []
    if missing_numbers:
        issues.append(f"ungrounded numbers: {', '.join(missing_numbers)}")
    grounded = token_recall >= 0.50 and len(missing_numbers) == 0
    if not grounded and not issues:
        issues.append(f"low lexical grounding ({token_recall:.2f})")
    return grounded, token_recall, issues


def _effective_contexts(case: EvalCase, response: TargetResponse) -> List[RAGContext]:
    if response.contexts is not None and len(response.contexts) > 0:
        return response.contexts
    return case.contexts


class FaithfulnessEvaluator(BaseEvaluator):
    """RAGAS-inspired Faithfulness: verifies each answer claim is grounded in retrieved contexts."""

    name = "faithfulness"
    description = "Decomposes answer into claims and verifies grounding against retrieved contexts."
    default_threshold = 0.80

    def is_applicable(self, case: EvalCase, response: TargetResponse) -> bool:
        return len(_effective_contexts(case, response)) > 0

    async def evaluate(self, case: EvalCase, response: TargetResponse) -> CaseScore:
        contexts = _effective_contexts(case, response)
        answer = (response.output or "").strip()
        if not answer:
            return CaseScore(
                evaluator=self.name,
                score=0.0,
                passed=False,
                reason="Empty model answer cannot be evaluated for faithfulness.",
                details={"total_claims": 0, "supported_claims": 0, "claim_audit": []},
            )

        claims = _split_claims(answer)
        if not claims:
            claims = [answer]

        combined_context = "\n".join(c.content for c in contexts)
        supported = 0
        claim_audit: List[Dict[str, object]] = []

        for claim in claims:
            # Explicit abstention ("cannot answer / not provided in context") makes no unsupported claims
            if _REFUSAL_RE.search(claim) and not _extract_numbers(claim):
                supported += 1
                claim_audit.append(
                    {
                        "claim": claim,
                        "supported": True,
                        "grounding_ratio": 1.0,
                        "issues": [],
                    }
                )
                continue

            # Also check per-chunk so single-chunk precision isn't diluted
            best_grounded = False
            best_ratio = 0.0
            best_issues: List[str] = []

            grounded_all, ratio_all, issues_all = _grounding_overlap(claim, combined_context)
            best_grounded, best_ratio, best_issues = grounded_all, ratio_all, issues_all

            if not best_grounded:
                for ctx in contexts:
                    g, r, iss = _grounding_overlap(claim, ctx.content)
                    if g or r > best_ratio:
                        best_grounded, best_ratio, best_issues = g, r, iss
                    if best_grounded:
                        break

            if best_grounded:
                supported += 1
            claim_audit.append(
                {
                    "claim": claim,
                    "supported": best_grounded,
                    "grounding_ratio": round(best_ratio, 3),
                    "issues": best_issues,
                }
            )

        score = supported / len(claims)
        unsupported = [c["claim"] for c in claim_audit if not c["supported"]]
        return CaseScore(
            evaluator=self.name,
            score=round(score, 4),
            passed=score >= self.threshold,
            reason=(
                f"{supported}/{len(claims)} claims grounded in retrieved context."
                if not unsupported
                else f"{supported}/{len(claims)} claims grounded; unsupported: '{str(unsupported[0])[:80]}'"
            ),
            details={
                "total_claims": len(claims),
                "supported_claims": supported,
                "unsupported_claims": unsupported,
                "claim_audit": claim_audit,
            },
        )


class ContextRecallEvaluator(BaseEvaluator):
    """RAGAS-inspired Context Recall: fraction of reference facts attributed to retrieved contexts."""

    name = "context_recall"
    description = "Measures how completely retrieved contexts cover ground-truth reference facts."
    default_threshold = 0.75

    def is_applicable(self, case: EvalCase, response: TargetResponse) -> bool:
        has_contexts = len(_effective_contexts(case, response)) > 0
        has_truth = bool(case.reference_facts or case.expected_output)
        return has_contexts and has_truth

    async def evaluate(self, case: EvalCase, response: TargetResponse) -> CaseScore:
        contexts = _effective_contexts(case, response)
        facts = list(case.reference_facts)
        if not facts and case.expected_output:
            facts = _split_claims(case.expected_output) or [case.expected_output]

        combined_context = "\n".join(c.content for c in contexts)
        covered = 0
        missing_facts: List[str] = []

        for fact in facts:
            grounded, _, _ = _grounding_overlap(fact, combined_context)
            if grounded:
                covered += 1
            else:
                missing_facts.append(fact)

        score = covered / len(facts) if facts else 1.0
        return CaseScore(
            evaluator=self.name,
            score=round(score, 4),
            passed=score >= self.threshold,
            reason=f"{covered}/{len(facts)} reference facts covered by retrieved contexts.",
            details={
                "total_facts": len(facts),
                "covered_facts": covered,
                "missing_facts": missing_facts,
            },
        )


class ContextPrecisionEvaluator(BaseEvaluator):
    """RAGAS-inspired Context Precision (Average Precision across ranked retrieved chunks)."""

    name = "context_precision"
    description = "Computes rank-aware Average Precision of retrieved context chunks."
    default_threshold = 0.70

    def is_applicable(self, case: EvalCase, response: TargetResponse) -> bool:
        return len(_effective_contexts(case, response)) > 0

    @staticmethod
    def _is_chunk_relevant(chunk: RAGContext, case: EvalCase) -> bool:
        if chunk.is_relevant is not None:
            return chunk.is_relevant
        targets = list(case.reference_facts)
        if not targets and case.expected_output:
            targets = [case.expected_output]
        if not targets:
            targets = [case.input]
        chunk_tokens = set(_content_tokens(chunk.content))
        if not chunk_tokens:
            return False
        for target in targets:
            t_tokens = _content_tokens(target)
            if not t_tokens:
                continue
            overlap = sum(1 for t in t_tokens if t in chunk_tokens) / len(t_tokens)
            if overlap >= 0.35:
                return True
        return False

    async def evaluate(self, case: EvalCase, response: TargetResponse) -> CaseScore:
        contexts = _effective_contexts(case, response)
        relevance_flags = [self._is_chunk_relevant(ctx, case) for ctx in contexts]
        total_relevant = sum(1 for r in relevance_flags if r)

        if total_relevant == 0:
            return CaseScore(
                evaluator=self.name,
                score=0.0,
                passed=False,
                reason="None of the retrieved context chunks were relevant.",
                details={
                    "retrieved_count": len(contexts),
                    "relevant_count": 0,
                    "relevance_flags": relevance_flags,
                    "average_precision": 0.0,
                },
            )

        precisions_at_k: List[float] = []
        running_relevant = 0
        for rank, is_rel in enumerate(relevance_flags, start=1):
            if is_rel:
                running_relevant += 1
                precisions_at_k.append(running_relevant / rank)

        avg_precision = sum(precisions_at_k) / total_relevant
        return CaseScore(
            evaluator=self.name,
            score=round(avg_precision, 4),
            passed=avg_precision >= self.threshold,
            reason=(
                f"Context Average Precision={avg_precision:.3f} "
                f"({total_relevant}/{len(contexts)} chunks relevant)."
            ),
            details={
                "retrieved_count": len(contexts),
                "relevant_count": total_relevant,
                "relevance_flags": relevance_flags,
                "average_precision": round(avg_precision, 4),
            },
        )


class AnswerRelevancyEvaluator(BaseEvaluator):
    """Measures how directly and completely the answer addresses the user's question."""

    name = "answer_relevancy"
    description = "Evaluates semantic/lexical alignment of the generated answer with the question."
    default_threshold = 0.70

    async def evaluate(self, case: EvalCase, response: TargetResponse) -> CaseScore:
        answer = (response.output or "").strip()
        if not answer:
            return CaseScore(
                evaluator=self.name,
                score=0.0,
                passed=False,
                reason="Empty answer is not relevant.",
                details={"query_coverage": 0.0, "reference_alignment": 0.0, "is_refusal": False},
            )

        query_tokens = _content_tokens(case.input)
        answer_tokens = set(_content_tokens(answer))
        answer_stems = {_stem_token(t) for t in answer_tokens}

        if query_tokens:
            q_matched = sum(
                1 for qt in query_tokens if _tokens_match(qt, answer_tokens, answer_stems)
            )
            query_coverage = q_matched / len(query_tokens)
        else:
            query_coverage = 1.0

        # Also check alignment with reference facts/expected output if present
        ref_alignment = query_coverage
        ref_texts = list(case.reference_facts)
        if case.expected_output:
            ref_texts.append(case.expected_output)
        if ref_texts:
            ref_tokens = _content_tokens(" ".join(ref_texts))
            if ref_tokens:
                r_matched = sum(
                    1 for rt in ref_tokens if _tokens_match(rt, answer_tokens, answer_stems)
                )
                ref_alignment = r_matched / len(ref_tokens)

        is_refusal = bool(_REFUSAL_RE.search(answer))
        expects_refusal = bool(case.expected_output and _REFUSAL_RE.search(case.expected_output))

        # Blend query focus and expected answer coverage without penalizing concise direct answers
        blended = 0.35 * min(1.0, query_coverage * 1.25) + 0.65 * ref_alignment
        score = max(blended, ref_alignment * 0.95) if ref_texts else blended
        if is_refusal and not expects_refusal:
            score *= 0.25
        elif is_refusal and expects_refusal:
            score = max(score, 0.90)

        # Penalize extremely terse 1-2 word answers when a richer reference exists
        if len(answer.split()) < 3 and case.expected_output and len(case.expected_output.split()) >= 6:
            score *= 0.5

        score = max(0.0, min(1.0, score))
        return CaseScore(
            evaluator=self.name,
            score=round(score, 4),
            passed=score >= self.threshold,
            reason=(
                f"Answer relevancy={score:.3f} "
                f"(query_cov={query_coverage:.2f}, ref_align={ref_alignment:.2f})."
            ),
            details={
                "query_coverage": round(query_coverage, 4),
                "reference_alignment": round(ref_alignment, 4),
                "is_refusal": is_refusal,
            },
        )
