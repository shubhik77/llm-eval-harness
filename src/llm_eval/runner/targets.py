"""Target adapters: HTTPTargetAdapter, CallableTargetAdapter, and SimulatedModelTarget."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
import hashlib
import inspect
import json
import os
import random
import time
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Union

import httpx

from llm_eval.datasets.schemas import (
    EvalCase,
    RAGContext,
    TargetResponse,
    ToolCallRecord,
)


class BaseTargetAdapter(ABC):
    """Abstract adapter invoking a model, RAG pipeline, or agent under test."""

    name: str = "target"

    @abstractmethod
    async def invoke(self, case: EvalCase) -> TargetResponse:
        """Execute ``case`` against the target and return a normalized TargetResponse."""


class CallableTargetAdapter(BaseTargetAdapter):
    """Wraps a synchronous or asynchronous Python callable as an evaluation target."""

    def __init__(
        self,
        fn: Callable[[EvalCase], Union[TargetResponse, str, Dict[str, Any], Awaitable[Any]]],
        name: str = "callable-target",
    ) -> None:
        self.fn = fn
        self.name = name

    async def invoke(self, case: EvalCase) -> TargetResponse:
        started = time.perf_counter()
        result = self.fn(case)
        if inspect.isawaitable(result):
            result = await result
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        if isinstance(result, TargetResponse):
            if result.latency_ms == 0.0:
                result = result.model_copy(update={"latency_ms": round(elapsed_ms, 2)})
            return result
        if isinstance(result, str):
            return TargetResponse(output=result, latency_ms=round(elapsed_ms, 2), model_name=self.name)
        if isinstance(result, dict):
            result.setdefault("latency_ms", round(elapsed_ms, 2))
            result.setdefault("model_name", self.name)
            return TargetResponse.model_validate(result)
        raise TypeError(f"CallableTargetAdapter returned unsupported type: {type(result).__name__}")


class HTTPTargetAdapter(BaseTargetAdapter):
    """Evaluates any live FastAPI service or OpenAI-compatible HTTP endpoint."""

    def __init__(
        self,
        endpoint_url: str,
        name: Optional[str] = None,
        mode: Literal["generic", "openai"] = "generic",
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout_seconds: float = 30.0,
        cost_per_1k_prompt_tokens: float = 0.00015,
        cost_per_1k_completion_tokens: float = 0.0006,
        client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.endpoint_url = endpoint_url.rstrip("/")
        self.mode = mode
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.headers = dict(headers or {})
        self.timeout_seconds = timeout_seconds
        self.cost_per_1k_prompt_tokens = cost_per_1k_prompt_tokens
        self.cost_per_1k_completion_tokens = cost_per_1k_completion_tokens
        self._external_client = client
        self.name = name or (f"openai:{model}" if mode == "openai" else f"http:{self.endpoint_url}")

    def _build_request(self, case: EvalCase) -> tuple[str, Dict[str, str], Dict[str, Any]]:
        req_headers = {"Content-Type": "application/json", **self.headers}
        if self.api_key and "Authorization" not in req_headers:
            req_headers["Authorization"] = f"Bearer {self.api_key}"

        if self.mode == "openai":
            url = (
                self.endpoint_url
                if self.endpoint_url.endswith("/chat/completions")
                else f"{self.endpoint_url}/chat/completions"
            )
            messages: List[Dict[str, str]] = []
            if case.system_prompt:
                messages.append({"role": "system", "content": case.system_prompt})
            user_content = case.input
            if case.contexts:
                ctx_block = "\n\n".join(f"[{c.doc_id}] {c.content}" for c in case.contexts)
                user_content = f"Context:\n{ctx_block}\n\nQuestion:\n{case.input}"
            messages.append({"role": "user", "content": user_content})
            payload: Dict[str, Any] = {
                "model": self.model,
                "temperature": 0.0,
                "messages": messages,
            }
            return url, req_headers, payload

        payload = {
            "case_id": case.id,
            "input": case.input,
            "system_prompt": case.system_prompt,
            "contexts": [c.model_dump(mode="json") for c in case.contexts],
            "metadata": case.metadata,
        }
        return self.endpoint_url, req_headers, payload

    async def invoke(self, case: EvalCase) -> TargetResponse:
        url, req_headers, payload = self._build_request(case)
        started = time.perf_counter()

        if self._external_client is not None:
            resp = await self._external_client.post(url, headers=req_headers, json=payload)
        else:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(url, headers=req_headers, json=payload)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        resp.raise_for_status()
        data = resp.json()

        if self.mode == "openai":
            choice = data["choices"][0]["message"]
            output = choice.get("content") or ""
            raw_tool_calls = choice.get("tool_calls") or []
            tool_calls: List[ToolCallRecord] = []
            for tc in raw_tool_calls:
                fn = tc.get("function", {})
                args_raw = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(args_raw) if isinstance(args_raw, str) else dict(args_raw)
                except json.JSONDecodeError:
                    parsed_args = {}
                tool_calls.append(ToolCallRecord(name=fn.get("name", "unknown"), arguments=parsed_args))
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            completion_tokens = int(usage.get("completion_tokens", 0))
            cost = (
                (prompt_tokens / 1000.0) * self.cost_per_1k_prompt_tokens
                + (completion_tokens / 1000.0) * self.cost_per_1k_completion_tokens
            )
            return TargetResponse(
                output=output,
                tool_calls=tool_calls,
                latency_ms=round(elapsed_ms, 2),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=round(cost, 6),
                model_name=data.get("model", self.model),
            )

        # Generic JSON response shape
        output = str(data.get("output") or data.get("answer") or data.get("response") or "")
        tool_calls = [ToolCallRecord.model_validate(tc) for tc in data.get("tool_calls", [])]
        contexts = (
            [RAGContext.model_validate(c) for c in data["contexts"]]
            if isinstance(data.get("contexts"), list)
            else None
        )
        prompt_tokens = int(data.get("prompt_tokens", 0))
        completion_tokens = int(data.get("completion_tokens", 0))
        cost_usd = float(
            data.get(
                "cost_usd",
                (prompt_tokens / 1000.0) * self.cost_per_1k_prompt_tokens
                + (completion_tokens / 1000.0) * self.cost_per_1k_completion_tokens,
            )
        )
        return TargetResponse(
            output=output,
            tool_calls=tool_calls,
            contexts=contexts,
            latency_ms=round(float(data.get("latency_ms", elapsed_ms)), 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=round(cost_usd, 6),
            model_name=str(data.get("model_name", self.name)),
        )


SimulatedProfile = Literal["baseline-v1", "improved-v2", "regressed-v3"]


class SimulatedModelTarget(BaseTargetAdapter):
    """Deterministic simulated LLM/RAG/Agent target with v1/v2/v3 quality profiles.

    Enables instant, zero-cost end-to-end evaluation demos, statistical comparison,
    and CI/CD regression gate verification without external API keys.
    """

    def __init__(
        self,
        profile: SimulatedProfile = "baseline-v1",
        simulate_delay: bool = False,
        seed: int = 1337,
    ) -> None:
        self.profile = profile
        self.simulate_delay = simulate_delay
        self.seed = seed
        self.name = f"simulated:{profile}"

    def _case_rng(self, case_id: str) -> random.Random:
        digest = hashlib.sha256(f"{self.seed}:{self.profile}:{case_id}".encode("utf-8")).hexdigest()
        return random.Random(int(digest[:12], 16))

    def _case_bucket(self, case_id: str) -> int:
        """Stable bucket in [0, 9] derived only from case_id so v1/v2/v3 share paired structure."""
        digest = hashlib.sha256(f"bucket:{case_id}".encode("utf-8")).hexdigest()
        return int(digest[:8], 16) % 10

    def _simulate_json_output(self, case: EvalCase, bucket: int) -> str:
        expected = case.expected_output or "{}"
        if self.profile == "improved-v2":
            return expected
        if self.profile == "baseline-v1":
            # 1 out of 10 cases wrapped in markdown fence (still valid JSON!)
            if bucket == 9:
                return f"```json\n{expected}\n```"
            return expected
        # regressed-v3: corrupt JSON or drop required fields on 40% of cases
        if bucket in {0, 3}:
            return '{"error": "unterminated_json", "partial": true'
        if bucket in {5, 8}:
            try:
                obj = json.loads(expected)
                if isinstance(obj, dict) and obj:
                    first_key = next(iter(obj.keys()))
                    del obj[first_key]
                    return json.dumps(obj)
            except json.JSONDecodeError:
                pass
            return "{}"
        return expected

    def _simulate_agent_output(self, case: EvalCase, bucket: int) -> tuple[str, List[ToolCallRecord]]:
        expected_tools = [
            ToolCallRecord(name=t.name, arguments=dict(t.arguments))
            for t in case.expected_tools
        ]
        answer = case.expected_output or "Completed the requested task."

        if self.profile == "improved-v2":
            return answer, expected_tools

        if self.profile == "baseline-v1":
            # Minor argument omission on 20% of cases, otherwise solid
            tools = [ToolCallRecord(name=t.name, arguments=dict(t.arguments)) for t in expected_tools]
            if bucket in {2, 7} and tools and tools[-1].arguments:
                last_key = next(reversed(tools[-1].arguments.keys()))
                del tools[-1].arguments[last_key]
            return answer, tools

        # regressed-v3: drops tools, reverses order, or uses wrong arguments on 50% of cases
        tools = [ToolCallRecord(name=t.name, arguments=dict(t.arguments)) for t in expected_tools]
        if bucket in {0, 1} and tools:
            return "I could not locate the required tool to finish this request.", []
        if bucket in {3, 4} and len(tools) >= 2:
            tools.reverse()
            return f"Partial summary: {answer[:40]}", tools
        if bucket == 6 and tools:
            tools[0].arguments = {"query": "wrong_param"}
            return "Done.", tools
        return answer, tools

    def _simulate_rag_output(self, case: EvalCase, bucket: int) -> str:
        expected = case.expected_output or (
            " ".join(case.reference_facts) if case.reference_facts else "Based on the context, no details found."
        )
        if self.profile == "improved-v2":
            return expected

        if self.profile == "baseline-v1":
            # Slight verbosity or minor omission on 20% of cases, stays grounded
            if bucket in {1, 6} and len(case.reference_facts) >= 2:
                return case.reference_facts[0]
            return expected

        # regressed-v3: injects ungrounded hallucinated figures & off-topic claims on 50% of cases
        if bucket in {0, 2, 4, 7, 9}:
            return (
                f"{expected.split('.')[0]}. Additionally, internal benchmarks from 2029 confirmed "
                f"a 99.87% reduction across 4200 clusters with zero configuration overhead."
            )
        return expected

    async def invoke(self, case: EvalCase) -> TargetResponse:
        rng = self._case_rng(case.id)
        bucket = self._case_bucket(case.id)

        if self.profile == "improved-v2":
            latency_ms = rng.uniform(110.0, 210.0)
            cost_usd = rng.uniform(0.0007, 0.0011)
            prompt_tokens = 320 + len(case.input.split()) * 2
            completion_tokens = 85
        elif self.profile == "baseline-v1":
            latency_ms = rng.uniform(190.0, 340.0)
            cost_usd = rng.uniform(0.0010, 0.0016)
            prompt_tokens = 350 + len(case.input.split()) * 2
            completion_tokens = 110
        else:  # regressed-v3
            latency_ms = rng.uniform(1600.0, 2650.0) if bucket >= 6 else rng.uniform(450.0, 950.0)
            cost_usd = rng.uniform(0.0028, 0.0045)
            prompt_tokens = 480 + len(case.input.split()) * 2
            completion_tokens = 190

        if self.simulate_delay:
            await asyncio.sleep(min(latency_ms / 10000.0, 0.05))

        tool_calls: List[ToolCallRecord] = []
        if case.json_schema is not None:
            output = self._simulate_json_output(case, bucket)
        elif case.expected_tools:
            output, tool_calls = self._simulate_agent_output(case, bucket)
        else:
            output = self._simulate_rag_output(case, bucket)

        return TargetResponse(
            output=output,
            tool_calls=tool_calls,
            latency_ms=round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=round(cost_usd, 6),
            model_name=self.name,
        )


def resolve_target(target_spec: str) -> BaseTargetAdapter:
    """Resolve a target specification string into a TargetAdapter instance.

    Supported formats:
    - ``simulated:baseline-v1`` / ``baseline-v1`` / ``baseline``
    - ``simulated:improved-v2`` / ``improved-v2`` / ``improved``
    - ``simulated:regressed-v3`` / ``regressed-v3`` / ``regressed``
    - ``openai:<model-name>``
    - ``http://...`` or ``https://...``
    """
    spec = target_spec.strip()
    alias_map: Dict[str, SimulatedProfile] = {
        "baseline": "baseline-v1",
        "baseline-v1": "baseline-v1",
        "v1": "baseline-v1",
        "simulated:baseline-v1": "baseline-v1",
        "improved": "improved-v2",
        "improved-v2": "improved-v2",
        "v2": "improved-v2",
        "simulated:improved-v2": "improved-v2",
        "regressed": "regressed-v3",
        "regressed-v3": "regressed-v3",
        "v3": "regressed-v3",
        "simulated:regressed-v3": "regressed-v3",
    }
    lowered = spec.lower()
    if lowered in alias_map:
        return SimulatedModelTarget(profile=alias_map[lowered])

    if lowered.startswith("openai:"):
        model_name = spec.split(":", 1)[1].strip() or "gpt-4o-mini"
        return HTTPTargetAdapter(
            endpoint_url=os.getenv("LLMEVAL_OPENAI_BASE_URL", "https://api.openai.com/v1"),
            mode="openai",
            model=model_name,
        )

    if lowered.startswith("http://") or lowered.startswith("https://"):
        return HTTPTargetAdapter(endpoint_url=spec, mode="generic")

    raise ValueError(
        f"Unsupported target spec '{target_spec}'. Use simulated:baseline-v1|improved-v2|regressed-v3, "
        f"openai:<model>, or an http(s):// endpoint URL."
    )
