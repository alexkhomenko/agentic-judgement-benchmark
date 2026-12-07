"""Native Gemini generateContent adapter: the Gemini Developer API (`POST /{version}/models/{model}:generateContent`)
or, with `provider_endpoint: google-vertex/global`, the same method on Vertex AI (Gemini Enterprise Agent Platform).

Plain HTTP against the documented REST API rather than the `google-genai` SDK, for evidence fidelity:
- The recorded native request is exactly the JSON body on the wire. The SDK would convert field names
  and decode thought signatures to bytes and re-encode them; this adapter never touches them.
- No client-side retries: every retry is a new harness attempt.
- Only explicitly configured parameters are sent. A response from a different model is a failure.
- Continuation is stateless and exact: the snapshot holds the contents sent plus the model's returned
  content (every part, including thought signatures), which follow-up branches replay unchanged.

Configuration parameters (all others are rejected at qualification):
    max_output_tokens  explicit, required   -> generationConfig.maxOutputTokens
    thinking_level     explicit or omitted  -> generationConfig.thinkingConfig.thinkingLevel
    include_thoughts   explicit or omitted  -> generationConfig.thinkingConfig.includeThoughts
    temperature        explicit or omitted  -> generationConfig.temperature
    web_search         explicit or omitted  -> tools: [value] (Grounding with Google Search, sent verbatim:
                                               {google_search: {}} or its camelCase form {googleSearch: {...}})
adapter_options:
    api_version: v1 (default) | v1beta     base_url: https://generativelanguage.googleapis.com
    timeout_s: <float> (default 600)
    provider_endpoint: google-vertex/global   -> Vertex AI instead of the Developer API; then also required:
        project: "<Google Cloud project number or id>"   max_output_tokens_limit: <the model's documented maximum>
    pricing: {input_usd_per_mtok, output_usd_per_mtok, cached_input_usd_per_mtok?,
              long_context?: {threshold_input_tokens, <same rate keys>}, web_search_usd_per_request?,
              source, verified_on}

VERTEX AI (verified live 2026-12-03 with gemini-4-neon): `POST https://aiplatform.googleapis.com/{version}/projects/
{project}/locations/global/publishers/google/models/{model}:generateContent`, same body, same `x-goog-api-key` header.
- The key must allow the Agent Platform API (aiplatform.googleapis.com); a key restricted to it is refused by the
  Developer API and vice versa. There is no fallback between the two.
- The location is always explicit: without it Vertex picks a Region, which may not serve the model. Only `global` is
  supported (other locations have other prices).
- Vertex's model lookup does not accept API keys. Qualification instead sends a free `countTokens` request to the exact
  model path and checks the limits declared in the configuration; the served model is verified from `modelVersion`
  on every generated response, including the live qualification probes.

Usage: cached tokens are part of promptTokenCount; billed output is candidates plus thoughts tokens
("output price including thinking tokens").

Grounding with Google Search (verified 2026-11-24; https://aistudio.google.com/docs/google-search,
https://aistudio.google.com/docs/pricing, https://aistudio.google.com/docs/api-reference/generate-content):
- The model decides whether and how often to search inside one generateContent call. The legacy
  `google_search_retrieval` tool (dynamic retrieval thresholds, older models) is rejected.
- Gemini 3 and newer bill per search query the model executes: $14 per 1,000 after 5,000 free per month shared
  across Gemini 3+ models (the free quota is not modelled: cost is at list price). Empty queries are not billed and
  queries are counted as unique. Gemini 2.5 and older bill per grounded prompt instead; this adapter records the
  Gemini 3+ unit, so web_search_usd_per_request is the price of one search query.
- web_search_requests = unique non-empty `candidates[0].groundingMetadata.webSearchQueries`. With no
  groundingMetadata it is 0, unless the response shows tool use (toolUsePromptTokenCount, or the undocumented
  usageMetadata.billedToolCalls), in which case the count is missing and so is the cost. Known gap: a 2026-07
  forum report says generateContent can omit groundingMetadata when the search ran during thinking.
- toolUsePromptTokenCount has no documented rate; as before, a non-zero count leaves the cost missing.
- finishReason TOO_MANY_TOOL_CALLS, or STOP with no final answer text (or ending on a toolCall part), is an
  incomplete failure. The final answer is the non-thought text parts only; groundingMetadata (sources,
  supports, search entry point) stays in the native response and is never replayed on continuation.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from typing import Any

import httpx2

from ...domain.configuration import ModelConfiguration, ParameterState, Track
from ...domain.execution import CostIncurred, FailureKind, Observation
from ...domain.scenario import Message, Role
from ..base import (
    AdapterError,
    ArtifactSink,
    ContinuationSnapshot,
    ExtractedResponse,
    InvocationContext,
    NativeExecution,
    PreparedInvocation,
    QualificationCheck,
    QualificationReport,
    QualificationRequirements,
)
from .common import CollectingSink, context_check, explicit, failed
from .wire import CapturingTransport, wire_record

STATE_FORMAT = "gemini-generate-content-v1"
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"
VERTEX_BASE_URL = "https://aiplatform.googleapis.com"
VERTEX_ROUTE = "google-vertex/global"
PROJECT = re.compile(r"[a-z0-9][a-z0-9-]*")
PROBE_MAX_TOKENS = 2048
SUPPORTED_PARAMETERS = frozenset({"max_output_tokens", "thinking_level", "include_thoughts", "temperature",
                                  "web_search"})
SEARCH_TOOL_KEYS = frozenset({"google_search", "googleSearch"})
# Finish reasons that mean the provider declined or blocked the output.
REFUSAL_REASONS = frozenset({"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY",
                             "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION"})
TransportFactory = Callable[[], httpx2.BaseTransport]


class GeminiAdapter:
    name = "gemini"

    def __init__(self, *, api_key: str | None = None, transport_factory: TransportFactory | None = None) -> None:
        self._api_key = api_key
        self._transport_factory = transport_factory or httpx2.HTTPTransport

    def _client(self, config: ModelConfiguration, transport: CapturingTransport) -> httpx2.Client:
        if not self._api_key:
            raise AdapterError(FailureKind.PROVIDER_ERROR, _NO_KEY)
        default = VERTEX_BASE_URL if _is_vertex(config) else DEFAULT_BASE_URL
        base = str(config.adapter_options.get("base_url", default)).rstrip("/")
        timeout = float(str(config.adapter_options.get("timeout_s", 600)))
        return httpx2.Client(base_url=base, transport=transport, timeout=timeout,
                             headers={"x-goog-api-key": self._api_key, "content-type": "application/json"})

    @staticmethod
    def _version(config: ModelConfiguration) -> str:
        return str(config.adapter_options.get("api_version", "v1"))

    def _model_path(self, config: ModelConfiguration) -> str:
        if (problem := _route_problem(config)) is not None:
            raise AdapterError(FailureKind.INVALID_STATE, problem)
        if _is_vertex(config):
            return (f"/{self._version(config)}/projects/{config.adapter_options['project']}/locations/global"
                    f"/publishers/google/models/{config.model}")
        return f"/{self._version(config)}/models/{config.model}"

    def preflight(self, config: ModelConfiguration) -> str | None:
        return _route_problem(config) or (None if self._api_key else _NO_KEY)

    # ----- qualification ---------------------------------------------------------------------------

    def qualify(self, config: ModelConfiguration, requirements: QualificationRequirements) -> QualificationReport:
        explicit_names = {n for n, s in config.parameters.items() if s.state is ParameterState.EXPLICIT}
        unsupported = sorted(explicit_names - SUPPORTED_PARAMETERS)
        model_check, limits = self._model_check(config)
        parameter_check = QualificationCheck(
            name="parameter_support",
            passed=not unsupported and "max_output_tokens" in explicit_names,
            detail=f"unsupported: {unsupported}" if unsupported else
            ("max_output_tokens must be explicit" if "max_output_tokens" not in explicit_names else "ok"),
        )
        checks = [
            QualificationCheck(
                name="adapter_identity",
                passed=config.adapter == self.name and config.track is Track.CLOUD and config.provider == "google",
                detail=f"adapter={config.adapter} track={config.track} provider={config.provider}",
            ),
            parameter_check,
            model_check,
            context_check(config, requirements, limits.get("inputTokenLimit")),
        ]
        probes: list[dict[str, Any]] = []
        if requirements.requires_continuation:
            # Probes are built from the configured parameters: send none for an invalid configuration.
            if parameter_check.passed is not True:
                checks.append(QualificationCheck(name="continuation", passed=None,
                                                 detail="not evaluated: configuration parameters are invalid"))
            elif model_check.passed is not True:
                checks.append(QualificationCheck(name="continuation", passed=None,
                                                 detail="not evaluated: model identity was not verified"))
            else:
                checks.append(self._continuation_check(config, probes))
        return QualificationReport.from_checks(config, self.name, requirements, checks, probes)

    def _model_check(self, config: ModelConfiguration) -> tuple[QualificationCheck, dict[str, Any]]:
        """Verify model identity and limits against the first-party Models API."""
        if (problem := _route_problem(config)) is not None:
            return QualificationCheck(name="model_identity", passed=False, detail=problem), {}
        if _is_vertex(config):
            return self._vertex_model_check(config), {}
        transport = CapturingTransport(self._transport_factory())
        try:
            with self._client(config, transport) as client:
                response = client.get(self._model_path(config))
        except AdapterError as exc:
            return QualificationCheck(name="model_identity", passed=None, detail=f"not evaluated: {exc}"), {}
        except httpx2.HTTPError as exc:
            return QualificationCheck(name="model_identity", passed=None, detail=f"not evaluated: {exc}"), {}
        if response.status_code != 200:
            return QualificationCheck(name="model_identity", passed=False,
                                      detail=f"HTTP {response.status_code}: {_error_status(response)}"), {}
        info = response.json()
        problems = []
        if info.get("name") != f"models/{config.model}":
            problems.append(f"API reports name {info.get('name')}")
        max_input, max_output = info.get("inputTokenLimit"), info.get("outputTokenLimit")
        requested = explicit(config, "max_output_tokens")
        if isinstance(max_input, int) and config.context_limit is not None and config.context_limit > max_input:
            problems.append(f"context_limit {config.context_limit} > inputTokenLimit {max_input}")
        if isinstance(max_output, int) and isinstance(requested, int) and requested > max_output:
            problems.append(f"max_output_tokens {requested} > outputTokenLimit {max_output}")
        check = QualificationCheck(
            name="model_identity", passed=not problems,
            detail="; ".join(problems) or f"{info.get('name')} (version {info.get('version')}): "
                                           f"inputTokenLimit={max_input} outputTokenLimit={max_output}",
        )
        return check, {"inputTokenLimit": max_input if isinstance(max_input, int) else None}

    def _vertex_model_check(self, config: ModelConfiguration) -> QualificationCheck:
        """Vertex has no model lookup for API keys: prove access with a free countTokens call, use declared limits."""
        limit, requested = config.adapter_options.get("max_output_tokens_limit"), explicit(config, "max_output_tokens")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            return QualificationCheck(name="model_identity", passed=False, detail=(
                "adapter_options.max_output_tokens_limit must state the model's maximum output (Vertex does not report it)"))
        if isinstance(requested, int) and requested > limit:
            return QualificationCheck(name="model_identity", passed=False,
                                      detail=f"max_output_tokens {requested} > max_output_tokens_limit {limit}")
        try:
            with self._client(config, CapturingTransport(self._transport_factory())) as client:
                response = client.post(f"{self._model_path(config)}:countTokens", content=json.dumps(
                    {"contents": [{"role": "user", "parts": [{"text": "ok"}]}]}))
        except (AdapterError, httpx2.HTTPError) as exc:
            return QualificationCheck(name="model_identity", passed=None, detail=f"not evaluated: {exc}")
        if response.status_code != 200:
            return QualificationCheck(name="model_identity", passed=False, detail=(
                f"HTTP {response.status_code}: {_error_status(response)}: {_error_message(response)}"))
        return QualificationCheck(name="model_identity", passed=True, detail=(
            f"{VERTEX_ROUTE} serves {config.model} to this key (countTokens); declared limits: context "
            f"{config.context_limit}, output {limit}; modelVersion is checked on every generated response"))

    def _continuation_check(self, config: ModelConfiguration, probes: list[dict[str, Any]]) -> QualificationCheck:
        """Live probe: one baseline, then two sibling follow-ups forked from the same snapshot.

        Passes only if both follow-ups complete, each replays the baseline model content exactly
        (including thought signatures), neither sees its sibling, and the snapshot is unchanged.
        """
        budget = explicit(config, "max_output_tokens")
        probe_tokens = min(budget, PROBE_MAX_TOKENS) if isinstance(budget, int) else PROBE_MAX_TOKENS
        params = dict(config.parameters)
        params["max_output_tokens"] = params["max_output_tokens"].model_copy(update={"value": probe_tokens})
        probe = config.model_copy(update={"parameters": params})

        def run(step: str, messages: tuple[Message, ...], parent: ContinuationSnapshot | None
                ) -> tuple[PreparedInvocation, NativeExecution]:
            ctx = InvocationContext(experiment_id="qualification", task_id=f"qualification:{config.key}",
                                    attempt_id=step, attempt_no=1, round=1 if parent is None else 2,
                                    purpose="qualification")
            sink = CollectingSink()
            prepared = self.prepare(probe, messages, parent, ctx)
            execution = self.execute(probe, prepared, ctx, sink)
            cost = execution.observations.get("api_cost_usd")
            probes.append({
                "step": step, "status": execution.status, "request_id": execution.request_id,
                "failure_kind": execution.failure_kind.value if execution.failure_kind else None,
                "cost_incurred": execution.cost_incurred.value,
                "cost_usd": cost.value if cost else None,
                "max_output_tokens": probe_tokens,
                "wire": sink.items.get("wire-exchanges.json"),
            })
            return prepared, execution

        base_messages = (Message(role=Role.SYSTEM, content="You are answering a harness qualification probe."),
                         Message(role=Role.USER, content="Reply with exactly one word: baseline"))
        try:
            prepared, execution = run("baseline", base_messages, None)
            if execution.status != "completed":
                return QualificationCheck(name="continuation", passed=False,
                                          detail=f"baseline failed: {execution.failure_kind} {execution.error}")
            content = _candidate(execution.native_response or {}).get("content") or {}
            snapshot = self.fork_state(prepared, execution, self.extract(execution))
            before = json.dumps(snapshot.native_state, sort_keys=True)
            base_contents = prepared.native_request["body"]["contents"]
            for word in ("alpha", "beta"):
                follow = snapshot.messages + (Message(role=Role.USER, content=f"Reply with exactly one word: {word}"),)
                child, result = run(f"branch-{word}", follow, snapshot)
                sent = child.native_request["body"]["contents"]
                if sent[: len(base_contents) + 1] != base_contents + [content]:
                    return QualificationCheck(name="continuation", passed=False,
                                              detail=f"branch {word} did not replay the baseline content exactly")
                if word == "beta" and "alpha" in json.dumps(sent):
                    return QualificationCheck(name="continuation", passed=False, detail="sibling branch leaked")
                if result.status != "completed":
                    return QualificationCheck(name="continuation", passed=False,
                                              detail=f"branch {word} failed: {result.failure_kind} {result.error}")
            if json.dumps(snapshot.native_state, sort_keys=True) != before:
                return QualificationCheck(name="continuation", passed=False, detail="forking mutated baseline state")
        except AdapterError as exc:
            return QualificationCheck(name="continuation", passed=False, detail=str(exc))
        signed = any("thoughtSignature" in p for p in content.get("parts") or [])
        return QualificationCheck(
            name="continuation", passed=True,
            detail="baseline forked into two independent branches with exact stateless replay"
                   + (" (including thought signatures)" if signed else " (no thought signature returned)"),
        )

    # ----- invocation ------------------------------------------------------------------------------

    def prepare(
        self,
        config: ModelConfiguration,
        messages: tuple[Message, ...],
        parent: ContinuationSnapshot | None,
        ctx: InvocationContext,
    ) -> PreparedInvocation:
        max_tokens = explicit(config, "max_output_tokens")
        if not isinstance(max_tokens, int):
            raise AdapterError(FailureKind.INVALID_STATE, "max_output_tokens must be an explicit integer")
        system = [m.content for m in messages if m.role is Role.SYSTEM]
        if any(m.role is Role.SYSTEM for m in messages[len(system):]):
            raise AdapterError(FailureKind.INVALID_STATE, "system messages must lead the conversation")
        if parent is not None:
            parent.verify_shape()
            state = parent.native_state
            if state.get("format") != STATE_FORMAT:
                raise AdapterError(FailureKind.INVALID_STATE, "unrecognised continuation state format")
            if state.get("model") != config.model:
                # Thought signatures are bound to the model that produced them.
                raise AdapterError(FailureKind.INVALID_STATE, "continuation state belongs to a different model")
            if messages[: len(parent.messages)] != parent.messages:
                raise AdapterError(FailureKind.INVALID_STATE, "conversation does not extend the baseline snapshot")
            contents = copy.deepcopy(state["contents"])
            system_instruction = copy.deepcopy(state.get("systemInstruction"))
            new = messages[len(parent.messages):]
        else:
            contents = []
            system_instruction = {"parts": [{"text": "\n\n".join(system)}]} if system else None
            new = messages[len(system):]
        for m in new:
            if m.role is Role.ASSISTANT:
                raise AdapterError(FailureKind.INVALID_STATE,
                                   "model turns must come from a continuation snapshot, not plain text")
            contents.append({"role": "user", "parts": [{"text": m.content}]})

        generation: dict[str, Any] = {"maxOutputTokens": max_tokens}
        thinking = {k: v for k, v in (("thinkingLevel", explicit(config, "thinking_level")),
                                      ("includeThoughts", explicit(config, "include_thoughts"))) if v is not None}
        if thinking:
            generation["thinkingConfig"] = thinking
        if (temperature := explicit(config, "temperature")) is not None:
            generation["temperature"] = temperature
        body: dict[str, Any] = {"contents": contents, "generationConfig": generation}
        if system_instruction is not None:
            body["systemInstruction"] = system_instruction
        if (web_search := explicit(config, "web_search")) is not None:
            if (not isinstance(web_search, dict) or len(web_search) != 1 or not SEARCH_TOOL_KEYS.issuperset(web_search)
                    or not isinstance(next(iter(web_search.values())), dict)):
                raise AdapterError(FailureKind.INVALID_STATE,
                                   "web_search must be a Google Search tool definition, e.g. {google_search: {}}")
            body["tools"] = [copy.deepcopy(web_search)]
        return PreparedInvocation(
            adapter=self.name,
            messages=messages,
            native_request={
                "endpoint": f"POST {self._model_path(config)}:generateContent",
                "client": {"package": "httpx2", "version": httpx2.__version__, "retries": 0},
                "body": body,
            },
        )

    def execute(
        self,
        config: ModelConfiguration,
        prepared: PreparedInvocation,
        ctx: InvocationContext,
        sink: ArtifactSink,
    ) -> NativeExecution:
        transport = CapturingTransport(self._transport_factory())
        try:
            return self._execute(config, prepared, transport)
        finally:
            sink.write_json("wire-exchanges.json", wire_record(transport.exchanges))

    def _execute(self, config: ModelConfiguration, prepared: PreparedInvocation, transport: CapturingTransport
                 ) -> NativeExecution:
        body = prepared.native_request["body"]
        path = prepared.native_request["endpoint"].split(" ", 1)[1]
        try:
            with self._client(config, transport) as client:
                response = client.post(path, content=json.dumps(body))
        except AdapterError as exc:
            return failed(FailureKind.PROVIDER_ERROR, "credentials", str(exc), CostIncurred.NO)
        except httpx2.TimeoutException as exc:
            # The request may have been processed and billed.
            return failed(FailureKind.AMBIGUOUS_TIMEOUT, "timeout", str(exc), CostIncurred.UNKNOWN)
        except httpx2.TransportError as exc:
            cost = CostIncurred.UNKNOWN if transport.exchanges else CostIncurred.NO
            return failed(FailureKind.TRANSIENT_TRANSPORT, "connection", str(exc), cost)

        if response.status_code != 200:
            status = _error_status(response)
            if response.status_code == 429:
                kind = FailureKind.RATE_LIMITED
            elif response.status_code >= 500:
                kind = FailureKind.TRANSIENT_TRANSPORT
            else:
                kind = FailureKind.PROVIDER_ERROR
            return failed(kind, status or f"http_{response.status_code}", _error_message(response), CostIncurred.NO,
                          status=response.status_code)

        sent = json.loads(transport.exchanges[-1]["request_body"])
        if sent != body:
            raise AdapterError(FailureKind.HARNESS_ERROR, "request body on the wire differs from the prepared body",
                               CostIncurred.YES)
        data = response.json()
        request_id = data.get("responseId")
        searching = "tools" in body
        observations = _observations(config, data.get("usageMetadata") or {},
                                     searches=_searches(data) if searching else None)

        def failure(kind: FailureKind, error: dict[str, Any]) -> NativeExecution:
            return NativeExecution(status="failed", native_response=data, request_id=request_id,
                                   finish_reason=_candidate(data).get("finishReason"), cost_incurred=CostIncurred.YES,
                                   failure_kind=kind, observations=observations, error=error)

        if data.get("modelVersion") != config.model:
            return failure(FailureKind.PROVIDER_ERROR,
                           {"type": "model_mismatch", "requested": config.model, "served": data.get("modelVersion")})
        blocked = (data.get("promptFeedback") or {}).get("blockReason")
        if blocked:
            return failure(FailureKind.REFUSAL, {"type": "prompt_blocked", "reason": blocked})
        candidate = _candidate(data)
        if not candidate:
            return failure(FailureKind.PROVIDER_ERROR, {"type": "no_candidates"})
        reason = candidate.get("finishReason")
        if reason in REFUSAL_REASONS:
            return failure(FailureKind.REFUSAL, {"type": "refusal", "reason": reason,
                                                 "safety_ratings": candidate.get("safetyRatings")})
        if searching:
            parts = [p for p in (candidate.get("content") or {}).get("parts") or []
                     if isinstance(p, dict) and not p.get("thought")]
            if reason == "TOO_MANY_TOOL_CALLS":
                return failure(FailureKind.PROVIDER_ERROR, {"type": "incomplete", "reason": reason,
                                                            "detail": "server tool loop stopped before a final answer"})
            ends_on_tool = bool(parts) and ("toolCall" in parts[-1] or "functionCall" in parts[-1])
            if reason == "STOP" and (ends_on_tool or not any(p.get("text") for p in parts)):
                return failure(FailureKind.PROVIDER_ERROR, {"type": "incomplete", "reason": reason,
                                                            "detail": "response ended without final answer text"})
        if reason not in ("STOP", "MAX_TOKENS"):
            return failure(FailureKind.PROVIDER_ERROR, {"type": "finish_reason", "reason": reason})
        return NativeExecution(status="completed", native_response=data, finish_reason=reason, request_id=request_id,
                               cost_incurred=CostIncurred.YES, observations=observations)

    def extract(self, execution: NativeExecution) -> ExtractedResponse:
        data = execution.native_response
        if execution.status != "completed" or data is None:
            raise AdapterError(FailureKind.HARNESS_ERROR, "cannot extract from a failed execution")
        candidate = _candidate(data)
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        thoughts = [p["text"] for p in parts if p.get("thought") and p.get("text")]
        return ExtractedResponse(
            final_answer=text,
            truncated=candidate.get("finishReason") == "MAX_TOKENS",
            finish_reason=candidate.get("finishReason"),
            reasoning_text="\n\n".join(thoughts) if thoughts else None,
        )

    def fork_state(
        self, prepared: PreparedInvocation, execution: NativeExecution, extracted: ExtractedResponse
    ) -> ContinuationSnapshot:
        data = execution.native_response or {}
        body = prepared.native_request["body"]
        content = copy.deepcopy(_candidate(data).get("content") or {"role": "model", "parts": []})
        return ContinuationSnapshot(
            adapter=self.name,
            configuration_key=str(data.get("modelVersion")),
            messages=prepared.messages + (Message(role=Role.ASSISTANT, content=extracted.final_answer),),
            native_state={
                "format": STATE_FORMAT,
                "model": data.get("modelVersion"),
                "response_id": data.get("responseId"),
                "systemInstruction": copy.deepcopy(body.get("systemInstruction")),
                # The model's content is replayed exactly as returned, including thought signatures.
                "contents": copy.deepcopy(body["contents"]) + [content],
            },
        )


_NO_KEY = ("no Gemini credentials found: add google.api_key to secrets.local.yaml (see secrets.example.yaml) "
           "or set GOOGLE_API_KEY or GEMINI_API_KEY")


def _is_vertex(config: ModelConfiguration) -> bool:
    return config.adapter_options.get("provider_endpoint") is not None


def _route_problem(config: ModelConfiguration) -> str | None:
    route, project = config.adapter_options.get("provider_endpoint"), config.adapter_options.get("project")
    if route is None:
        return None if project is None else f"adapter_options.project needs provider_endpoint: {VERTEX_ROUTE}"
    if route != VERTEX_ROUTE:
        return f"provider_endpoint must be {VERTEX_ROUTE} (Vertex AI) or omitted (Gemini Developer API), got {route!r}"
    if not isinstance(project, str) or not PROJECT.fullmatch(project):
        return "Vertex AI needs adapter_options.project: the Google Cloud project number or id, as a quoted string"
    return None


def _candidate(data: dict[str, Any]) -> dict[str, Any]:
    candidates = data.get("candidates") or []
    first = candidates[0] if candidates else {}
    return first if isinstance(first, dict) else {}


def _error(response: httpx2.Response) -> dict[str, Any]:
    try:
        value = response.json().get("error")
    except (json.JSONDecodeError, AttributeError):
        return {}
    return value if isinstance(value, dict) else {}


def _error_status(response: httpx2.Response) -> str | None:
    status = _error(response).get("status")
    return str(status) if status else None


def _error_message(response: httpx2.Response) -> str:
    return str(_error(response).get("message") or response.text[:500])


def _searches(data: dict[str, Any]) -> Observation:
    """Billed Google Search queries (Gemini 3+ unit): unique non-empty groundingMetadata.webSearchQueries."""
    source = "gemini groundingMetadata.webSearchQueries (unique non-empty; billed per search query, Gemini 3+)"
    metadata = _candidate(data).get("groundingMetadata")
    queries = metadata.get("webSearchQueries") if isinstance(metadata, dict) else None
    if isinstance(queries, list):
        return Observation(value=len({q for q in queries if isinstance(q, str) and q.strip()}), unit="requests",
                           source=source)
    usage = data.get("usageMetadata") or {}
    if usage.get("toolUsePromptTokenCount") or usage.get("billedToolCalls"):
        return Observation.missing("requests", source, "tool use reported without webSearchQueries")
    return Observation(value=0, unit="requests", source=f"{source} (no groundingMetadata)")


def _observations(config: ModelConfiguration, usage: dict[str, Any], *, searches: Observation | None = None
                  ) -> dict[str, Observation]:
    source = "gemini usageMetadata"
    values = {
        "input_tokens": usage.get("promptTokenCount"),
        "cached_input_tokens": usage.get("cachedContentTokenCount", 0 if "promptTokenCount" in usage else None),
        "candidates_tokens": usage.get("candidatesTokenCount"),
        "reasoning_tokens": usage.get("thoughtsTokenCount", 0 if "candidatesTokenCount" in usage else None),
        "tool_use_prompt_tokens": usage.get("toolUsePromptTokenCount", 0 if "promptTokenCount" in usage else None),
    }
    obs = {
        name: Observation(value=int(v), unit="tokens", source=source) if v is not None
        else Observation.missing("tokens", source, "not reported in usageMetadata")
        for name, v in values.items()
    }
    candidates, thoughts = values["candidates_tokens"], values["reasoning_tokens"]
    obs["output_tokens"] = (
        Observation(value=int(candidates) + int(thoughts or 0), unit="tokens",
                    source=f"{source}: candidatesTokenCount + thoughtsTokenCount")
        if candidates is not None else Observation.missing("tokens", source, "candidatesTokenCount not reported")
    )
    if searches is not None:
        obs["web_search_requests"] = searches
    obs["api_cost_usd"] = _cost(config, obs)
    return obs


def _cost(config: ModelConfiguration, obs: dict[str, Observation]) -> Observation:
    pricing = config.adapter_options.get("pricing")
    if not isinstance(pricing, dict):
        return Observation.missing("usd", "configuration pricing", "no pricing in configuration")

    def count(name: str) -> int | None:
        value = obs[name].value
        return int(value) if isinstance(value, int | float) else None

    input_tokens, output_tokens = count("input_tokens"), count("output_tokens")
    if input_tokens is None or output_tokens is None:
        return Observation.missing("usd", "configuration pricing", "input or output tokens not reported")
    if count("tool_use_prompt_tokens"):
        return Observation.missing("usd", "configuration pricing", "tool-use prompt tokens are not priced")
    rates: dict[str, Any] = pricing
    long_context = pricing.get("long_context")
    if isinstance(long_context, dict) and isinstance(threshold := long_context.get("threshold_input_tokens"), int):
        if input_tokens > threshold:
            rates = long_context
    cached = count("cached_input_tokens") or 0
    total = 0.0
    for tokens, key in ((input_tokens - cached, "input_usd_per_mtok"), (cached, "cached_input_usd_per_mtok"),
                        (output_tokens, "output_usd_per_mtok")):
        if not tokens:
            continue
        rate = rates.get(key)
        if not isinstance(rate, int | float):
            return Observation.missing("usd", "configuration pricing", f"no price for {key}")
        total += tokens * rate / 1_000_000
    if searches := obs.get("web_search_requests"):
        if searches.value is None:
            return Observation.missing("usd", "configuration pricing", "web_search_requests not reported")
        if searches.value:
            search_rate = pricing.get("web_search_usd_per_request")
            if not isinstance(search_rate, int | float):
                return Observation.missing("usd", "configuration pricing", "no price for web_search_requests")
            total += searches.value * search_rate
    return Observation(value=round(total, 8), unit="usd",
                       source=f"configuration pricing ({pricing.get('source', 'unspecified source')})")
