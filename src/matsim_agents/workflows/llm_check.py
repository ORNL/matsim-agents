##############################################################################
# Copyright (c) 2026, Oak Ridge National Laboratory                          #
# All rights reserved.                                                       #
#                                                                            #
# This file is part of MATSIM-AGENTS and is distributed under a BSD 3-clause #
# license. For the licensing terms see the LICENSE file in the top-level     #
# directory.                                                                 #
#                                                                            #
# SPDX-License-Identifier: BSD-3-Clause                                      #
##############################################################################

"""Independent readiness and portability qualification for LLM backends."""

from __future__ import annotations

import functools
import json
import os
import platform
import resource
import sys
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, model_validator

from matsim_agents.backends.llm.provider import (
    DEFAULT_MODELS,
    SUPPORTED_PROVIDERS,
    get_chat_model,
    list_copilot_models,
)
from matsim_agents.backends.llm.replies import invoke_model
from matsim_agents.backends.llm.servers import llm_endpoints
from matsim_agents.backends.llm.transcript import Contribution, Transcript
from matsim_agents.core.contracts import EvidenceLevel, ProvenanceRecord, WorkflowStatus
from matsim_agents.execution.placement import ResourcePlan
from matsim_agents.execution.run_directory import ScientificRunDirectory
from matsim_agents.workflows.investigation import ScientificHypothesis

PROVIDERS = SUPPORTED_PROVIDERS


class LLMCheckConfig(BaseModel):
    provider: str = "ollama"
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    mag_provider: str | None = Field(default=None, min_length=1)
    output_root: str = "./runs/llm-check"
    temperature: float = 0.0
    timeout_sec: int = Field(120, ge=1)
    expected_accelerators: int | None = Field(None, ge=1)
    tensor_parallel_size: int | None = Field(None, ge=1)
    pipeline_parallel_size: int = Field(1, ge=1)
    expected_devices: list[int] | None = Field(
        None,
        description=(
            "In-process models: device ordinals the model may occupy. The distributed "
            "stage checks the loaded model's device map against them."
        ),
    )
    context_length: int | None = Field(None, ge=1)
    concurrent_requests: int = Field(1, ge=1)
    long_context_output_tokens: int | None = Field(None, ge=1)
    long_context_prompt_tokens: int = Field(16_384, ge=1)
    long_context_tokenizer_path: str | None = None
    long_context_min_output_fraction: float = Field(0.95, gt=0.0, le=1.0)
    deterministic_prompt: str = "Return exactly the token PORTABILITY_OK and no additional text."
    scientific_objective: str = "Propose a testable hypothesis for stable elemental silicon."
    server: str | None = Field(
        None,
        min_length=1,
        description=(
            "Check this server of the plan's llm pool: from resources (default: its "
            "only server) or from the plan served by `matsim-agents resources serve`."
        ),
    )
    resources: ResourcePlan | None = None

    @property
    def uses_plan_server(self) -> bool:
        return self.server is not None or self.resources is not None

    @model_validator(mode="after")
    def _validate_provider(self) -> LLMCheckConfig:
        if self.uses_plan_server:
            if set_fields := sorted({"provider", "model", "base_url"} & self.model_fields_set):
                raise ValueError(
                    "llm-check takes its model from the plan's server; remove "
                    + ", ".join(set_fields)
                )
            if self.long_context_output_tokens is not None:
                if not self.long_context_tokenizer_path:
                    raise ValueError(
                        "long-context output check requires long_context_tokenizer_path"
                    )
                if self.context_length is None:
                    raise ValueError("long-context output check requires context_length")
                if (
                    self.long_context_prompt_tokens + self.long_context_output_tokens
                    > self.context_length
                ):
                    raise ValueError("long-context prompt and output limits exceed context_length")
            return self
        self.provider = self.provider.lower()
        if self.provider not in PROVIDERS:
            raise ValueError(f"provider must be one of {sorted(PROVIDERS)}")
        if self.provider == "mag":
            self.model = self.model or os.environ.get("MATSIM_MAG_MODEL")
            if not self.model:
                raise ValueError(
                    "MAG requires an explicit model ID from the account's /models catalog"
                )
            self.base_url = self.base_url or os.environ.get(
                "MATSIM_MAG_BASE_URL", "https://mag.genesis.americansciencecloud.org/v1"
            )
            self.mag_provider = self.mag_provider or os.environ.get("MATSIM_MAG_PROVIDER")
        elif self.provider == "copilot":
            if not self.model:
                raise ValueError(
                    "Copilot requires an explicit model ID from the account's Copilot model catalog"
                )
            if self.base_url:
                raise ValueError("the Copilot provider does not use base_url")
        else:
            self.model = self.model or DEFAULT_MODELS[self.provider]
        if self.provider == "vllm":
            self.base_url = self.base_url or "http://localhost:8000/v1"
            if not self.base_url.rstrip("/").endswith("/v1"):
                raise ValueError("vLLM base_url must identify the OpenAI-compatible /v1 root")
        if self.long_context_output_tokens is not None:
            if self.provider != "vllm":
                raise ValueError("long-context output qualification is currently vLLM-only")
            if not self.long_context_tokenizer_path:
                raise ValueError("long-context output check requires long_context_tokenizer_path")
            if self.context_length is None:
                raise ValueError("long-context output check requires context_length")
            if (
                self.long_context_prompt_tokens + self.long_context_output_tokens
                > self.context_length
            ):
                raise ValueError("long-context prompt and output limits exceed context_length")
        return self


class LLMCheckResult(BaseModel):
    run_id: str
    run_directory: str
    status: WorkflowStatus
    provider: str
    model: str
    stages: dict[str, bool]
    failure_reason: str | None = None
    long_context_output_passed: bool | None = None
    incomplete_replies: list[str] = Field(
        default_factory=list,
        description="Replies the token limit cut off or that contain no answer (see transcript).",
    )


def _get_json(url: str, timeout: int, api_key: str | None = None) -> Any:
    headers = {"Accept": "application/json"}
    if api_key and api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return json.loads(response.read().decode("utf-8"))


def probe_readiness(cfg: LLMCheckConfig) -> dict[str, Any]:
    """Check artifacts, credentials, or an already-running provider endpoint."""

    if cfg.provider == "vllm":
        key = cfg.api_key or os.environ.get("MATSIM_VLLM_API_KEY")
        payload = _get_json(f"{cfg.base_url.rstrip('/')}/models", cfg.timeout_sec, key)
        models = [entry.get("id") for entry in payload.get("data", [])]
        if cfg.model not in models:
            raise RuntimeError(f"configured model {cfg.model!r} not served; available={models}")
        return {"endpoint": cfg.base_url, "served_models": models}
    if cfg.provider == "ollama":
        base = cfg.base_url or os.environ.get("MATSIM_OLLAMA_BASE_URL", "http://localhost:11434")
        payload = _get_json(f"{base.rstrip('/')}/api/tags", cfg.timeout_sec)
        models = [entry.get("name") for entry in payload.get("models", [])]
        if cfg.model not in models:
            raise RuntimeError(
                f"configured Ollama model {cfg.model!r} not installed; available={models}"
            )
        return {"endpoint": base, "installed_models": models}
    if cfg.provider == "huggingface":
        location = Path(os.environ.get("MATSIM_HF_MODEL_PATH", cfg.model or ""))
        if location.exists():
            required = [location / "config.json"]
            missing = [str(path) for path in required if not path.is_file()]
            if missing:
                raise RuntimeError(f"incomplete local Hugging Face model: missing {missing}")
            return {"model_path": str(location.resolve()), "local": True}
        return {"model_id": cfg.model, "local": False}
    if cfg.provider == "mag":
        token = cfg.api_key or os.environ.get("AMSC_TOKEN")
        if not token:
            raise RuntimeError("mag readiness requires AMSC_TOKEN")
        payload = _get_json(f"{cfg.base_url.rstrip('/')}/models", cfg.timeout_sec, token)
        models = [entry.get("id") for entry in payload.get("data", [])]
        if cfg.model not in models:
            raise RuntimeError(
                f"configured MAG model {cfg.model!r} unavailable; available={models}"
            )
        return {
            "endpoint": cfg.base_url,
            "served_models": models,
            "mag_provider": cfg.mag_provider,
        }
    if cfg.provider == "copilot":
        models = list_copilot_models(cfg.api_key)
        if cfg.model not in models:
            raise RuntimeError(
                f"configured Copilot model {cfg.model!r} unavailable; available={models}"
            )
        return {
            "served_models": models,
            "authentication": "github_token" if cfg.api_key else "copilot_cli_account",
        }
    credential = "OPENAI_API_KEY" if cfg.provider == "openai" else "ANTHROPIC_API_KEY"
    if not (cfg.api_key or os.environ.get(credential)):
        raise RuntimeError(f"{cfg.provider} readiness requires {credential}")
    return {"credential": credential, "configured": True}


def _json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1].rsplit("```", 1)[0]
    start, stop = stripped.find("{"), stripped.rfind("}")
    if start < 0 or stop < start:
        raise ValueError("response does not contain a JSON object")
    value = json.loads(stripped[start : stop + 1])
    if not isinstance(value, dict):
        raise ValueError("structured response must be a JSON object")
    return value


def _accelerator_record() -> dict[str, Any]:
    record: dict[str, Any] = {
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "ROCR_VISIBLE_DEVICES": os.environ.get("ROCR_VISIBLE_DEVICES"),
        "ZE_AFFINITY_MASK": os.environ.get("ZE_AFFINITY_MASK"),
    }
    try:
        import torch

        record.update(
            {
                "torch_version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "accelerator_count": torch.cuda.device_count(),
                "accelerator_names": [
                    torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
                ],
            }
        )
    except ImportError:
        record["torch_available"] = False
    return record


def _model_devices(model: Any) -> set[str]:
    """Devices a loaded in-process model occupies: ordinals, or names such as ``cpu``."""

    pipeline = getattr(getattr(model, "llm", None), "pipeline", None)
    loaded = getattr(pipeline, "model", None)
    device_map = getattr(loaded, "hf_device_map", None)
    if device_map:
        values = device_map.values()
    elif loaded is not None and hasattr(loaded, "device"):
        values = [loaded.device]
    else:
        return set()
    devices = set()
    for value in values:
        index = getattr(value, "index", value)
        devices.add(str(index) if isinstance(index, int) else str(value).split(":")[-1])
    return devices


def _model_identity(cfg: LLMCheckConfig, readiness: dict[str, Any]) -> dict[str, Any]:
    return {
        "provider": cfg.provider,
        "model": cfg.model,
        "base_url": cfg.base_url,
        "mag_provider": cfg.mag_provider,
        "temperature": cfg.temperature,
        "tensor_parallel_size": cfg.tensor_parallel_size,
        "pipeline_parallel_size": cfg.pipeline_parallel_size,
        "expected_devices": cfg.expected_devices,
        "context_length": cfg.context_length,
        "readiness": readiness,
    }


def _raise_setup_failure(reason: str, _cfg: LLMCheckConfig) -> dict[str, Any]:
    raise RuntimeError(reason)


def _long_context_prompt(tokenizer_path: str, target_tokens: int) -> tuple[str, int]:
    """Build the longest local-tokenizer prompt that fits the requested context budget."""

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, local_files_only=True, trust_remote_code=True
    )
    instruction = (
        "Continue by outputting only QUAL_OK repeated with spaces until the response reaches "
        "the generation limit. Do not explain or stop early. Context:\n"
    )
    unit = "QUALIFICATION_CONTEXT "

    def token_count(repetitions: int) -> int:
        messages = [{"role": "user", "content": instruction + unit * repetitions}]
        if getattr(tokenizer, "chat_template", None):
            return len(
                tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            )
        return len(tokenizer.encode(messages[0]["content"], add_special_tokens=True))

    low, high = 0, target_tokens
    best_repetitions, best_count = 0, token_count(0)
    while low <= high:
        middle = (low + high) // 2
        count = token_count(middle)
        if count <= target_tokens:
            best_repetitions, best_count = middle, count
            low = middle + 1
        else:
            high = middle - 1
    if best_count < target_tokens - 32:
        raise RuntimeError(
            f"tokenizer could only construct {best_count} of {target_tokens} "
            "requested prompt tokens"
        )
    return instruction + unit * best_repetitions, best_count


def run_llm_check(
    cfg: LLMCheckConfig,
    *,
    model_factory: Callable[..., Any] = get_chat_model,
    readiness_probe: Callable[[LLMCheckConfig], dict[str, Any]] = probe_readiness,
) -> LLMCheckResult:
    """Run all LLM checks and persist a terminal result even on failure.

    With a plan server, the check runs against that server's endpoint, and its
    tensor-parallel size, device count, and context length default to the
    placement's.
    """

    if not cfg.uses_plan_server:
        return _run_llm_check(cfg, model_factory=model_factory, readiness_probe=readiness_probe)
    stack = ExitStack()
    try:
        services = stack.enter_context(llm_endpoints(cfg.resources, output_dir=cfg.output_root))
        endpoint = services.endpoint(cfg.server)
    except Exception as exc:  # noqa: BLE001 - a server that cannot start is a recorded failure
        stack.close()
        reason = f"plan server {cfg.server or '(only server)'} unavailable: {exc}"
        unresolved = cfg.model_copy(
            update={"provider": "plan-server", "model": cfg.server, "resources": None}
        )
        return _run_llm_check(
            unresolved,
            model_factory=model_factory,
            readiness_probe=functools.partial(_raise_setup_failure, reason),
        )
    with stack:
        resolved = cfg.model_copy(
            update={
                "provider": endpoint.provider,
                "model": endpoint.model,
                "base_url": endpoint.base_url,
                # None falls back to the provider default (MATSIM_VLLM_API_KEY or EMPTY).
                "api_key": cfg.api_key or endpoint.api_key,
                "tensor_parallel_size": cfg.tensor_parallel_size or endpoint.tensor_parallel_size,
                "pipeline_parallel_size": endpoint.pipeline_parallel_size
                or cfg.pipeline_parallel_size,
                # A vLLM server's devices are its workers; an in-process model is checked
                # against its assigned devices, not every device this process can see.
                "expected_accelerators": cfg.expected_accelerators
                or (endpoint.device_count if endpoint.provider == "vllm" else None),
                "expected_devices": cfg.expected_devices
                or (list(endpoint.devices) if endpoint.devices is not None else None),
                "context_length": cfg.context_length or endpoint.max_model_len,
                # Saved configs record the resolved endpoint, which reloads on its own.
                "server": None,
                "resources": None,
            }
        )
        return _run_llm_check(
            resolved, model_factory=model_factory, readiness_probe=readiness_probe
        )


def _run_llm_check(
    cfg: LLMCheckConfig,
    *,
    model_factory: Callable[..., Any],
    readiness_probe: Callable[[LLMCheckConfig], dict[str, Any]],
) -> LLMCheckResult:
    provenance = ProvenanceRecord(
        workflow="llm_readiness_check",
        evidence_level=EvidenceLevel.HYPOTHESIS,
        backend=cfg.provider,
        model_identifier=cfg.model,
        numerical_settings=cfg.model_dump(mode="json", exclude={"api_key"}),
    )
    run = ScientificRunDirectory.create(
        cfg.output_root,
        workflow="llm_readiness_check",
        request={"provider": cfg.provider, "model": cfg.model},
        resolved_config=cfg.model_dump(mode="json", exclude={"api_key"}),
        provenance=provenance,
    )
    stages = {
        name: False
        for name in ("readiness", "load", "generation", "structured", "discussion", "distributed")
    }
    transcript = Transcript(run.path, title=f"LLM check: {cfg.provider} `{cfg.model}`")
    model: Any = None
    long_context_output_passed = None

    def ask(
        contribution_id: str,
        kind: str,
        messages: list[Any],
        request_model: Any = None,
    ) -> str:
        reply = invoke_model(request_model or model, messages)
        transcript.add(
            Contribution.from_reply(
                reply,
                id=contribution_id,
                kind=kind,
                speaker=cfg.model or cfg.provider,
                provider=cfg.provider,
                model=cfg.model,
            ),
            prompt=messages,
        )
        return reply.text.strip()

    failure = None
    accelerator = _accelerator_record()
    run.write_json(
        "environment.json",
        {"python": sys.version, "platform": platform.platform(), "accelerator": accelerator},
    )
    try:
        readiness = readiness_probe(cfg)
        stages["readiness"] = True
        run.write_json("health.json", readiness)

        before_memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        load_start = time.perf_counter()
        model_kwargs = dict(
            provider=cfg.provider,
            model=cfg.model,
            temperature=cfg.temperature,
            base_url=cfg.base_url,
            api_key=cfg.api_key,
        )
        if cfg.provider == "mag":
            model_kwargs["mag_provider"] = cfg.mag_provider
        model = model_factory(**model_kwargs)
        construction_seconds = time.perf_counter() - load_start
        stages["load"] = True
        identity = _model_identity(cfg, readiness)
        run.write_json("model_identity.json", identity)

        generation_start = time.perf_counter()
        generated = ask(
            "generation", "generation", [HumanMessage(content=cfg.deterministic_prompt)]
        )
        generation_seconds = time.perf_counter() - generation_start
        if "PORTABILITY_OK" not in generated:
            raise RuntimeError("deterministic generation did not contain PORTABILITY_OK")
        stages["generation"] = True
        concurrency_start = time.perf_counter()
        if cfg.concurrent_requests > 1:
            with ThreadPoolExecutor(max_workers=cfg.concurrent_requests) as executor:
                concurrent_outputs = list(
                    executor.map(
                        lambda index: ask(
                            f"concurrent-{index + 1:03d}",
                            "concurrent_generation",
                            [HumanMessage(content=cfg.deterministic_prompt)],
                        ),
                        range(cfg.concurrent_requests),
                    )
                )
            if any("PORTABILITY_OK" not in output for output in concurrent_outputs):
                raise RuntimeError("one or more concurrent generations failed the invariant")
        else:
            concurrent_outputs = [generated]
        concurrent_seconds = time.perf_counter() - concurrency_start

        schema = ScientificHypothesis.model_json_schema()
        structured_prompt = (
            f"{cfg.scientific_objective}\nReturn only JSON matching this schema:\n"
            f"{json.dumps(schema, sort_keys=True)}"
        )
        structured_text = ask("structured", "structured", [HumanMessage(content=structured_prompt)])
        hypothesis = ScientificHypothesis.model_validate(_json_object(structured_text))
        stages["structured"] = True
        run.write_json("structured_hypothesis.json", hypothesis)

        proposal = ask("proposal", "proposal", [HumanMessage(content=cfg.scientific_objective)])
        critique_prompt = f"Critique this hypothesis and identify a missing test:\n{proposal}"
        critique = ask(
            "critique",
            "critique",
            [
                HumanMessage(content=cfg.scientific_objective),
                AIMessage(content=proposal),
                HumanMessage(content=critique_prompt),
            ],
        )
        revision_prompt = (
            "Revise the proposal in response to the critique and mention the critique."
        )
        revision = ask(
            "revision",
            "revision",
            [
                SystemMessage(content="Revise scientific claims only when evidence supports it."),
                HumanMessage(content=cfg.scientific_objective),
                AIMessage(content=proposal),
                HumanMessage(content=critique),
                HumanMessage(content=revision_prompt),
            ],
        )
        if not all((proposal, critique, revision)):
            raise RuntimeError("proposal, critique, and revision must all be nonempty")
        stages["discussion"] = True

        if cfg.expected_devices is not None:
            used = _model_devices(model)
            outside = sorted(set(used) - {str(device) for device in cfg.expected_devices})
            if not used or outside:
                raise RuntimeError(
                    f"in-process model occupies {sorted(used)}; expected only devices "
                    f"{cfg.expected_devices}"
                )
            identity["mapped_devices"] = sorted(used)
            run.write_json("model_identity.json", identity)
        if cfg.expected_accelerators is not None:
            if cfg.provider == "vllm":
                workers = (cfg.tensor_parallel_size or 0) * cfg.pipeline_parallel_size
                if workers != cfg.expected_accelerators:
                    raise RuntimeError(
                        "for remote vLLM, expected_accelerators must equal tensor_parallel_size "
                        "x pipeline_parallel_size; verify actual workers in the server launch log"
                    )
            elif accelerator.get("accelerator_count") != cfg.expected_accelerators:
                raise RuntimeError(
                    f"expected {cfg.expected_accelerators} accelerators, found "
                    f"{accelerator.get('accelerator_count', 0)}"
                )
        stages["distributed"] = True

        if cfg.long_context_output_tokens is not None:
            long_context_output_passed = False
            stress_prompt, measured_prompt_tokens = _long_context_prompt(
                cfg.long_context_tokenizer_path or "", cfg.long_context_prompt_tokens
            )
            stress_model = model_factory(**model_kwargs, max_tokens=cfg.long_context_output_tokens)
            stress_messages = [HumanMessage(content=stress_prompt)]
            stress_reply = invoke_model(stress_model, stress_messages)
            transcript.add(
                Contribution.from_reply(
                    stress_reply,
                    id="long-context-output",
                    kind="long_context_output",
                    speaker=cfg.model or cfg.provider,
                    provider=cfg.provider,
                    model=cfg.model,
                ),
                prompt=stress_messages,
            )
            expected_minimum = int(
                cfg.long_context_output_tokens * cfg.long_context_min_output_fraction
            )
            context_tokens = (
                stress_reply.prompt_tokens + stress_reply.completion_tokens
                if stress_reply.prompt_tokens is not None
                and stress_reply.completion_tokens is not None
                else None
            )
            stress_result = {
                "requested_prompt_tokens": cfg.long_context_prompt_tokens,
                "tokenizer_prompt_tokens": measured_prompt_tokens,
                "requested_max_output_tokens": cfg.long_context_output_tokens,
                "minimum_output_tokens": expected_minimum,
                "prompt_tokens": stress_reply.prompt_tokens,
                "completion_tokens": stress_reply.completion_tokens,
                "total_context_tokens": context_tokens,
                "context_length": cfg.context_length,
                "latency_s": stress_reply.latency_s,
                "tokens_per_second": (
                    stress_reply.completion_tokens / stress_reply.latency_s
                    if stress_reply.completion_tokens is not None and stress_reply.latency_s
                    else None
                ),
                "finish_reason": stress_reply.finish_reason,
                "truncated": stress_reply.truncated,
            }
            run.write_json("long-context-output.json", stress_result)
            if stress_reply.prompt_tokens is None:
                raise RuntimeError("long-context output response did not report prompt tokens")
            if stress_reply.completion_tokens is None:
                raise RuntimeError("long-context output response did not report completion tokens")
            if abs(stress_reply.prompt_tokens - measured_prompt_tokens) > 32:
                raise RuntimeError(
                    "server-reported prompt tokens differ from the tokenizer target by more than 32"
                )
            if stress_reply.completion_tokens > cfg.long_context_output_tokens:
                raise RuntimeError("long-context output exceeded the configured output token cap")
            if stress_reply.completion_tokens < expected_minimum:
                raise RuntimeError(
                    "long-context output ended before the configured output qualification target"
                )
            if context_tokens is None:
                raise RuntimeError("long-context output response did not report total token usage")
            if context_tokens > (cfg.context_length or 0):
                raise RuntimeError("reported prompt and completion tokens exceed context_length")
            long_context_output_passed = True

        after_memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        run.write_json(
            "performance.json",
            {
                "client_or_local_model_construction_seconds": construction_seconds,
                "generation_seconds": generation_seconds,
                "concurrent_generation_seconds": concurrent_seconds,
                "max_rss_before": before_memory,
                "max_rss_after": after_memory,
                "concurrent_requests_configured": cfg.concurrent_requests,
            },
        )
        status = WorkflowStatus.COMPLETE
    except Exception as exc:  # noqa: BLE001 - readiness failures are artifacts
        status = WorkflowStatus.FAILED
        failure = str(exc)
    result = LLMCheckResult(
        run_id=run.run_id,
        run_directory=str(run.path),
        status=status,
        provider=cfg.provider,
        model=cfg.model or "",
        stages=stages,
        failure_reason=failure,
        long_context_output_passed=long_context_output_passed,
        incomplete_replies=[item.id for item in transcript.contributions() if item.incomplete],
    )
    run.write_json("result.json", result)
    run.append_event("run_finished", {"status": status, "failure_reason": failure})
    return result


__all__ = ["LLMCheckConfig", "LLMCheckResult", "PROVIDERS", "probe_readiness", "run_llm_check"]
