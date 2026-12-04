from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

from openhands.sdk.llm.call_context import (
    apply_llm_call_context,
    resolve_llm_call_context,
)
from openhands.sdk.llm.options.common import (
    apply_defaults_if_absent,
    apply_extra_body,
    apply_extra_headers,
    is_openrouter,
)


if TYPE_CHECKING:
    from openhands.sdk.llm.call_context import LLMCallContext
    from openhands.sdk.llm.utils.litellm_provider import LLMProvider


def select_chat_options(
    llm,
    user_kwargs: dict[str, Any],
    has_tools: bool,
    call_context: LLMCallContext | None = None,
    *,
    gateway_provider: LLMProvider | None = None,
) -> dict[str, Any]:
    """Behavior-preserving extraction of _normalize_call_kwargs.

    This keeps the exact provider-aware mappings and precedence.
    """
    # First pass: apply simple defaults without touching user-supplied values
    max_output_tokens = llm.effective_max_output_tokens
    defaults: dict[str, Any] = {
        "top_k": llm.top_k,
        "top_p": llm.top_p,
        "temperature": llm.temperature,
        # OpenAI-compatible param is `max_completion_tokens`
        "max_completion_tokens": max_output_tokens,
    }
    out = apply_defaults_if_absent(user_kwargs, defaults)

    # Azure -> uses max_tokens instead
    if llm.model.startswith("azure"):
        if "max_completion_tokens" in out:
            out["max_tokens"] = out.pop("max_completion_tokens")

    out = apply_extra_headers(out, llm)
    out = apply_extra_body(out, llm)

    model_features = llm._model_features()
    supports_reasoning_effort = model_features.supports_reasoning_effort
    reasoning_source = model_features.sources.get("supports_reasoning_effort")
    if supports_reasoning_effort:
        if llm.reasoning_effort is not None:
            out["reasoning_effort"] = llm.reasoning_effort
        if (
            reasoning_source in {"caller", "endpoint", "sdk"}
            and out.get("reasoning_effort") is not None
        ):
            allowed = list(out.get("allowed_openai_params") or [])
            if "reasoning_effort" not in allowed:
                allowed.append("reasoning_effort")
            out["allowed_openai_params"] = allowed
    elif (
        llm.reasoning_effort is not None
        and "reasoning_effort" in llm.model_fields_set
        and out.get("reasoning_effort") is None
        and (out.get("extra_body") or {}).get("reasoning_effort") is None
    ):
        warnings.warn(
            f"Configured reasoning_effort was omitted for {llm.model!r} because "
            "the model's support for it is disabled or unconfirmed. If the endpoint "
            "accepts it, set capability_overrides={'supports_reasoning_effort': True}.",
            stacklevel=2,
        )

    model_name = llm._model_name_for_capabilities()
    # Opting into an exact request parameter says nothing about sampling support.
    if model_features.supports_sampling_params is False or (
        model_features.supports_sampling_params is None
        and supports_reasoning_effort
        and reasoning_source != "caller"
        and "gemini" not in model_name.lower()
    ):
        out.pop("temperature", None)
        out.pop("top_p", None)
        out.pop("top_k", None)

    if model_features.thinking_mode == "manual":
        if llm.extended_thinking_budget and max_output_tokens:
            budget_tokens = min(
                llm.extended_thinking_budget,
                max_output_tokens - 1,
            )
            out["thinking"] = {
                "type": "enabled",
                "budget_tokens": budget_tokens,
            }
            existing = out.get("extra_headers") or {}
            out["extra_headers"] = {
                "anthropic-beta": "interleaved-thinking-2025-05-14",
                **existing,
            }
            out["max_tokens"] = max_output_tokens
        out.pop("temperature", None)
        out.pop("top_p", None)
        out.pop("top_k", None)

    # Tools: if not using native, strip tool_choice so we don't confuse providers
    if not has_tools:
        out.pop("tools", None)
        out.pop("tool_choice", None)

    # Send prompt_cache_retention only if model supports it
    if model_features.supports_prompt_cache_retention and llm.prompt_cache_retention:
        out["prompt_cache_retention"] = llm.prompt_cache_retention

    context = resolve_llm_call_context(call_context)
    apply_llm_call_context(
        out,
        context,
        supports_prompt_cache_key=model_features.supports_prompt_cache_key,
        openrouter=is_openrouter(llm),
        gateway_provider=gateway_provider,
    )

    return out
