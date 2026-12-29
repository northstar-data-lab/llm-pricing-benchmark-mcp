"""Async HTTP clients & normalizers for OpenRouter Models API and HuggingFace Hub API."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

import httpx

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
HF_MODELS_URL = "https://huggingface.co/api/models"


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(str(val))
    except ValueError:
        return None


def normalize_openrouter_model(
    item: dict[str, Any],
    *,
    record_type: str = "llm_api_pricing",
    monthly_input_m: float = 100.0,
    monthly_output_m: float = 25.0,
) -> dict[str, Any]:
    model_id = str(item.get("id") or "")
    provider = model_id.split("/", 1)[0] if "/" in model_id else "unknown"
    pricing = item.get("pricing") or {}
    prompt_per_tok = _to_float(pricing.get("prompt"))
    comp_per_tok = _to_float(pricing.get("completion"))
    prompt_1m = round(prompt_per_tok * 1_000_000, 6) if prompt_per_tok is not None and prompt_per_tok >= 0 else None
    comp_1m = round(comp_per_tok * 1_000_000, 6) if comp_per_tok is not None and comp_per_tok >= 0 else None

    # Standard 3:1 input:output blended price per 1M tokens
    blended_1m = (
        round((3.0 * prompt_1m + comp_1m) / 4.0, 6)
        if prompt_1m is not None and comp_1m is not None
        else None
    )
    est_monthly = (
        round(prompt_1m * monthly_input_m + comp_1m * monthly_output_m, 4)
        if prompt_1m is not None and comp_1m is not None
        else None
    )

    arch = item.get("architecture") or {}
    top_prov = item.get("top_provider") or {}
    created_ts = item.get("created")
    created_iso = (
        datetime.fromtimestamp(int(created_ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if isinstance(created_ts, (int, float)) and created_ts > 0
        else None
    )
    supported_params = item.get("supported_parameters") or []
    return {
        "recordType": record_type,
        "provider": provider,
        "modelId": model_id,
        "displayName": item.get("name") or model_id,
        "isOpenWeight": bool(item.get("is_open_weight", False)),
        "huggingFaceId": item.get("hugging_face_id"),
        "contextLength": item.get("context_length"),
        "maxCompletionTokens": top_prov.get("max_completion_tokens"),
        "modality": arch.get("modality"),
        "inputModalities": arch.get("input_modalities") or [],
        "outputModalities": arch.get("output_modalities") or [],
        "supportsTools": "tools" in supported_params,
        "supportsReasoning": "reasoning" in supported_params or "include_reasoning" in supported_params,
        "promptPricePer1MUsd": prompt_1m,
        "completionPricePer1MUsd": comp_1m,
        "blendedPricePer1MUsd": blended_1m,
        "estimatedMonthlyCostUsd": est_monthly,
        "createdAtIso": created_iso,
        "description": str(item.get("description") or "")[:400],
        "modelUrl": f"https://openrouter.ai/{model_id}" if model_id else "https://openrouter.ai/models",
    }


def normalize_hf_model(item: dict[str, Any]) -> dict[str, Any]:
    model_id = str(item.get("id") or "")
    provider = model_id.split("/", 1)[0] if "/" in model_id else "community"
    tags = item.get("tags") or []
    licenses = [t.split(":", 1)[1] for t in tags if isinstance(t, str) and t.startswith("license:")]
    return {
        "recordType": "huggingface_open_model",
        "provider": provider,
        "modelId": model_id,
        "displayName": model_id,
        "isOpenWeight": True,
        "pipelineTag": item.get("pipeline_tag"),
        "libraryName": item.get("library_name"),
        "downloads30d": item.get("downloads"),
        "likes": item.get("likes"),
        "trendingScore": item.get("trendingScore"),
        "licenses": licenses,
        "contextLength": None,
        "promptPricePer1MUsd": 0.0,
        "completionPricePer1MUsd": 0.0,
        "estimatedMonthlyCostUsd": 0.0,
        "createdAtIso": item.get("createdAt"),
        "modelUrl": f"https://huggingface.co/{model_id}" if model_id else "https://huggingface.co/models",
    }


class AiPricingClient:
    """Async read-only client for OpenRouter Models API and HuggingFace Hub API."""

    def __init__(
        self,
        *,
        timeout: float = 20.0,
        max_retries: int = 3,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.timeout = timeout
        self.max_retries = max_retries
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "AiPricingClient":
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout),
            headers={"User-Agent": "NorthstarDataLab-LLM-Pricing-MCP/1.0", "Accept": "application/json"},
            follow_redirects=True,
            transport=self._transport,
        )
        return self

    async def __aexit__(self, *_args: Any) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        if self._client is None:
            raise RuntimeError("Client must be used inside async with")
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = await self._client.get(url, params=params)
                resp.raise_for_status()
                return resp.json()
            except (httpx.HTTPError, ValueError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(0.5 * attempt)
        raise RuntimeError(f"GET {url} failed after {self.max_retries} attempts: {last_err}")

    async def fetch_openrouter_models(self) -> list[dict[str, Any]]:
        body = await self._get_json(OPENROUTER_MODELS_URL)
        return (body or {}).get("data") or []

    async def fetch_hf_models(
        self,
        *,
        search: str | None = None,
        task: str | None = None,
        sort: str = "downloads",
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"sort": sort, "direction": "-1", "limit": max(1, min(limit, 100))}
        if search:
            params["search"] = search
        if task:
            params["pipeline_tag"] = task
        body = await self._get_json(HF_MODELS_URL, params=params)
        return body if isinstance(body, list) else []
