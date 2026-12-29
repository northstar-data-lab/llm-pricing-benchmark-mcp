"""Unit and schema guardrail tests for llm-pricing-benchmark-mcp."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

from src.main import PPE_EVENT_NAME, run_pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]


def _mock_transport() -> httpx.MockTransport:
    def _handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "openrouter.ai" in url:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "deepseek/deepseek-r2",
                            "name": "DeepSeek R2",
                            "is_open_weight": True,
                            "context_length": 131072,
                            "pricing": {"prompt": "0.0000005", "completion": "0.000002"},
                            "architecture": {"modality": "text->text"},
                            "supported_parameters": ["tools", "reasoning"],
                            "created": 1767000000,
                        },
                        {
                            "id": "anthropic/claude-sonnet-4",
                            "name": "Claude Sonnet 4",
                            "is_open_weight": False,
                            "context_length": 200000,
                            "pricing": {"prompt": "0.000003", "completion": "0.000015"},
                            "architecture": {"modality": "text+image->text"},
                            "supported_parameters": ["tools"],
                            "created": 1766000000,
                        },
                    ]
                },
            )
        if "huggingface.co" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "Qwen/Qwen3-32B",
                        "downloads": 5000000,
                        "likes": 4200,
                        "pipeline_tag": "text-generation",
                        "tags": ["license:apache-2.0"],
                    }
                ],
            )
        return httpx.Response(404)

    return httpx.MockTransport(_handler)


def test_pricing_compare_and_hf() -> None:
    items: list[dict[str, Any]] = []

    async def _push(rec: dict[str, Any], ev: str) -> bool:
        assert ev == PPE_EVENT_NAME
        items.append(rec)
        return False

    summary = asyncio.run(
        run_pipeline(
            {
                "mode": "model_cost_compare",
                "providers": ["deepseek", "anthropic"],
                "monthlyInputTokensM": 100,
                "monthlyOutputTokensM": 20,
            },
            push_and_charge=_push,
            transport=_mock_transport(),
        )
    )
    assert summary["warnings"] == []
    assert len(items) == 2
    assert items[0]["modelId"] == "deepseek/deepseek-r2"
    assert items[0]["estimatedMonthlyCostUsd"] == 90.0

    hf_items: list[dict[str, Any]] = []

    async def _push2(rec: dict[str, Any], _ev: str) -> bool:
        hf_items.append(rec)
        return False

    s2 = asyncio.run(
        run_pipeline({"mode": "huggingface_open_models"}, push_and_charge=_push2, transport=_mock_transport())
    )
    assert s2["warnings"] == []
    assert hf_items[0]["licenses"] == ["apache-2.0"]


def test_schema_guardrails() -> None:
    actor = json.loads((REPO_ROOT / ".actor/actor.json").read_text(encoding="utf-8"))
    assert actor["version"] == "1.0"
    assert len(actor["title"]) <= 63
    assert actor["output"] == "./output_schema.json"
    inp = json.loads((REPO_ROOT / ".actor/input_schema.json").read_text(encoding="utf-8"))
    for k, v in inp["properties"].items():
        if v.get("editor") == "stringList":
            assert "enum" not in (v.get("items") or {}), k
    ppe = json.loads((REPO_ROOT / ".actor/pay_per_event.json").read_text(encoding="utf-8"))
    assert ppe[PPE_EVENT_NAME]["eventPriceUsd"] == 0.005
