"""Main pipeline for AI Model & LLM API Pricing, Context & Open-Weights Intel (MCP)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .client import AiPricingClient, normalize_hf_model, normalize_openrouter_model

PPE_EVENT_NAME = "record-extracted"
VALID_MODES = frozenset({"llm_api_pricing", "model_cost_compare", "huggingface_open_models"})

PushAndChargeFn = Callable[[dict[str, Any], str], Awaitable[bool]]


def _clean_list(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, str):
        items = [x.strip() for x in raw.split(",")]
    elif isinstance(raw, list):
        items = [str(x).strip() for x in raw]
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for x in items:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def parse_actor_input(raw_input: dict[str, Any] | None) -> dict[str, Any]:
    data = raw_input or {}
    mode = str(data.get("mode") or "llm_api_pricing").strip()
    if mode not in VALID_MODES:
        mode = "llm_api_pricing"
    hf_sort = str(data.get("hfSort") or "downloads").strip()
    if hf_sort not in {"downloads", "likes", "trendingScore"}:
        hf_sort = "downloads"
    return {
        "mode": mode,
        "providers": [p.lower() for p in _clean_list(data.get("providers"))],
        "keywords": [k.lower() for k in _clean_list(data.get("keywords"))],
        "maxPromptPricePer1M": max(0.0, float(data.get("maxPromptPricePer1M") or 0.0)),
        "minContextLength": max(0, int(data.get("minContextLength") or 0)),
        "onlyOpenWeight": bool(data.get("onlyOpenWeight", False)),
        "monthlyInputTokensM": max(0.0, float(data.get("monthlyInputTokensM") or 100.0)),
        "monthlyOutputTokensM": max(0.0, float(data.get("monthlyOutputTokensM") or 25.0)),
        "hfTask": str(data.get("hfTask") or "").strip() or None,
        "hfSort": hf_sort,
        "maxItems": max(0, min(int(data.get("maxItems") if data.get("maxItems") is not None else 30), 500)),
    }


async def run_pipeline(
    raw_input: dict[str, Any] | None,
    *,
    push_and_charge: PushAndChargeFn,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    cfg = parse_actor_input(raw_input)
    mode = cfg["mode"]
    checked_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    warnings: list[str] = []
    records: list[dict[str, Any]] = []

    async with AiPricingClient(transport=transport) as client:
        if mode in {"llm_api_pricing", "model_cost_compare"}:
            try:
                raw_models = await client.fetch_openrouter_models()
                prov_set = set(cfg["providers"])
                kws = cfg["keywords"]
                for m in raw_models:
                    rec = normalize_openrouter_model(
                        m,
                        record_type="model_cost_comparison" if mode == "model_cost_compare" else "llm_api_pricing",
                        monthly_input_m=cfg["monthlyInputTokensM"],
                        monthly_output_m=cfg["monthlyOutputTokensM"],
                    )
                    if prov_set and rec["provider"].lower() not in prov_set:
                        continue
                    if cfg["onlyOpenWeight"] and not rec["isOpenWeight"]:
                        continue
                    if cfg["minContextLength"] > 0 and (rec["contextLength"] or 0) < cfg["minContextLength"]:
                        continue
                    if cfg["maxPromptPricePer1M"] > 0:
                        pp = rec["promptPricePer1MUsd"]
                        if pp is None or pp > cfg["maxPromptPricePer1M"]:
                            continue
                    if kws:
                        hay = f"{rec['modelId']} {rec['displayName']} {rec['description']}".lower()
                        if not any(kw in hay for kw in kws):
                            continue
                    rec["checkedAtIso"] = checked_at
                    records.append(rec)

                if mode == "model_cost_compare":
                    records = [r for r in records if r["estimatedMonthlyCostUsd"] is not None]
                    records.sort(key=lambda r: float(r["estimatedMonthlyCostUsd"]))
                else:
                    records.sort(
                        key=lambda r: (
                            r["createdAtIso"] or "",
                            -(r["blendedPricePer1MUsd"] if r["blendedPricePer1MUsd"] is not None else 9999.0),
                        ),
                        reverse=True,
                    )
            except RuntimeError as exc:
                warnings.append(f"OpenRouter models fetch error: {exc}")

        elif mode == "huggingface_open_models":
            try:
                search_term = cfg["keywords"][0] if cfg["keywords"] else None
                raw_hf = await client.fetch_hf_models(
                    search=search_term,
                    task=cfg["hfTask"],
                    sort=cfg["hfSort"],
                    limit=max(20, cfg["maxItems"] or 50),
                )
                for m in raw_hf:
                    rec = normalize_hf_model(m)
                    if cfg["keywords"] and len(cfg["keywords"]) > 1:
                        hay = f"{rec['modelId']} {rec.get('pipelineTag') or ''}".lower()
                        if not any(kw in hay for kw in cfg["keywords"]):
                            continue
                    rec["checkedAtIso"] = checked_at
                    records.append(rec)
            except RuntimeError as exc:
                warnings.append(f"HuggingFace models fetch error: {exc}")

    matched_total = len(records)
    if cfg["maxItems"] > 0:
        records = records[: cfg["maxItems"]]

    pushed = 0
    budget_hit = False
    for rec in records:
        hit = await push_and_charge(rec, PPE_EVENT_NAME)
        pushed += 1
        if hit:
            budget_hit = True
            break

    return {
        "schemaVersion": "1.0",
        "mode": mode,
        "matchedRecords": matched_total,
        "recordsReturned": pushed,
        "budgetLimitReached": budget_hit,
        "ppeEventName": PPE_EVENT_NAME,
        "warnings": warnings,
        "checkedAtIso": checked_at,
    }


async def run_apify_actor() -> None:
    from apify import Actor

    async with Actor:
        raw_input = await Actor.get_input() or {}
        cfg = parse_actor_input(raw_input)
        Actor.log.info("Starting AI Model & LLM Pricing Benchmark MCP (mode=%s)", cfg["mode"])

        async def _push_and_charge(record: dict[str, Any], event_name: str) -> bool:
            res = await Actor.push_data(record, charged_event_name=event_name)
            return bool(getattr(res, "event_charge_limit_reached", False))

        summary = await run_pipeline(raw_input, push_and_charge=_push_and_charge)
        await Actor.set_value("OUTPUT", summary)
        Actor.log.info(
            "Completed run: recordsReturned=%s warnings=%s",
            summary["recordsReturned"],
            len(summary["warnings"]),
        )


async def cli_or_actor_main() -> None:
    parser = argparse.ArgumentParser(description="AI Model & LLM API Pricing Benchmark MCP")
    parser.add_argument("--local-input", type=str, default=None)
    args, _ = parser.parse_known_args()
    if args.local_input is not None:
        raw_input = json.loads(Path(args.local_input).read_text(encoding="utf-8"))
        items: list[dict[str, Any]] = []

        async def _local_push(rec: dict[str, Any], _ev: str) -> bool:
            items.append(rec)
            return False

        summary = await run_pipeline(raw_input, push_and_charge=_local_push)
        print(json.dumps({"summary": summary, "items": items}, ensure_ascii=False, indent=2))
        return
    await run_apify_actor()
