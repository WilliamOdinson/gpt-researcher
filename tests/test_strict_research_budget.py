import asyncio

import pytest

from gpt_researcher.utils import llm
from gpt_researcher.utils.research_budget import (
    ResearchBudget, NoBudget, InvalidBudget, active_budget, input_bound,
)


MODEL = "gpt-6.1-sol-1gtjfzlv8i"
MESSAGES = [{"role": "user", "content": "example"}]
STAGE = "deep_research_plan"


@pytest.mark.asyncio
async def test_exact_boundary_and_wait_for_refund():
    size, _ = input_bound(MESSAGES)
    ledger = ResearchBudget(size + 640, ())
    _, row = await ledger.reserve(MESSAGES, 4000, STAGE, MODEL, "openai")
    assert row["granted"] == 128
    waiter = asyncio.create_task(ledger.reserve(MESSAGES, None, STAGE, MODEL, "openai"))
    await asyncio.sleep(0)
    assert not waiter.done()
    ledger.settle(row, None, "pre_dispatch")
    _, row = await waiter
    ledger.settle(row, None, "timeout")
    with pytest.raises(NoBudget):
        await ledger.reserve(MESSAGES, 4000, STAGE, MODEL, "openai")
    assert ledger.snapshot()["remaining"] == 0


@pytest.mark.asyncio
async def test_fit_and_invalidate():
    ledger = ResearchBudget(800, ())
    original = [{"role": "user", "content": "query: " + "x"*900 + " end"}]
    fitted, row = await ledger.reserve(
        original, 4000, STAGE, MODEL, "openai", ("query: ", ["short", "x"*900], " end"),
    )
    assert fitted[0]["content"] == "query: short end"
    ledger.settle(row, {"input_tokens": 999, "output_tokens": 1}, "response")
    summary = ledger.snapshot()
    assert summary["confirmed_spend"] == 1004
    assert summary["conservative_spend"] <= 800
    with pytest.raises(InvalidBudget):
        await ledger.reserve(MESSAGES, 4000, STAGE, MODEL, "openai")


@pytest.mark.asyncio
async def test_dispatch_retry_and_exclusion(monkeypatch):
    configs = []

    class Provider:
        last_response_metadata = {}
        last_usage_metadata = {"input_tokens": 70, "output_tokens": 10}

        async def get_chat_response(self, *args, **kwargs):
            return "" if len(configs) == 1 else "done"

    def provider(_name, **kwargs):
        configs.append(kwargs)
        return Provider()

    async def no_sleep(_):
        pass

    monkeypatch.setattr(llm, "get_llm", provider)
    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    ledger = ResearchBudget(5000, {"report_generation"})
    token = active_budget.set(ledger)
    try:
        assert await llm.create_chat_completion(
            MESSAGES, MODEL, llm_provider="openai", usage_tag=STAGE,
            llm_kwargs={"max_retries": 7},
        ) == "done"
        await llm.create_chat_completion(MESSAGES, MODEL, llm_provider="openai",
                                         usage_tag="report_generation")
    finally:
        active_budget.reset(token)
    assert len(ledger.attempts) == 2
    assert all(c["max_retries"] == 0 and c["max_tokens"] < 1000 for c in configs[:2])
    assert ledger.snapshot()["confirmed_spend"] == 240
