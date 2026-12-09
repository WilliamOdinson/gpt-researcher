import asyncio
from types import SimpleNamespace

import pytest
from langchain_openai import ChatOpenAI

from gpt_researcher.utils import llm
from gpt_researcher.actions.agent_creator import choose_agent
from gpt_researcher.utils.research_budget import (
    ResearchBudget, NoBudget, InvalidBudget, active_budget, input_bound,
)


MODEL = "gpt-6.1-sol-1gtjfzlv8i"


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [True, False])
async def test_empty_agent_selection_fallback_is_strict_only(monkeypatch, strict):
    attempts = []

    class Provider:
        last_response_metadata = {}
        last_usage_metadata = {"input_tokens": 20, "output_tokens": 10}

        async def get_chat_response(self, *args, **kwargs):
            attempts.append(1)
            return "" if len(attempts) == 1 else '{"server":"Chosen","agent_role_prompt":"Research."}'

    async def no_sleep(_):
        pass

    monkeypatch.setattr(llm, "get_llm", lambda *args, **kwargs: Provider())
    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    costs = []
    ledger = ResearchBudget(10000, ())
    token = active_budget.set(ledger if strict else None)
    try:
        agent, _ = await choose_agent(
            "fixture", SimpleNamespace(smart_llm_model=MODEL, smart_llm_provider="openai", llm_kwargs={}),
            cost_callback=costs.append,
        )
    finally:
        active_budget.reset(token)
    assert agent == ("Default Agent" if strict else "Chosen")
    assert len(attempts) == (1 if strict else 2)
    if strict:
        stats = ledger.snapshot()
        assert stats["confirmed_spend"] == stats["conservative_spend"] == 70
        assert stats["agent_selection_fallbacks"] == 1
        assert stats["attempts"][0]["outcome"] == "empty_response"
        assert stats["attempts"][0]["fallback"] == "default_agent"
        assert costs == pytest.approx([0.00007])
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
        original, 4000, "deep_process_results", MODEL, "openai",
        ("query: ", ["short", "x"*900], " end"),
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
            MESSAGES, MODEL, llm_provider="openai", usage_tag="deep_process_results",
            llm_kwargs={"max_retries": 7},
        ) == "done"
        await llm.create_chat_completion(MESSAGES, MODEL, llm_provider="openai",
                                         usage_tag="report_generation")
    finally:
        active_budget.reset(token)
    assert len(ledger.attempts) == 2
    assert all(c["max_retries"] == 0 and c["max_tokens"] < 1000 for c in configs[:2])
    assert ledger.snapshot()["confirmed_spend"] == 240
    assert [row["outcome"] for row in ledger.attempts] == ["empty_response", "response"]
    assert all(row["usage_status"] == "confirmed" for row in ledger.attempts)
    assert all(row["estimated_cost_usd"] == pytest.approx(0.00012) for row in ledger.attempts)


@pytest.mark.asyncio
async def test_serialized_completion_limit():
    ledger = ResearchBudget(5000, ())
    messages, row = await ledger.reserve(MESSAGES, 4000, STAGE, MODEL, "openai")
    client = ChatOpenAI(model=MODEL, api_key="mock", max_tokens=row["granted"], max_retries=0)
    payload = client._get_request_payload(messages)
    assert payload["max_completion_tokens"] == row["granted"]
    assert "max_tokens" not in payload
    ledger.settle(row, None, "pre_dispatch")


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_dispatch_interruption(monkeypatch, cancel):
    entered = asyncio.Event()

    class HangingProvider:
        last_usage_metadata = None

        async def get_chat_response(self, *args, **kwargs):
            entered.set()
            await asyncio.Future()

    monkeypatch.setattr(llm, "get_llm", lambda *args, **kwargs: HangingProvider())
    monkeypatch.setattr(llm, "LLM_MAX_ATTEMPTS", 1)
    monkeypatch.setenv("GR_LLM_REQUEST_TIMEOUT_S", "0.02")
    ledger = ResearchBudget(5000, ())
    token = active_budget.set(ledger)
    try:
        task = asyncio.create_task(llm.create_chat_completion(
            MESSAGES, MODEL, llm_provider="openai", usage_tag=STAGE,
        ))
        await entered.wait()
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
            await task
    finally:
        active_budget.reset(token)
    assert ledger.attempts[0]["uncertainty"] == ("cancelled" if cancel else "timeout")
    assert ledger.snapshot()["uncertain_spend"] == ledger.attempts[0]["reserved"]


@pytest.mark.asyncio
@pytest.mark.parametrize("enough_budget", [True, False])
async def test_planning_retry_needs_less_evidence_and_greater_headroom(monkeypatch, enough_budget):
    messages = [{"role": "user", "content": "query " + "a"*900 + "b"*900}]
    evidence = ("query ", ["a"*900, "b"*900], "")
    ledger = ResearchBudget(8000 if enough_budget else 1000, ())

    class Empty:
        last_response_metadata = {}

        def __init__(self, cap):
            self.last_usage_metadata = {"input_tokens": 20, "output_tokens": cap}

        async def get_chat_response(self, *args, **kwargs):
            return ""

    monkeypatch.setattr(llm, "get_llm", lambda _, **opts: Empty(opts["max_tokens"]))
    token = active_budget.set(ledger)
    try:
        with pytest.raises(NoBudget):
            await llm.create_chat_completion(
                messages, MODEL, llm_provider="openai", usage_tag=STAGE, budget_evidence=evidence,
            )
    finally:
        active_budget.reset(token)
    assert len(ledger.attempts) == (2 if enough_budget else 1)
    first = ledger.attempts[0]
    if enough_budget:
        assert first["granted"] == 600
        retry = ledger.attempts[1]
        assert retry["input_bound"] < first["input_bound"]
        assert retry["granted"] > first["granted"]
    assert ledger.snapshot()["conservative_spend"] <= ledger.total
