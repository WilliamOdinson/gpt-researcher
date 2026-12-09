"""Offline research lifecycle with real admission and synthetic retrieval."""
import socket
from types import SimpleNamespace

import pytest

import gpt_researcher
from gpt_researcher.actions.report_generation import generate_report
from gpt_researcher.mcp.research import MCPResearchSkill
from gpt_researcher.skills import deep_research as deep
from gpt_researcher.skills.writer import ReportGenerator
from gpt_researcher.utils import llm
from gpt_researcher.utils.research_budget import (
    InvalidBudget, ResearchBudget, active_budget, input_bound,
)

MODEL = "gpt-6.1-sol-1gtjfzlv8i"


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("Unexpected network operation")
    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket.socket, "connect_ex", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", [5000, 10000, 25000])
async def test_research_to_writer(monkeypatch, budget):
    for key, value in {
        "GR_STRICT_RESEARCH_BUDGET": "1", "GR_RESEARCH_BUDGET": str(budget),
        "GR_BUDGET_OUTPUT_WEIGHT": "5", "GR_BUDGET_FORCE_FULL": "1",
        "GR_ORCHESTRATOR": "prompted", "GR_MAX_CONTEXT_WORDS": "0",
        "GR_REPORT_WORDS": "3000", "GR_REPORT_REWRITE": "0",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("GR_ORCH_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("GR_STOP_TOTAL_TOKENS", raising=False)
    dispatches = []

    class Provider:
        last_response_metadata = {}

        def __init__(self, cap):
            self.cap = cap

        async def get_chat_response(self, messages, *args, **kwargs):
            prompt = messages[-1]["content"]
            bound, _ = input_bound(messages)
            ledger = active_budget.get()
            dispatches.append(ledger is not None)
            if "generate 2 unique search queries" in prompt:
                out = '[{"query":"first","researchGoal":"first goal"},{"query":"second","researchGoal":"second goal"}]'
            elif "extract key learnings" in prompt:
                out = '{"learnings":[{"insight":"A result","sourceUrl":"https://example.org"}],"followUpQuestions":[]}'
            elif "Evidence pool" in prompt:
                out = "KEEP: ALL\nALLOC: uniform\nDECISION: TERMINATE"
            elif "Original query:" in prompt:
                out = '{"questions":["A follow-up?"]}'
            else:
                out = "Mock report"
            self.last_usage_metadata = {"input_tokens": min(bound, 200), "output_tokens": 50}
            assert self.cap >= 50
            if ledger:
                assert ledger.committed + ledger.pending <= budget
            return out

    monkeypatch.setattr(llm, "get_llm", lambda _name, **kwargs: Provider(kwargs["max_tokens"]))

    class Child:
        def __init__(self, query, **kwargs):
            self.query = query
            self.visited_urls = {"https://example.org"}
            self.research_sources = []

        async def conduct_research(self):
            if self.query == "second":
                await llm.create_chat_completion(
                    [{"role": "user", "content": "x" * (budget + 1)}],
                    MODEL, llm_provider="openai", usage_tag="agent_selection",
                )
            return "Source: https://example.org\nA result"

    monkeypatch.setattr(gpt_researcher, "GPTResearcher", Child)
    query = "x" * 6000 if budget == 5000 else "What was observed?"
    root = SimpleNamespace(
        query=query, cfg=SimpleNamespace(
            strategic_llm_provider="openai", strategic_llm_model=MODEL, reasoning_effort="low",
            llm_kwargs={}, deep_research_depth=1, deep_research_breadth=2,
            deep_research_concurrency=2,
        ),
        websocket=None, tone=None, headers={}, visited_urls=set(), retrievers=[],
        mcp_configs=None, mcp_strategy=None, log_handler=None, get_costs=lambda: 0,
        memory=SimpleNamespace(get_embeddings=lambda: SimpleNamespace(
            embed_documents=lambda texts: [[1.0] for _ in texts]
        )),
    )
    skill = deep.DeepResearchSkill(root)
    monkeypatch.setattr(skill.trajectory_logger, "save", lambda: "mock.json")
    monkeypatch.setattr(deep._global_search_cache, "save", lambda: None)
    monkeypatch.setattr(deep._global_scraper_cache, "save", lambda: None)
    ledgers = []
    snapshot = ResearchBudget.snapshot

    def freeze(ledger):
        assert ledger.pending == 0
        ledgers.append(ledger)
        return snapshot(ledger)

    monkeypatch.setattr(ResearchBudget, "snapshot", freeze)
    await skill.run()
    summary = skill.research_budget_info["strict"]
    assert summary["valid"]
    assert summary["denied"] > 0
    assert summary["conservative_spend"] <= budget
    assert summary["first_policy_checkpoint_reached"] == (budget != 5000)
    if budget != 5000:
        assert summary["achieved_breadth_by_depth"] == {1: 1}
        assert skill.research_budget_info["terminate_ignored"] == 1
    else:
        assert summary["budget_preempted_first_policy"]
        assert not dispatches
    assert active_budget.get() is None
    assert await generate_report(
        query=query, context=root.context, agent_role_prompt="Write the final report.",
        report_type="deep", tone=None, report_source="web", websocket=None,
        cfg=SimpleNamespace(smart_llm_model=MODEL, smart_llm_provider="openai",
                            smart_token_limit=12000, llm_kwargs={}),
        custom_prompt="Summarize the observed evidence.",
    ) == "Mock report"
    assert dispatches[-1] is False
    assert len(ledgers) == 1


@pytest.mark.asyncio
async def test_direct_bypasses_rejected():
    from gpt_researcher.orchestration.typesafe import TypeSafePolicy
    from gpt_researcher.utils.tools import create_chat_completion_with_tools

    token = active_budget.set(ResearchBudget(5000, ()))
    try:
        with pytest.raises(InvalidBudget):
            await create_chat_completion_with_tools([], [])
        with pytest.raises(InvalidBudget):
            await llm.construct_subtopics("", "", None)
        with pytest.raises(InvalidBudget):
            await MCPResearchSkill(None).conduct_research_with_tools("", [])
        policy = TypeSafePolicy(client=object())
        with pytest.raises(InvalidBudget):
            await policy._ask(object(), {}, {})
    finally:
        active_budget.reset(token)


@pytest.mark.asyncio
async def test_writer_marks_no_source_fallback():
    writer = ReportGenerator.__new__(ReportGenerator)
    writer.researcher = SimpleNamespace(context="", query="fixture", get_research_images=lambda: [])
    assert "could not gather any source material" in await writer.write_report()
    assert writer.researcher.no_source_fallback is True
