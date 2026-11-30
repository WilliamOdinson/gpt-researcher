"""Evidence fill (GR_FINAL_FILL): off by default, keeps every page the policy
kept, adds the most relevant unkept pages within the existing context budget."""

from types import SimpleNamespace

import pytest

from gpt_researcher.skills import deep_research as dr


def _item(sim, tokens=100):
    return SimpleNamespace(content="x" * (4 * tokens), embedding=None if sim is None else [sim, (1 - sim**2) ** 0.5])


Q = [1.0, 0.0]


def test_off_by_default_and_rejects_typos(monkeypatch):
    monkeypatch.delenv("GR_FINAL_FILL", raising=False)
    assert dr._final_fill_mode() == ""
    monkeypatch.setenv("GR_FINAL_FILL", "off")
    assert dr._final_fill_mode() == ""
    monkeypatch.setenv("GR_FINAL_FILL", "relevance")
    assert dr._final_fill_mode() == "relevance"
    monkeypatch.setenv("GR_FINAL_FILL", "relevence")
    with pytest.raises(ValueError):
        dr._final_fill_mode()


def test_keeps_policy_items_and_adds_by_relevance_within_budget():
    ev = {"low": _item(0.1), "kept": _item(0.0), "high": _item(0.9), "mid": _item(0.5), "none": _item(None)}
    items, stats = dr.fill_unused_evidence({"kept": ev["kept"]}, ev, Q, 300)
    assert items == [ev["kept"], ev["high"], ev["mid"]]
    assert stats["fill_policy_items"] == 1 and stats["fill_added_items"] == 2
    assert stats["fill_policy_tokens_est"] + stats["fill_added_tokens_est"] == 300


def test_skips_a_page_that_does_not_fit_but_tries_smaller_ones():
    ev = {"big": _item(0.9, 500), "small": _item(0.2, 50)}
    items, stats = dr.fill_unused_evidence({}, ev, Q, 100)
    assert items == [ev["small"]] and stats["fill_added_tokens_est"] == 50


def test_policy_over_budget_is_not_trimmed_and_gets_nothing_added():
    ev = {"kept": _item(0.0, 400), "high": _item(0.9, 10)}
    items, stats = dr.fill_unused_evidence({"kept": ev["kept"]}, ev, Q, 300)
    assert items == [ev["kept"]] and stats["fill_added_items"] == 0


def test_uses_the_policys_rewritten_copy_of_a_kept_page():
    original, rewritten = _item(0.5), _item(0.5, 10)
    items, stats = dr.fill_unused_evidence({"a": rewritten}, {"a": original}, Q, 1000)
    assert items == [rewritten] and stats["fill_policy_tokens_est"] == 10


@pytest.mark.parametrize("budget,query", [(None, Q), (0, Q), (100, None)])
def test_missing_budget_or_query_embedding_is_an_error(budget, query):
    with pytest.raises(ValueError):
        dr.fill_unused_evidence({}, {"a": _item(0.5)}, query, budget)
