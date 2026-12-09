"""Per-report admission ledger for the supported text chat deployment."""
import asyncio
import re
from uuid import uuid4
from contextvars import ContextVar

active_budget = ContextVar("research_budget", default=None)


class NoBudget(Exception):
    """This operation cannot fit."""


class InvalidBudget(NoBudget):
    """The accounting contract was violated."""


MINIMUM = {
    "deep_research_plan": 128, "deep_search_query_gen": 128,
    "agent_selection": 128, "subquery_generation": 128,
    "deep_process_results": 128, "orchestrator": 96,
}
PLANNING_COMPLETION_TARGET = 600


def reject_bypass():
    if active_budget.get() is not None:
        active_budget.get().invalid = True
        raise InvalidBudget("Unsupported request in strict research")


def input_bound(messages):
    # A byte per possible text token, plus allowance for chat framing.
    # Deployment-side serialization is not independently guaranteed.
    margin = 64 + 16 * len(messages)
    return sum(len(m["content"].encode("utf-8")) for m in messages) + margin, margin


def evidence_view(prompt, evidence, chunks):
    if not evidence:
        return None
    prefix, found, suffix = prompt.rpartition(evidence)
    return (prefix, chunks, suffix) if found else None


def document_chunks(text):
    return re.split(r"(?=\n(?:Source:|Title:|URL:|Document ))", text)


def result_chunks(results):
    return ["["] + [(", " if i else "") + repr(result) for i, result in enumerate(results)] + ["]"]


class ResearchBudget:
    def __init__(self, total, excluded):
        self.total = total
        self.excluded = excluded
        self.committed = self.pending = self.uncertain = 0
        self.actual = self.high_water = self.denied = 0
        self.invalid = False
        self.changed = asyncio.Event()
        self.attempts = []
        self.checkpoints = []
        self.run_id = uuid4().hex

    async def reserve(self, messages, limit, tag, model, provider, evidence=None, *, planning_retry=None):
        if (tag not in MINIMUM or provider != "openai"
                or model != "gpt-6.1-sol-1gtjfzlv8i"
                or any(set(m) != {"role", "content"} or not isinstance(m["content"], str)
                       for m in messages)):
            self.invalid = True
            raise InvalidBudget("Unsupported strict research request")
        while True:
            if self.invalid:
                raise InvalidBudget("Research accounting invalid")
            free = self.total - self.committed - self.pending
            fitted = messages
            bound, margin = input_bound(fitted)
            kept = None
            minimum = MINIMUM[tag]
            target = minimum
            output_limit = limit
            if tag == "deep_research_plan":
                if planning_retry is None:
                    output_limit = min(limit or PLANNING_COMPLETION_TARGET, PLANNING_COMPLETION_TARGET)
                    target = output_limit
                else:
                    minimum = target = planning_retry["granted"] + 1
                    if evidence is None:
                        raise NoBudget(tag)
            if evidence is not None and (bound + 5 * target > free or planning_retry is not None):
                prefix, chunks, suffix = evidence
                fitted = [*messages[:-1], {**messages[-1], "content": prefix + suffix}]
                bound, margin = input_bound(fitted)
                target = max(minimum, min(target, (free - bound) // 5))
                kept = 0
                selected = []
                for chunk in chunks:
                    size = len(chunk.encode("utf-8"))
                    if bound + size + 5 * target > free or (
                        planning_retry is not None and bound + size >= planning_retry["input_bound"]
                    ):
                        if tag == "deep_process_results":
                            room = free - bound - 5 * MINIMUM[tag]
                            header, newline, body = chunk.lstrip("\n").partition("\n")
                            if newline and header.startswith(("Source:", "URL:")):
                                prefix_bytes = ("\n" + header + "\n").encode("utf-8")
                                if len(prefix_bytes) < room:
                                    partial = body.encode("utf-8")[:room-len(prefix_bytes)].decode("utf-8", "ignore")
                                    if partial:
                                        excerpt = prefix_bytes.decode("utf-8") + partial
                                        selected.append(excerpt)
                                        bound += len(excerpt.encode("utf-8"))
                                        kept += 1
                        break
                    selected.append(chunk)
                    bound += size
                    kept += 1
                fitted[-1]["content"] = prefix + "".join(selected) + suffix
            cap = min(output_limit if output_limit is not None else free, (free - bound) // 5)
            if cap >= minimum and (planning_retry is None or bound < planning_retry["input_bound"]):
                reserved = bound + 5 * cap
                self.pending += reserved
                self.high_water = max(self.high_water, self.pending)
                row = dict(run_id=self.run_id, stage=tag, model=model, provider=provider, input_bound=bound,
                           margin=margin, requested=limit, granted=cap, reserved=reserved,
                           evidence_total=len(evidence[1]) if evidence else None,
                           evidence_kept=(len(evidence[1]) if kept is None else kept) if evidence else None,
                           evidence_bytes_removed=input_bound(messages)[0] - bound)
                if tag == "deep_research_plan":
                    row["planning_target"] = PLANNING_COMPLETION_TARGET
                    row["planning_empty_retry"] = planning_retry is not None
                self.attempts.append(row)
                return fitted, row
            if not self.pending:
                self.denied += 1
                raise NoBudget(tag)
            await self.changed.wait()

    def settle(self, row, usage, reason):
        reserved = row["reserved"]
        self.pending -= reserved
        if reason == "pre_dispatch":
            charge = 0
        elif (usage and all(type(usage.get(k)) is int and usage[k] >= 0
                            for k in ("input_tokens", "output_tokens"))):
            i, o = usage["input_tokens"], usage["output_tokens"]
            charge = i + 5 * o
            self.actual += charge
            row.update(input_tokens=i, output_tokens=o, input_error=i-row["input_bound"],
                       usage_status="confirmed")
            if i > row["input_bound"] or o > row["granted"]:
                self.invalid = True
                row["bound_violation"] = True
                charge = reserved
        else:
            charge = reserved
            self.uncertain += charge
            row.update(uncertainty=reason, usage_status="missing_usage")
        self.committed += charge
        row.update(outcome=reason, reconciliation_delta=reserved-charge)
        self.changed.set()
        self.changed = asyncio.Event()

    def snapshot(self):
        assert not self.pending
        stages = {}
        for row in self.attempts:
            stage = stages.setdefault(row["stage"], dict(attempts=0, input_tokens=0, output_tokens=0))
            stage["attempts"] += 1
            for field in ("input_tokens", "output_tokens"):
                stage[field] += row.get(field, 0)
        return dict(guarantee_scope="local_conservative_envelope", valid=not self.invalid,
                    input_method="UTF-8 content bytes + 64 + 16 per message",
                    confirmed_spend=self.actual, conservative_spend=self.committed,
                    uncertain_spend=self.uncertain, remaining=self.total-self.committed,
                    utilization_pct=100*self.committed/self.total, actual_overshoot=max(0, self.actual-self.total),
                    conservative_overshoot=max(0, self.committed-self.total),
                    reservation_high_water=self.high_water, denied=self.denied,
                    agent_selection_fallbacks=sum(
                        row.get("fallback") == "default_agent" for row in self.attempts
                    ),
                    stages=stages, attempts=self.attempts)
