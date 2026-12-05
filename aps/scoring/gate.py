from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aps.retrieval.bank import Bank, first_list


@dataclass(frozen=True)
class GateDecision:
    """Result of checking K nearest eligible neighbours for label unanimity."""

    gated: bool
    label: str | None
    k: int


def decide(
    bank: Bank,
    qid: str,
    k: int,
    *,
    space: str = "titan",
    rule: str = "distance",
) -> GateDecision:
    """Return gated=True when all K nearest eligible neighbours agree."""
    if k <= 0:
        raise ValueError("k must be positive")
    neighbours = first_list(bank, qid, encoder=space, k=k, rule=rule)
    if len(neighbours) < k:
        return GateDecision(gated=False, label=None, k=k)
    labels = {n.label for n in neighbours if n.label}
    if len(labels) == 1:
        winner = next(iter(labels))
        return GateDecision(gated=True, label=winner, k=k)
    return GateDecision(gated=False, label=None, k=k)


def survey(
    bank: Bank,
    k: int,
    *,
    space: str = "titan",
    rule: str = "distance",
    truth: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run the unanimous-K filter-gate survey across all queries."""
    qids = sorted(
        sid for sid, row in bank.slides.items() if row.get("split") == "query"
    )
    gated = 0
    correct = 0
    for qid in qids:
        res = decide(bank, qid, k, space=space, rule=rule)
        if not res.gated:
            continue
        gated += 1
        if truth is not None and truth.get(qid) == res.label:
            correct += 1
    out: dict[str, Any] = {
        "dataset": bank.cfg.dataset,
        "view": bank.cfg.view,
        "k": k,
        "space": space,
        "rule": rule,
        "gated": gated,
        "total": len(qids),
    }
    if truth is not None:
        out["gated_accuracy"] = (correct / gated) if gated else 0.0
    return out
