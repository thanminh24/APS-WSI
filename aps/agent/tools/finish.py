from __future__ import annotations

from typing import Any

from aps.agent.layout import arrange, slots_from_labels
from aps.agent.tools import ToolContext
from aps.agent.tools.specs import ids_finish
from aps.retrieval.bank import bare_label
from aps.retrieval.neighbourhood import near_pool_ids, space_query_ranks


def start_list_ids(ctx: ToolContext, n: int = 5) -> list[str] | None:
    """Return baseline five-case list (arranged_list or TITAN top-n)."""
    cache = getattr(ctx, "cache", None)
    if isinstance(cache, dict) and cache.get("arranged_list"):
        return list(cache["arranged_list"])[:n]
    cfg = getattr(ctx, "cfg", None)
    if getattr(cfg, "layout_engine", False):
        pool_k = int(getattr(cfg, "near_pool_k", 30))
        pool = near_pool_ids(ctx, pool_k)
        arranged = arrange(ctx, near_pool=pool)
        slots = list(arranged["arranged_list"])[:n]
        if isinstance(cache, dict):
            cache["arranged_list"] = list(slots)
            cache["arranged_reasons"] = arranged["reasons"]
            cache["fusion_disputed"] = arranged["disputed"]
        return slots
    ranks = space_query_ranks(ctx, "titan")
    if ranks is None:
        return None
    ordered = sorted(ranks, key=ranks.get)[:n]
    return ordered


def check_validity(
    ctx: ToolContext,
    ranked: list[str],
) -> list[str]:
    """Check core validity constraints (query not listed, bank, near pool)."""
    problems: list[str] = []
    bank_ids = set(ctx.ids)
    query_ids = {ctx.query_id, "query"}
    if getattr(ctx, "opaque_id", None):
        query_ids.add(ctx.opaque_id)
    if any(sid in query_ids for sid in ranked):
        problems.append("query_listed")
    for sid in ranked:
        if sid not in bank_ids:
            problems.append(f"not_a_bank_case:{sid}")
    if len(set(ranked)) != len(ranked):
        problems.append("duplicate_case")
    cfg = getattr(ctx, "cfg", None)
    pool_k = int(getattr(cfg, "near_pool_k", 30) if cfg else 30)
    pool = near_pool_ids(ctx, pool_k)
    if pool is None:
        problems.append("no_titan_ranks")
    else:
        for sid in ranked:
            if sid in bank_ids and sid not in pool:
                problems.append(f"not_in_near_pool:{sid}")
                break
    return problems


def run_ids(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Check a five-id finish (Layout Engine off): query, bank and near pool."""
    cfg = getattr(ctx, "cfg", None)
    pool_k = int(getattr(cfg, "near_pool_k", 30) if cfg else 30)
    start_k = int(getattr(cfg, "start_k", 5) if cfg else 5)
    ranked = list(args["ranked"])
    bank_ids = set(ctx.ids)
    query_ids = {ctx.query_id, "query"}
    if getattr(ctx, "opaque_id", None):
        query_ids.add(ctx.opaque_id)
    problems: list[str] = []
    if any(sid in query_ids for sid in ranked):
        problems.append("query_listed")
    problems.extend(
        f"not_a_bank_case:{sid}" for sid in ranked if sid not in bank_ids
    )
    if all(sid in bank_ids for sid in ranked):
        if start_list_ids(ctx, len(ranked) or start_k) is None:
            problems.append("no_titan_ranks")
        else:
            pool = near_pool_ids(ctx, pool_k) or set()
            problems.extend(
                f"not_in_near_pool:{sid}" for sid in ranked if sid not in pool
            )
    return {
        "ranked": ranked,
        "reasons": args["reasons"],
        "stop_reason": args["stop_reason"],
        "problems": problems,
    }


def run(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Compile label_ranking into five cases and validate core constraints."""
    cfg = getattr(ctx, "cfg", None)
    if ids_finish(cfg):
        return run_ids(ctx, args)
    pool_k = int(getattr(cfg, "near_pool_k", 30) if cfg else 30)
    start_k = int(getattr(cfg, "start_k", 5) if cfg else 5)
    ranking = list(args.get("label_ranking") or [])
    pool = near_pool_ids(ctx, pool_k)
    built = slots_from_labels(ctx, ranking, near_pool=pool, n_slots=start_k)
    ranked = list(built["arranged_list"])
    reasons = dict(built["reasons"])
    cache = getattr(ctx, "cache", None)
    if isinstance(cache, dict):
        cache["label_ranking"] = ranking
        cache["label_ranking_engine"] = {
            "ranked": ranked,
            "reasons": reasons,
            "label_shares": built.get("label_shares"),
        }
    problems = check_validity(ctx, ranked)
    out = {
        "ranked": ranked,
        "reasons": reasons,
        "stop_reason": args["stop_reason"],
        "problems": problems,
        "label_ranking": ranking,
        "engine": "label_ranking",
    }
    return out


def repair(
    ctx: ToolContext,
    proposal: dict[str, Any] | None,
    e0: list[str],
) -> tuple[list[str] | None, list[str]]:
    """Repair a refused finish proposal or fall back to E0."""
    if not e0:
        return None, []
    if not proposal:
        return list(e0), ["fallback_e0"]
    if ids_finish(getattr(ctx, "cfg", None)):
        return _repair_ids(ctx, proposal, e0)
    repairs: list[str] = []
    if proposal.get("label_ranking"):
        bank_labels = set(ctx.labels.values())
        kept_lr = [
            row
            for row in proposal["label_ranking"]
            if bare_label(str(row.get("label") or "")) in bank_labels
        ]
        if len(kept_lr) >= 3:
            res = run(
                ctx,
                {
                    "label_ranking": kept_lr[:5],
                    "stop_reason": str(
                        proposal.get("stop_reason") or "salvage_repair"
                    )[:200],
                },
            )
            if not res["problems"]:
                repairs.append("label_ranking_repaired")
                return list(res["ranked"]), repairs
    ranked_in = list(proposal.get("ranked") or [])
    pool_k = int(getattr(ctx.cfg, "near_pool_k", 30) if ctx.cfg else 30)
    pool = near_pool_ids(ctx, pool_k) or set(e0)
    bank_ids = set(ctx.ids)
    out: list[str] = []
    for sid in ranked_in:
        if sid in bank_ids and sid in pool and sid not in out:
            out.append(sid)
        if len(out) >= len(e0):
            break
    for sid in e0:
        if sid not in out:
            out.append(sid)
        if len(out) >= len(e0):
            break
    if len(out) == len(e0) and not check_validity(ctx, out):
        repairs.append("fill_from_e0")
        return out, repairs
    return list(e0), ["fallback_e0"]


def _repair_ids(
    ctx: ToolContext, proposal: dict[str, Any], e0: list[str]
) -> tuple[list[str] | None, list[str]]:
    """Refill a refused five-id list from E0 and check it again.

    Returns (None, []) when the refilled list is still refused, so the
    caller falls back to E0.
    """
    out: list[str] = []
    for sid in list(proposal.get("ranked") or []) + list(e0):
        if sid and sid not in out:
            out.append(sid)
        if len(out) >= len(e0):
            break
    if len(out) != len(e0):
        return None, []
    src = dict(proposal.get("reasons") or {})
    reasons = {
        sid: (
            {
                "text": str(src[sid].get("text") or "salvage repair"),
                "evidence": list(src[sid].get("evidence") or ["E0"]),
            }
            if isinstance(src.get(sid), dict)
            else {"text": "salvage repair fill from E0", "evidence": ["E0"]}
        )
        for sid in out
    }
    stop = str(proposal.get("stop_reason") or "salvage_repair")[:200]
    res = run_ids(ctx, {"ranked": out, "reasons": reasons, "stop_reason": stop})
    if res["problems"]:
        return None, []
    return out, []
