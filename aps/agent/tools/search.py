from __future__ import annotations

from typing import Any

from aps.agent.card import (
    SEARCH_CAP_K10,
    SEARCH_CAP_K20,
    canonical,
    estimate_tokens,
    fit_to_token_cap,
    round_numbers,
)
from aps.agent.layout import arrange
from aps.agent.tools import ToolContext, ToolError
from aps.config import ENCODERS, active_encoders
from aps.retrieval.bank import bare_label, display_name, load_family_map
from aps.retrieval.fusion import (
    ensure_fusion,
    fused_rows_page,
    load_or_compute_trust,
    trust_for_card,
)
from aps.retrieval.neighbourhood import (
    K_TOP,
    NeighbourhoodError,
    annotate_row,
    annotate_rows,
    family_of,
    inspect_query,
    near_pool_ids,
    profile,
    query_neighbours,
    query_view,
    round4,
    strict_majority,
    vet_cases,
    view_counts,
)

WEIGHT_NOTE = (
    "sum over the three encoders of 1/(60+rank) over each encoder's "
    "top 10 cases with this label"
)
TABLE_NOTE = (
    "Numbers are computed by code from bank embeddings and bank labels; "
    "no query label is used."
)
FUSED_NOTE = (
    "fused_rows / fused_families: TITAN+PRISM+PRISM2 fusion (best-rank and "
    "top-10 count; equal or bank-chosen weights; one bank sharpening). "
    "Candidate only. Each fused_rows row has label_per_encoder. One fused "
    "search is enough; a later per-encoder search is wasted. trust is "
    "bank-average accuracy, not query evidence. rag never counts as a "
    "lead-swap support."
)
SHARE_KS = (3, 5, 10, 20)
SUMMARY_DEPTH = 20


def _search_cap(k: int) -> int:
    """Token cap for a search card with k rows."""
    return SEARCH_CAP_K10 if int(k) <= 10 else SEARCH_CAP_K20


def _compact_search(out: dict[str, Any], k: int) -> dict[str, Any]:
    """Round numbers and keep k fused rows in a search result."""
    compact = round_numbers(dict(out))
    fused = compact.get("fused_rows")
    if isinstance(fused, list) and len(fused) > int(k):
        compact["fused_rows"] = fused[: int(k)]
        prev = compact.get("truncated") or {}
        compact["truncated"] = {
            **prev,
            "fused_rows_dropped": len(fused) - int(k),
            "note": f"fused_rows capped to requested k={k}",
        }
    return compact


def _family_summary(
    ctx: ToolContext,
    labels: list[str],
) -> list[dict[str, Any]]:
    """Count of rows per family, with shares."""
    fmap = load_family_map(ctx.cfg)
    counts: dict[str, int] = {}
    for lab in labels:
        bare = bare_label(str(lab))
        fam = display_name(fmap, bare) or "unknown"
        counts[fam] = counts.get(fam, 0) + 1
    n = len(labels) or 1
    rows = [
        {"family": fam, "count": cnt, "share": round(cnt / n, 4)}
        for fam, cnt in counts.items()
    ]
    rows.sort(key=lambda r: (-r["count"], r["family"]))
    return rows


def _label_table(ctx: ToolContext, anchor: str) -> list[dict[str, Any]]:
    """Per-label rank and count in each encoder around an anchor."""
    act = active_encoders(ctx.cfg)
    spaces = [s for s in ENCODERS if s in ctx.vectors and s in act]
    profs = {s: profile(ctx, s, "bank") for s in spaces}
    views = {s: query_view(ctx, profs[s], anchor) for s in spaces}
    labels: set[str] = set()
    for sp in spaces:
        p = profs[sp]
        v = views[sp]
        for idx in v.order[: min(SUMMARY_DEPTH, v.n_valid)]:
            labels.add(p.classes[int(p.y[idx])])
    maj_k10: dict[str, str | None] = {}
    for sp in spaces:
        maj = strict_majority(view_counts(profs[sp], views[sp], K_TOP))
        maj_k10[sp] = profs[sp].classes[maj] if maj >= 0 else None
    p_t = profs["titan"]
    v_t = views["titan"]
    rows: list[dict[str, Any]] = []
    for lab in labels:
        weight = 0.0
        per_encoder: dict[str, dict[str, int | None]] = {}
        for sp in spaces:
            p = profs[sp]
            v = views[sp]
            top10 = v.order[: min(K_TOP, v.n_valid)]
            count_k10 = 0
            best_rank: int | None = None
            for rank0, idx in enumerate(v.order[: v.n_valid]):
                if p.classes[int(p.y[idx])] != lab:
                    continue
                rank = rank0 + 1
                if best_rank is None:
                    best_rank = rank
                if rank0 < len(top10):
                    count_k10 += 1
                    weight += 1.0 / (60 + rank)
            per_encoder[sp] = {
                "best_rank": best_rank,
                "count_k10": int(count_k10),
            }
        share_at_k: dict[str, float | None] = {}
        for k in SHARE_KS:
            top = v_t.order[: min(k, v_t.n_valid)]
            n = len(top)
            hits = sum(1 for idx in top if p_t.classes[int(p_t.y[idx])] == lab)
            share_at_k[str(k)] = round4((hits / n) if n else 0.0)
        enc_maj_cnt = sum(1 for sp in spaces if maj_k10.get(sp) == lab)
        rows.append(
            {
                "label": lab,
                "weight": round(weight, 5),
                "share_at_k": share_at_k,
                "per_encoder": per_encoder,
                "encoders_majority_k10": enc_maj_cnt,
                "weight_components": WEIGHT_NOTE,
            }
        )
    rows.sort(key=lambda r: (-r["weight"], r["label"]))
    annotated = annotate_rows(ctx, rows)
    return annotated


def _attach_fusion(
    ctx: ToolContext,
    out: dict[str, Any],
    anchor: str,
    k: int,
    offset: int,
) -> None:
    """Add fused shares and a page of fused rows to a result."""
    payload = ensure_fusion(ctx, anchor)
    fr = payload["result"]
    ranking = payload["ranking"]
    orders = payload["orders"]

    def fam_fn(lab: str) -> str:
        return family_of(ctx, lab)

    out["fused_rows"] = fused_rows_page(
        ctx, ranking, fr, orders, k=k, offset=offset
    )
    out["fused_families"] = fr.family_rows(fam_fn)
    out["trust"] = trust_for_card(load_or_compute_trust(ctx), ctx.cfg)
    spaces = tuple(payload.get("orders") or {})
    if len(spaces) == 1:
        out["fused_note"] = (
            "fused_rows / fused_families: single-encoder fusion over "
            f"{spaces[0]} only (retrievers ablation); candidate only. "
            "trust is bank-average accuracy, not query evidence."
        )
    else:
        out["fused_note"] = FUSED_NOTE
    out["disputed"] = bool(fr.disputed)
    if payload.get("fusion_weights"):
        out["fusion_weights"] = payload["fusion_weights"]
    cfg = ctx.cfg
    if (
        getattr(cfg, "layout_engine", False)
        and anchor == "query"
        and k <= 5
        and offset == 0
    ):
        pool = near_pool_ids(ctx, int(cfg.near_pool_k))
        arranged = arrange(ctx, near_pool=pool)
        out["arranged_list"] = [
            {
                "slide_id": sid,
                "label": ctx.labels.get(sid),
                "family": (
                    family_of(ctx, ctx.labels[sid])
                    if sid in ctx.labels
                    else None
                ),
                "reason": (arranged["reasons"].get(sid) or {}).get("text"),
            }
            for sid in arranged["arranged_list"]
        ]
        if isinstance(ctx.cache, dict):
            ctx.cache["arranged_list"] = list(arranged["arranged_list"])
            ctx.cache["arranged_reasons"] = arranged["reasons"]
            ctx.cache["fusion_disputed"] = arranged["disputed"]


def _note_search_route(ctx: ToolContext, space: str) -> None:
    """Count fused and per-encoder searches for the tool log."""
    cache = getattr(ctx, "cache", None)
    if not isinstance(cache, dict):
        return
    route = cache.setdefault(
        "search_route", {"fused": 0, "per_encoder": {}, "wasted": []}
    )
    if space == "fused":
        route["fused"] = int(route.get("fused") or 0) + 1
        return
    counts = route.setdefault("per_encoder", {})
    n = int(counts.get(space) or 0) + 1
    counts[space] = n
    if int(route.get("fused") or 0) >= 1 and n >= 1:
        event = {
            "space": space,
            "n": n,
            "note": (
                "per-encoder search after fused_rows already carries "
                "label_per_encoder"
            ),
        }
        route.setdefault("wasted", []).append(event)
        cache.setdefault("trace_events_pending", []).append(
            {"kind": "search_wasted", **event}
        )


def run(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Retrieve neighbours, inspect state, and attach fused ranking view."""
    anchor = args.get("anchor", "query")
    space = args.get("space", "titan")
    k = int(args.get("k", 10))
    offset = int(args.get("offset", 0))
    label = args.get("label")
    ids = list(args.get("ids") or [])
    retrieve = bool(args.get("retrieve", True))
    _note_search_route(ctx, space)
    fused_main = space == "fused"
    row_space = "titan" if fused_main else space
    try:
        if retrieve and not fused_main:
            search_arg: dict[str, Any] = {
                "anchor": anchor,
                "offset": offset,
                "limit": k,
            }
            if label is not None:
                search_arg["label"] = label
            nb = query_neighbours(
                ctx,
                {"space": row_space, "search": search_arg, "ids": ids},
            )
        elif ids and not fused_main:
            nb = query_neighbours(ctx, {"space": row_space, "ids": ids})
        else:
            nb = query_neighbours(ctx, {"space": row_space, "ids": []})
        insp = inspect_query(ctx, {"anchor": anchor, "centering": "bank"})
    except NeighbourhoodError as exc:
        raise ToolError(exc.code, exc.message) from exc
    label_table = _label_table(ctx, anchor)
    out: dict[str, Any] = {
        "anchor": anchor,
        "space": space,
        "retrieve": retrieve,
        "rows": nb["rows"],
        "metric": nb["metric"],
        "n_bank": nb["n_bank"],
        "inspect": insp,
        "label_table": label_table,
        "table_note": TABLE_NOTE,
        "family_summary": _family_summary(
            ctx, [r.get("label") for r in nb.get("rows") or []]
        ),
    }
    _attach_fusion(ctx, out, anchor, k, offset)
    if fused_main and retrieve:
        rows: list[dict[str, Any]] = []
        for idx, fr in enumerate(out.get("fused_rows") or [], start=1):
            row = {
                "slide_id": fr["slide_id"],
                "rank_from_anchor": offset + idx,
                "query_rank": fr.get("encoder_ranks", {}).get("titan"),
                "similarity": fr.get("label_share"),
                "distance": None,
                "label": fr.get("label"),
            }
            rows.append(annotate_row(ctx, row))
        if label is not None:
            rows = [
                r
                for r in rows
                if r.get("label") == label
                or str(r.get("label", "")).startswith(label)
            ]
        out["rows"] = rows
        out["metric"] = "fused_label_share"
    out = _compact_search(out, k)
    out = fit_to_token_cap(out, _search_cap(k), tool="search")
    if isinstance(ctx.cache, dict):
        log = ctx.cache.setdefault("tool_log", [])
        keys = {kk: (len(canonical(out[kk])) if kk in out else 0) for kk in out}
        top_keys = sorted(keys, key=keys.get, reverse=True)[:5]
        log.append(
            {
                "tool": "search",
                "args": {
                    "anchor": anchor,
                    "space": space,
                    "k": k,
                    "offset": offset,
                    "label": label,
                    "retrieve": retrieve,
                },
                "size": {
                    "chars": len(canonical(out)),
                    "est_tokens": estimate_tokens(out),
                    "rows": len(out.get("rows") or []),
                    "fused_rows": len(out.get("fused_rows") or []),
                    "dominating_keys": top_keys,
                },
            }
        )
    return out


def run_vet(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Run leave-one-out vetting over candidate slide ids."""
    try:
        out = vet_cases(ctx, args)
    except NeighbourhoodError as exc:
        raise ToolError(exc.code, exc.message) from exc
    return out
