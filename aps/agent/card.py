from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from aps.agent.layout import arrange
from aps.config import Config, active_encoders, paths
from aps.retrieval.bank import (
    bare_label,
    display_name,
    first_list,
    format_label,
    load_family_map,
    open_bank,
)
from aps.retrieval.fusion import (
    ensure_fusion,
    load_or_compute_trust,
    trust_for_card,
)
from aps.retrieval.neighbourhood import (
    K_GRID,
    K_TOP,
    NeighbourhoodError,
    annotate_row,
    annotate_rows,
    disagreement_pattern,
    family_of,
    inspect_query,
    near_pool_ids,
    query_neighbours,
    space_query_ranks,
    supported_labels,
    vet_cases,
)

PAYLOAD_CAP = 12000
START_CARD_CAP = 4000
SEARCH_CAP_K10 = 3500
SEARCH_CAP_K20 = 5500
VET_CAP = 1500
RAG_CAP = 2500
EXPERT_OPINION_CAP = 1500
EXPERIENCE_CAP = 1500
FINISH_REFUSAL_CAP = 400
REPLY_RESERVE = 6000


def _round_floats(x: Any) -> Any:
    """Round every float in a nested structure to 6 decimals."""
    if isinstance(x, float):
        return round(x, 6)
    if isinstance(x, dict):
        return {k: _round_floats(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round_floats(v) for v in x]
    return x


def canonical(obj: Any) -> str:
    """Serialize obj as sorted compact UTF-8 JSON with 6-decimal floats."""
    text = json.dumps(
        _round_floats(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return text


def card_hash(tool: str, args: Any, result: Any, error: Any) -> str:
    """Compute canonical sha256 hash for an evidence card."""
    payload = {"tool": tool, "args": args, "result": result, "error": error}
    digest = hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()
    return digest


def _json_length(result: Any) -> int:
    """Length of a result as canonical JSON text."""
    return len(canonical(result))


def truncate_result(
    result: dict[str, Any],
    cap: int = PAYLOAD_CAP,
) -> dict[str, Any]:
    """Drop trailing list items so canonical JSON fits within cap chars."""
    if _json_length(result) <= cap:
        return result
    list_keys = ("rows", "passages", "documents", "cases")
    key = next(
        (k for k in list_keys if isinstance(result.get(k), list)),
        None,
    )
    if key is None:
        return {
            "truncated": {"kept": 0, "total": 0, "retained_ids": []},
            "note": "result too large",
        }
    total = len(result[key])
    out = dict(result)
    for kept in range(total - 1, -1, -1):
        out[key] = result[key][:kept]
        retained = (
            [r.get("slide_id") for r in out[key]] if key != "cases" else []
        )
        out["truncated"] = {
            "kept": kept,
            "total": total,
            "retained_ids": retained,
        }
        if _json_length(out) <= cap:
            return out
    return out


def make_card(
    card_id: str,
    tool: str,
    args: Any,
    result: dict[str, Any] | None,
    error: dict[str, Any] | None,
    provenance: dict[str, Any] | None = None,
    cap: int = PAYLOAD_CAP,
) -> dict[str, Any]:
    """Construct a hashed evidence card."""
    trimmed = truncate_result(result, cap) if result is not None else None
    card = {
        "id": card_id,
        "tool": tool,
        "args": args,
        "result": trimmed,
        "error": error,
        "hash": card_hash(tool, args, trimmed, error),
        "provenance": provenance or {},
    }
    return card


def round_numbers(x: Any) -> Any:
    """Recursively round floats to 3 decimal places."""
    if isinstance(x, float):
        return round(x, 3)
    if isinstance(x, dict):
        return {k: round_numbers(v) for k, v in x.items()}
    if isinstance(x, list):
        return [round_numbers(v) for v in x]
    return x


def estimate_tokens(obj: Any) -> int:
    """Conservative token count (UTF-8 JSON bytes // 2 + 1)."""
    raw = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
    tokens = len(raw) // 2 + 1
    return tokens


def fit_to_token_cap(
    result: dict[str, Any],
    cap: int,
    *,
    tool: str,
) -> dict[str, Any]:
    """Trim optional blocks and list tails to fit within token cap."""
    if estimate_tokens(result) <= cap:
        return result
    out = dict(result)
    dropped: dict[str, int] = {}

    def _note() -> dict[str, Any]:
        parts = [f"{k}:{n}" for k, n in sorted(dropped.items())]
        joined = ", ".join(parts) or "none"
        body = {
            "tool": tool,
            "cap_tokens": cap,
            "dropped": parts,
            "note": (
                f"{tool} result truncated to {cap} tokens; dropped: {joined}"
            ),
        }
        prev = out.get("truncated")
        if isinstance(prev, dict):
            return {**prev, **body}
        return body

    def _over() -> bool:
        trial = dict(out)
        trial["truncated"] = _note()
        return estimate_tokens(trial) > cap

    protected: frozenset[str] = frozenset()
    if tool in ("start_card", "start"):
        protected = frozenset(
            {"rows", "arranged_list", "query", "e0_source", "view", "space"}
        )
    elif tool == "search":
        protected = frozenset({"inspect", "rows", "fused_rows", "label_table"})
    drop_whole = frozenset(
        {
            "summary",
            "near_pool_challengers",
            "inspect",
            "label_table",
            "trust",
            "encoder_lists",
            "family_summary",
            "fused_labels",
        }
    )
    trim_order = (
        "summary",
        "near_pool_challengers",
        "label_table",
        "encoder_lists",
        "fused_families",
        "fused_labels",
        "trust",
        "family_summary",
        "fused_rows",
        "inspect",
        "passages",
        "documents",
        "cases",
        "by_label",
    )
    for key in trim_order:
        if key not in out or key in protected:
            continue
        val = out[key]
        if key in drop_whole:
            n = len(val) if isinstance(val, list) else 1
            out.pop(key, None)
            dropped[key] = dropped.get(key, 0) + n
        elif isinstance(val, list) and len(val) > 1:
            keep = max(1, len(val) // 2)
            dropped[key] = dropped.get(key, 0) + (len(val) - keep)
            out[key] = val[:keep]
        if not _over():
            out["truncated"] = _note()
            return out
    for key in ("fused_rows", "passages", "documents", "cases"):
        while isinstance(out.get(key), list) and len(out[key]) > 0 and _over():
            n = len(out[key])
            keep = max(0, n // 2)
            dropped[key] = dropped.get(key, 0) + (n - keep)
            out[key] = out[key][:keep]
    while _over():
        trimmed = False
        for key, val in list(out.items()):
            if key == "truncated" or key in protected:
                continue
            if isinstance(val, (list, dict)):
                out.pop(key, None)
                dropped[key] = dropped.get(key, 0) + 1
                trimmed = True
                break
        if not trimmed:
            break
    out["truncated"] = _note()
    if estimate_tokens(out) > cap:
        stub: dict[str, Any] = {
            "truncated": {
                "tool": tool,
                "cap_tokens": cap,
                "dropped": ["entire_result"],
                "note": (
                    f"{tool} result replaced: could not fit under {cap} tokens"
                ),
            }
        }
        for key in protected:
            if key in result:
                stub[key] = result[key]
        if estimate_tokens(stub) <= cap or not protected:
            return stub
        for key in protected:
            val = stub.get(key)
            if isinstance(val, list) and len(val) > 1:
                stub[key] = val[:1]
        return stub
    return out


def opaque_id(cfg: Config, query_id: str) -> str:
    """Compute opaque query identifier."""
    raw = f"{cfg.seed}:{cfg.dataset}:{query_id}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:8]
    return f"Q{digest}"


def _compact_inspect(full: dict[str, Any]) -> dict[str, Any]:
    """Keep the neighbourhood state and the k=10 vote counts."""
    nb = full.get("neighbourhood") or []
    idx = list(K_GRID).index(K_TOP)
    k10 = nb[idx] if len(nb) > idx else {}
    out = {
        "state": list(full.get("state") or []),
        "state_text": full.get("state_text"),
        "counts": dict(k10.get("counts") or {}),
        "majority": k10.get("majority"),
        "vote_gap": k10.get("vote_gap"),
        "entropy_bits": k10.get("entropy_bits"),
    }
    return out


_BANK_SLIDE_FIELDS = (
    "patient_id", "subtype", "cohort", "slide_layout", "tss_code", "label_fine",
)
_COMPUTED_CARD_KEYS = (
    "inspect", "vet_e0", "trust", "fused_note", "disputed", "arranged_list",
    "fusion_weights", "fused_families", "fused_labels", "challenge_protocol",
    "encoder_disagreement", "e0_source",
)
_BARE_CARD_KEYS = (
    "near_pool_challengers", "near_pool_k", "near_pool_size", "encoder_lists",
    "supported_labels", "knowledge_summary",
)


def _catalog_bank_fields(db: Path, slide_id: str) -> dict[str, Any] | None:
    """Non-empty slide columns and the kb_report text of one catalog slide."""
    if not db.is_file():
        return None
    con = sqlite3.connect(f"file:{db}?immutable=1&mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute(
            "SELECT * FROM slide WHERE slide_id=?", (slide_id,)
        ).fetchone()
        if row is None:
            return None
        d = dict(row)
        out: dict[str, Any] = {}
        for key in _BANK_SLIDE_FIELDS:
            val = d.get(key)
            if key in d and val is not None and str(val).strip():
                out[key] = val
        docs = con.execute(
            "SELECT kind, text FROM document WHERE slide_id=?", (slide_id,)
        ).fetchall()
        for kind, text in docs:
            if kind == "kb_report" and text and str(text).strip():
                out["kb_report"] = text
                break
        return out or None
    finally:
        con.close()


def apply_card_ablation(
    cfg: Config, ctx: Any, result: dict[str, Any]
) -> dict[str, Any]:
    """Strip computed or all derived fields, or add raw bank fields (ablations)."""
    bare = bool(cfg.card_bare)
    if cfg.card_strip_computed or bare:
        for key in _COMPUTED_CARD_KEYS:
            result.pop(key, None)
        rows = list(result.get("rows") or [])
        for row in rows + list(result.get("near_pool_challengers") or []):
            row.pop("loo_purity", None)
            row.pop("borderline", None)
    if bare:
        for key in _BARE_CARD_KEYS:
            result.pop(key, None)
        for row in result.get("rows") or []:
            for field in (
                "prism_rank", "prism2_rank", "loo_purity", "borderline",
                "titan_rank",
            ):
                row.pop(field, None)
    if cfg.card_bank_fields:
        db = paths(cfg).catalog_db
        for row in result.get("rows") or []:
            sid = row.get("slide_id")
            fields = _catalog_bank_fields(db, sid) if sid else None
            if fields:
                row["bank"] = fields
        qid = getattr(ctx, "query_id", None)
        qfields = _catalog_bank_fields(db, qid) if qid else None
        if qfields:
            result["query_bank"] = qfields
    return result


def start_card(ctx: Any, bank: Any = None) -> dict[str, Any]:
    """Build start card E0 for the query in a ToolContext."""
    cfg = ctx.cfg
    if bank is None:
        bank = open_bank(cfg)
    q_vec = ctx.vectors["titan"][1]
    top = first_list(
        bank,
        ctx.query_id,
        encoder="titan",
        k=cfg.start_k,
        rule="distance",
        query_vector=q_vec,
    )
    rows: list[dict[str, Any]] = [
        {
            "slide_id": n.slide_id,
            "rank": n.rank,
            "similarity": n.similarity,
            "distance": n.distance,
            "label": n.label,
        }
        for n in top
    ]
    rows = annotate_rows(ctx, rows)
    result: dict[str, Any] = {
        "query": ctx.opaque_id,
        "view": cfg.view,
        "space": "titan",
        "n_bank": len(ctx.ids),
        "rows": rows,
    }
    pool_k = int(cfg.near_pool_k)
    pool = near_pool_ids(ctx, pool_k)
    act = set(active_encoders(cfg))
    titan = space_query_ranks(ctx, "titan") or {}
    prism = (space_query_ranks(ctx, "prism") or {}) if "prism" in act else {}
    prism2 = (
        (space_query_ranks(ctx, "prism2") or {}) if "prism2" in act else {}
    )
    if pool is not None:
        e0_set = {r["slide_id"] for r in rows}
        challengers: list[dict[str, Any]] = []
        for sid in sorted(pool, key=lambda s: (titan.get(s, 10**9), s)):
            if sid in e0_set:
                continue
            entry = {
                "slide_id": sid,
                "label": ctx.labels.get(sid),
                "titan_rank": titan.get(sid),
            }
            for sp, ranks in (("prism", prism), ("prism2", prism2)):
                if sp in act:
                    entry[f"{sp}_rank"] = ranks.get(sid)
            challengers.append(annotate_row(ctx, entry))
        for row in rows:
            sid = row["slide_id"]
            for sp, ranks in (("prism", prism), ("prism2", prism2)):
                if sp in act:
                    row[f"{sp}_rank"] = ranks.get(sid)
        result["near_pool_k"] = pool_k
        result["near_pool_size"] = len(pool)
        result["near_pool_challengers"] = challengers
    encoder_lists: dict[str, Any] = {}
    for sp in ("prism", "prism2"):
        if sp not in act or sp not in ctx.vectors:
            continue
        try:
            out = query_neighbours(
                ctx,
                {
                    "space": sp,
                    "search": {"anchor": "query", "offset": 0, "limit": 5},
                },
            )
        except NeighbourhoodError:
            continue
        enc_rows = [
            {
                "slide_id": r["slide_id"],
                "rank": r["rank_from_anchor"],
                "similarity": r["similarity"],
                "label": r["label"],
                "titan_rank": titan.get(r["slide_id"]),
                **({"family": r["family"]} if "family" in r else {}),
            }
            for r in out["rows"]
        ]
        counts: dict[str, int] = {}
        for r in enc_rows:
            counts[r["label"]] = counts.get(r["label"], 0) + 1
        encoder_lists[sp] = {"rows": enc_rows, "label_counts": counts}
    if encoder_lists:
        result["encoder_lists"] = encoder_lists
    supported = supported_labels(ctx)
    fmap = load_family_map(cfg)
    supported = [
        {
            **entry,
            "label": format_label(
                entry["label"], display_name(fmap, entry["label"])
            ),
            "family": display_name(fmap, entry["label"]),
        }
        for entry in supported
    ]
    result["supported_labels"] = supported
    trust = load_or_compute_trust(ctx)
    payload = ensure_fusion(ctx, "query")
    fr = payload["result"]

    def fam_fn(lab: str) -> str:
        return family_of(ctx, lab)

    result["fused_families"] = fr.family_rows(fam_fn)
    result["fused_labels"] = fr.label_rows(fam_fn)
    result["trust"] = trust_for_card(trust, cfg)
    result["disputed"] = bool(fr.disputed)
    orders = payload.get("orders") or {}
    if len(orders) == 1:
        result["fused_note"] = (
            "fused_families / fused_labels and trust are the same block "
            f"search returns; single-encoder fusion over {next(iter(orders))} "
            "only (retrievers ablation). trust is average bank accuracy, "
            "not evidence about this query."
        )
    else:
        result["fused_note"] = (
            "fused_families / fused_labels and trust are the same block "
            "search returns; fusion of the three encoders (equal or "
            "bank-chosen weights); each label carries per-encoder best rank "
            "and top-10 count. trust is average bank accuracy, not evidence "
            "about this query."
        )
    if payload.get("fusion_weights"):
        result["fusion_weights"] = payload["fusion_weights"]
    if cfg.layout_engine:
        arranged = arrange(ctx, near_pool=pool)
        result["arranged_list"] = [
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
        result["e0_source"] = "arranged_list"
    else:
        result["e0_source"] = "titan"
    rank1: dict[str, str] = {}
    pairs = (("titan", titan), ("prism", prism), ("prism2", prism2))
    for sp, ranks in pairs:
        if ranks:
            top_sid = sorted(ranks, key=ranks.get)[0]
            rank1[sp] = bare_label(ctx.labels.get(top_sid, ""))
    pattern = disagreement_pattern(rank1)
    if pattern:
        result["encoder_disagreement"] = pattern
    try:
        full_inspect = inspect_query(
            ctx,
            {"anchor": "query", "centering": "bank"},
        )
        result["inspect"] = _compact_inspect(full_inspect)
    except NeighbourhoodError:
        pass
    start_list_ids = [r["slide_id"] for r in rows]
    if start_list_ids:
        try:
            vet_out = vet_cases(ctx, {"ids": start_list_ids, "space": "titan"})
            by_id = {r["slide_id"]: r for r in vet_out.get("rows") or []}
            vet_rows: list[dict[str, Any]] = []
            for row in rows:
                vr = by_id.get(row["slide_id"])
                if vr is None:
                    continue
                borderline = "borderline" in (vr.get("flags") or [])
                row["loo_purity"] = vr.get("loo_purity")
                row["borderline"] = borderline
                vet_rows.append(
                    {
                        "slide_id": row["slide_id"],
                        "loo_purity": vr.get("loo_purity"),
                        "borderline": borderline,
                    }
                )
            result["vet_e0"] = vet_rows
        except NeighbourhoodError:
            pass
    result = apply_card_ablation(cfg, ctx, result)
    result = round_numbers(result)
    result = fit_to_token_cap(result, START_CARD_CAP, tool="start_card")
    card = make_card("E0", "start", {}, result, None)
    return card
