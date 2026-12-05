from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from aps.config import ENCODERS, active_encoders
from aps.retrieval.neighbourhood import family_of, profile, query_view

TOP_CAP = 30
TOP10 = 10
MISSING_RANK = 31
DISPUTED_SHARE = 0.7
SHARPENING_GRID = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
EQUAL_ENCODER_WEIGHTS: dict[str, float] = dict.fromkeys(ENCODERS, 1.0)
EQUAL_RANK_COUNT_MIX = 0.5
POOLED_ENCODER_WEIGHTS: dict[str, float] = {
    "titan": 0.5,
    "prism": 0.3,
    "prism2": 0.2,
}
POOLED_RANK_COUNT_MIX = 0.25


def pooled_weight_params() -> dict[str, Any]:
    """Return pooled-bank fusion parameters."""
    out = {
        "mode": "pooled",
        "encoder_weights": dict(POOLED_ENCODER_WEIGHTS),
        "rank_count_mix": float(POOLED_RANK_COUNT_MIX),
    }
    return out


def laplace_smoothed_rate(hits: int, n: int) -> float:
    """Laplace-smoothed hit rate: (hits + 1) / (n + 2)."""
    val = (float(hits) + 1.0) / (float(n) + 2.0)
    return val


def encoder_top1_hits(ctx: Any, space: str) -> tuple[int, int, int, int]:
    """Return leave-one-out (label_hits, family_hits, n, n) for one encoder."""
    if space not in ctx.vectors:
        return 0, 0, 0, 0
    prof = profile(ctx, space, "bank")
    n = int(len(prof.ids))
    if n == 0:
        return 0, 0, 0, 0
    nn = prof.order[:, 0]
    label_hits = int((prof.y[nn] == prof.y).sum())
    fam_hits = 0
    for idx in range(n):
        own = prof.classes[int(prof.y[idx])]
        nbr = prof.classes[int(prof.y[int(nn[idx])])]
        if family_of(ctx, own) == family_of(ctx, nbr):
            fam_hits += 1
    return label_hits, fam_hits, n, n


def compute_trust(ctx: Any) -> dict[str, Any]:
    """Compute per-encoder leave-one-out top-1 label and family accuracy."""
    ids = list(ctx.ids)
    bank_hash = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    encoders: dict[str, dict[str, float | int]] = {}
    for space in active_encoders(getattr(ctx, "cfg", None)):
        if space not in ctx.vectors:
            continue
        lh, fh, n, _ = encoder_top1_hits(ctx, space)
        encoders[space] = {
            "label_top1": round(laplace_smoothed_rate(lh, n), 6),
            "family_top1": round(laplace_smoothed_rate(fh, n), 6),
            "n": int(n),
            "label_hits": int(lh),
            "family_hits": int(fh),
        }
    out = {
        "bank_size": len(ids),
        "bank_hash": bank_hash,
        "encoders": encoders,
        "note": (
            "average bank leave-one-out accuracies; "
            "not evidence about any one query"
        ),
    }
    return out


def trust_for_card(
    trust: dict[str, Any] | None,
    cfg: Any = None,
) -> dict[str, Any]:
    """Format compact trust block for start card and search results."""
    if not trust:
        return {"encoders": {}, "note": "trust not computed"}
    act = set(active_encoders(cfg))
    out: dict[str, dict[str, Any]] = {}
    for space, row in (trust.get("encoders") or {}).items():
        if space not in act:
            continue
        out[space] = {
            "label_top1": row["label_top1"],
            "family_top1": row["family_top1"],
        }
    note = trust.get("note") or (
        "average bank leave-one-out accuracies; "
        "not evidence about any one query"
    )
    res = {
        "encoders": out,
        "bank_size": trust.get("bank_size"),
        "note": note,
    }
    return res


def write_trust_json(path: Path | str, trust: dict[str, Any]) -> Path:
    """Write trust metrics to a run directory, refusing data paths."""
    target = Path(path)
    resolved = target.resolve()
    for idx, part in enumerate(resolved.parts):
        if part == "data" and idx + 1 < len(resolved.parts):
            raise ValueError(f"refuse writing trust under data/: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(trust, indent=2, sort_keys=True) + "\n"
    target.write_text(text, encoding="utf-8")
    return target


def load_or_compute_trust(
    ctx: Any,
    run_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Return trust from cache, run_dir/trust.json, or compute it."""
    cache = getattr(ctx, "cache", None)
    if isinstance(cache, dict) and isinstance(cache.get("trust"), dict):
        return cache["trust"]
    if run_dir is not None:
        p = Path(run_dir) / "trust.json"
        if p.is_file():
            trust = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(cache, dict):
                cache["trust"] = trust
            return trust
    trust = compute_trust(ctx)
    if isinstance(cache, dict):
        cache["trust"] = trust
    if run_dir is not None:
        write_trust_json(Path(run_dir) / "trust.json", trust)
    return trust


def _active_spaces(ctx: Any) -> tuple[str, ...]:
    """Encoders that have vectors in this context."""
    vectors = getattr(ctx, "vectors", {}) or {}
    act = active_encoders(getattr(ctx, "cfg", None))
    spaces = tuple(s for s in act if s in vectors)
    return spaces


def _filter_weight_params(
    params: dict[str, Any],
    spaces: Iterable[str],
) -> dict[str, Any]:
    """Fusion weights limited to the active encoders."""
    sp_tuple = tuple(spaces)
    raw = params.get("encoder_weights") or {}
    w = {s: float(raw.get(s, 0.0)) for s in sp_tuple}
    tot = sum(w.values())
    if tot <= 0 and sp_tuple:
        w = {s: 1.0 / len(sp_tuple) for s in sp_tuple}
    elif tot > 0:
        w = {s: v / tot for s, v in w.items()}
    out = dict(params)
    out["encoder_weights"] = w
    return out


def _encoder_orders(
    ctx: Any,
    anchor: str = "query",
    top: int = TOP_CAP,
) -> dict[str, list[str]]:
    """Each encoder's top bank ids around an anchor."""
    out: dict[str, list[str]] = {}
    for space in _active_spaces(ctx):
        prof = profile(ctx, space, "bank")
        qv = query_view(ctx, prof, anchor)
        n = min(int(top), int(qv.n_valid))
        out[space] = [prof.ids[int(i)] for i in qv.order[:n]]
    return out


def label_features(
    orders: dict[str, list[str]],
    labels: dict[str, str],
    *,
    top_cap: int = TOP_CAP,
    top10: int = TOP10,
) -> dict[str, dict[str, dict[str, float | int | None]]]:
    """Compute per-label per-encoder best rank and top-10 count."""
    feats: dict[str, dict[str, dict[str, float | int | None]]] = {}
    for space, order in orders.items():
        for rank0, sid in enumerate(order[:top_cap]):
            lab = labels.get(sid)
            if not lab:
                continue
            slot = feats.setdefault(lab, {}).setdefault(
                space,
                {"best_rank": None, "count_k10": 0},
            )
            rank = rank0 + 1
            if slot["best_rank"] is None:
                slot["best_rank"] = rank
            if rank0 < top10:
                slot["count_k10"] = int(slot["count_k10"]) + 1
    return feats


def _encoder_evidence(
    best_rank: int | None,
    count_k10: int,
    *,
    rank_count_mix: float = EQUAL_RANK_COUNT_MIX,
) -> float:
    """One encoder's support for a label, from best rank and k10 count."""
    if best_rank is None:
        return 0.0
    mix = float(rank_count_mix)
    val = mix * (1.0 / float(best_rank)) + (1.0 - mix) * (
        float(count_k10) / float(TOP10)
    )
    return val


def _normalized_weights(
    encoder_weights: Mapping[str, float] | None,
    spaces: tuple[str, ...],
) -> dict[str, float]:
    """Weight per encoder, 1.0 each when none are given."""
    if not encoder_weights:
        return dict.fromkeys(spaces, 1.0)
    out = {s: float(encoder_weights.get(s, 0.0)) for s in spaces}
    return out


@dataclass(frozen=True)
class FusionResult:
    """Fused family and label shares across active slide encoders."""

    label_shares: dict[str, float]
    family_shares: dict[str, float]
    label_raw: dict[str, float]
    family_raw: dict[str, float]
    label_encoders: dict[str, list[str]]
    family_encoders: dict[str, list[str]]
    encoder_top1_families: dict[str, str]
    disputed: bool
    sharpening: float
    encoder_weights: dict[str, float] = None
    rank_count_mix: float = EQUAL_RANK_COUNT_MIX
    label_feats: dict[str, dict[str, dict[str, Any]]] | None = None

    def __post_init__(self) -> None:
        if self.encoder_weights is None:
            object.__setattr__(
                self, "encoder_weights", dict(EQUAL_ENCODER_WEIGHTS)
            )

    def family_rows(
        self,
        fam_of: Callable[[str], str] | None = None,
    ) -> list[dict[str, Any]]:
        """Format family share rows sorted by share descending."""
        rows: list[dict[str, Any]] = []
        items = sorted(
            self.family_shares.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )
        for fam, share in items:
            row: dict[str, Any] = {
                "family": fam,
                "share": round(share, 6),
                "encoders": list(self.family_encoders.get(fam, [])),
                "disputed": bool(self.disputed),
            }
            if fam_of is not None:
                lab_items = sorted(
                    self.label_shares.items(),
                    key=lambda kv: (-kv[1], kv[0]),
                )
                members = [lab for lab, _ in lab_items if fam_of(lab) == fam]
                if members:
                    row["member_labels"] = members
            rows.append(row)
        return rows

    def label_rows(
        self,
        fam_of: Callable[[str], str] | None = None,
    ) -> list[dict[str, Any]]:
        """Format per-label share rows with per-encoder rank and count."""
        seen = {
            space
            for feats in (self.label_feats or {}).values()
            for space in feats
        }
        spaces = tuple(s for s in ENCODERS if s in seen) or ENCODERS
        rows: list[dict[str, Any]] = []
        items = sorted(
            self.label_shares.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )
        for lab, share in items:
            feats = (self.label_feats or {}).get(lab) or {}
            per_encoder = {
                space: {
                    "best_rank": (feats.get(space) or {}).get("best_rank"),
                    "count_k10": int(
                        (feats.get(space) or {}).get("count_k10") or 0
                    ),
                }
                for space in spaces
            }
            rows.append(
                {
                    "label": lab,
                    "family": fam_of(lab) if fam_of else "",
                    "share": round(share, 6),
                    "encoders": list(self.label_encoders.get(lab, [])),
                    "per_encoder": per_encoder,
                }
            )
        return rows


def label_posterior(
    feats: dict[str, dict[str, dict[str, float | int | None]]],
    fam_of: Callable[[str], str],
    *,
    sharpening: float = 1.0,
    spaces: Iterable[str] = ENCODERS,
    encoder_weights: Mapping[str, float] | None = None,
    rank_count_mix: float = EQUAL_RANK_COUNT_MIX,
) -> FusionResult:
    """Compute hierarchical family and label shares from encoder features."""
    sp_tuple = tuple(spaces)
    weights = _normalized_weights(encoder_weights, sp_tuple)
    mix = float(rank_count_mix)
    lab_score: dict[str, float] = {}
    label_encoders: dict[str, list[str]] = {}
    for lab, per in feats.items():
        holders: list[str] = []
        sc = 0.0
        for space in sp_tuple:
            slot = per.get(space) or {}
            br = slot.get("best_rank")
            ck = int(slot.get("count_k10") or 0)
            ev = _encoder_evidence(
                br if isinstance(br, int) else None,
                ck,
                rank_count_mix=mix,
            )
            if ev > 0 or br is not None:
                holders.append(space)
            sc += float(weights.get(space, 0.0)) * ev
        lab_score[lab] = sc
        label_encoders[lab] = holders
    fam_score: dict[str, float] = {}
    family_encoders: dict[str, set[str]] = defaultdict(set)
    for space in sp_tuple:
        best_inv: dict[str, float] = {}
        count10: dict[str, float] = {}
        for lab, per in feats.items():
            slot = per.get(space) or {}
            br = slot.get("best_rank")
            if br is None:
                continue
            fam = fam_of(lab)
            inv = 1.0 / float(br)
            best_inv[fam] = max(best_inv.get(fam, 0.0), inv)
            ck_val = float(slot.get("count_k10") or 0) / float(TOP10)
            count10[fam] = count10.get(fam, 0.0) + ck_val
            family_encoders[fam].add(space)
        w = float(weights.get(space, 0.0))
        for fam in set(best_inv) | set(count10):
            term = mix * best_inv.get(fam, 0.0) + (1.0 - mix) * count10.get(
                fam, 0.0
            )
            fam_score[fam] = fam_score.get(fam, 0.0) + w * term
    alpha = float(sharpening)
    pf_raw = {f: (max(v, 0.0) ** alpha) for f, v in fam_score.items()}
    t_f = sum(pf_raw.values()) + 1e-12
    family_shares = {f: v / t_f for f, v in pf_raw.items()}
    by_fam: dict[str, list[str]] = defaultdict(list)
    for lab in lab_score:
        by_fam[fam_of(lab)].append(lab)
    label_shares: dict[str, float] = {}
    for fam, labs in by_fam.items():
        tot = sum(max(lab_score[c], 0.0) ** alpha for c in labs) + 1e-12
        for c in labs:
            num = max(lab_score[c], 0.0) ** alpha
            label_shares[c] = family_shares.get(fam, 0.0) * num / tot
    top1: dict[str, str] = {}
    for space in sp_tuple:
        best_lab: str | None = None
        best_r = 10**9
        for lab, per in feats.items():
            br = (per.get(space) or {}).get("best_rank")
            if isinstance(br, int) and br < best_r:
                best_lab = lab
                best_r = br
        if best_lab is not None and best_r == 1:
            top1[space] = fam_of(best_lab)
    lead_share = max(family_shares.values()) if family_shares else 0.0
    disputed = (len(set(top1.values())) > 1) or (lead_share < DISPUTED_SHARE)
    res = FusionResult(
        label_shares=label_shares,
        family_shares=family_shares,
        label_raw=lab_score,
        family_raw=fam_score,
        label_encoders=label_encoders,
        family_encoders={f: sorted(v) for f, v in family_encoders.items()},
        encoder_top1_families=top1,
        disputed=bool(disputed),
        sharpening=alpha,
        encoder_weights={s: float(weights.get(s, 0.0)) for s in ENCODERS},
        rank_count_mix=mix,
        label_feats=feats,
    )
    return res


def fused_case_ranking(
    orders: dict[str, list[str]],
    labels: dict[str, str],
    label_shares: dict[str, float],
    *,
    top_cap: int = TOP_CAP,
    within_label: str = "mean_rank",
) -> list[str]:
    """Order candidate bank cases by label share then within-label rank."""
    candidates: set[str] = set()
    ranks: dict[str, dict[str, int]] = defaultdict(dict)
    rrf: dict[str, float] = defaultdict(float)
    for space, order in orders.items():
        for idx, sid in enumerate(order[:top_cap]):
            candidates.add(sid)
            ranks[sid][space] = idx + 1
            rrf[sid] += 1.0 / (60 + idx + 1)

    def mean_rank(sid: str) -> float:
        vals = [float(ranks[sid].get(sp, MISSING_RANK)) for sp in orders]
        return sum(vals) / max(len(vals), 1)

    def key(sid: str) -> tuple[float, float, str]:
        lab = labels.get(sid, "")
        share = float(label_shares.get(lab, 0.0))
        if within_label == "rrf":
            return (-share, -rrf[sid], sid)
        return (-share, mean_rank(sid), sid)

    ordered = sorted(candidates, key=key)
    return ordered


def _bank_leave_one_out_features(
    ctx: Any,
) -> tuple[list[dict], list[str], list[str]]:
    """Label features of each bank case against the rest of the bank."""
    spaces = list(_active_spaces(ctx))
    if not spaces:
        return [], [], spaces
    profs = {s: profile(ctx, s, "bank") for s in spaces}
    n = len(ctx.ids)
    case_feats: list[dict] = []
    truths: list[str] = []
    for idx in range(n):
        orders: dict[str, list[str]] = {}
        for space, prof in profs.items():
            nv = int(prof.n_valid[idx])
            lim = min(TOP_CAP, nv)
            top = [prof.ids[int(j)] for j in prof.order[idx, :lim]]
            orders[space] = top
        case_feats.append(label_features(orders, ctx.labels))
        truths.append(ctx.labels[ctx.ids[idx]])
    return case_feats, truths, spaces


def choose_sharpening(ctx: Any) -> float:
    """Select sharpening exponent by leave-one-out log loss."""
    case_feats, truths, spaces = _bank_leave_one_out_features(ctx)
    if not case_feats:
        return 1.0

    def fam_fn(lab: str) -> str:
        return family_of(ctx, lab)

    def logloss(alpha: float) -> float:
        total = 0.0
        for feats, truth in zip(case_feats, truths):
            fr = label_posterior(feats, fam_fn, sharpening=alpha, spaces=spaces)
            prob = max(fr.label_shares.get(truth, 0.0), 1e-6)
            total += -math.log(prob)
        return total

    best = min(SHARPENING_GRID, key=logloss)
    return best


def _cached_sharpening(ctx: Any) -> float:
    """Sharpening from the cache, computed and cached if missing."""
    cache = getattr(ctx, "cache", None)
    if isinstance(cache, dict) and "fusion_sharpening" in cache:
        return float(cache["fusion_sharpening"])
    alpha = choose_sharpening(ctx)
    if isinstance(cache, dict):
        cache["fusion_sharpening"] = alpha
    return alpha


def _cached_weight_params(ctx: Any) -> dict[str, Any]:
    """Fusion weights from the cache, pooled ones if missing."""
    cache = getattr(ctx, "cache", None)
    if isinstance(cache, dict) and isinstance(
        cache.get("fusion_weight_params"), dict
    ):
        return cache["fusion_weight_params"]
    if isinstance(cache, dict) and isinstance(cache.get("trust"), dict):
        block = cache["trust"].get("fusion_weights")
        if (
            isinstance(block, dict)
            and "encoder_weights" in block
            and "rank_count_mix" in block
        ):
            params = {
                "mode": block.get("mode") or "pooled",
                "encoder_weights": dict(block["encoder_weights"]),
                "rank_count_mix": float(block["rank_count_mix"]),
            }
            cache["fusion_weight_params"] = params
            return params
    params = pooled_weight_params()
    if isinstance(cache, dict):
        cache["fusion_weight_params"] = params
    return params


def fuse_anchor(
    ctx: Any,
    anchor: str = "query",
    *,
    sharpening: float | None = None,
    within_label: str = "mean_rank",
    encoder_weights: Mapping[str, float] | None = None,
    rank_count_mix: float | None = None,
) -> tuple[FusionResult, list[str], dict[str, list[str]]]:
    """Compute FusionResult, fused case ranking, and per-encoder orders."""
    orders = _encoder_orders(ctx, anchor, TOP_CAP)
    spaces = tuple(orders.keys()) or _active_spaces(ctx)
    feats = label_features(orders, ctx.labels)
    alpha = float(
        sharpening if sharpening is not None else _cached_sharpening(ctx)
    )
    params = _filter_weight_params(_cached_weight_params(ctx), spaces)
    w = (
        encoder_weights
        if encoder_weights is not None
        else params["encoder_weights"]
    )
    mix = float(
        rank_count_mix
        if rank_count_mix is not None
        else params["rank_count_mix"]
    )

    def fam_fn(lab: str) -> str:
        return family_of(ctx, lab)

    fr = label_posterior(
        feats,
        fam_fn,
        sharpening=alpha,
        encoder_weights=w,
        rank_count_mix=mix,
        spaces=spaces,
    )
    ranking = fused_case_ranking(
        orders,
        ctx.labels,
        fr.label_shares,
        within_label=within_label,
    )
    return fr, ranking, orders


def fused_rows_page(
    ctx: Any,
    ranking: list[str],
    fr: FusionResult,
    orders: dict[str, list[str]],
    *,
    k: int = 10,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Format a page of fused ranking rows for search results."""
    page = ranking[offset : offset + k]
    spaces = tuple(orders.keys()) or _active_spaces(ctx)
    enc_rank = {
        space: {sid: idx + 1 for idx, sid in enumerate(order)}
        for space, order in orders.items()
    }
    rows: list[dict[str, Any]] = []
    for sid in page:
        lab = ctx.labels.get(sid, "")
        fam = family_of(ctx, lab) if lab else ""
        ranks = {sp: enc_rank.get(sp, {}).get(sid) for sp in spaces}
        holders = [
            sp for sp, rk in ranks.items() if rk is not None and rk <= TOP_CAP
        ]
        lab_feats = (fr.label_feats or {}).get(lab) or {}
        label_per_encoder = {
            space: {
                "best_rank": (lab_feats.get(space) or {}).get("best_rank"),
                "count_k10": int(
                    (lab_feats.get(space) or {}).get("count_k10") or 0
                ),
            }
            for space in spaces
        }
        rows.append(
            {
                "slide_id": sid,
                "label": lab,
                "family": fam,
                "label_share": round(float(fr.label_shares.get(lab, 0.0)), 6),
                "encoders": holders,
                "encoder_ranks": ranks,
                "label_per_encoder": label_per_encoder,
            }
        )
    return rows


def ensure_fusion(ctx: Any, anchor: str = "query") -> dict[str, Any]:
    """Compute and cache fusion payload for an anchor."""
    cache = getattr(ctx, "cache", None)
    spaces = _active_spaces(ctx)
    params = _filter_weight_params(_cached_weight_params(ctx), spaces)
    mode = params.get("mode", "pooled")
    key = (
        "fusion",
        anchor,
        mode,
        round(float(params.get("rank_count_mix", 0.5)), 4),
        spaces,
    )
    if isinstance(cache, dict) and key in cache:
        return cache[key]
    within = "mean_rank"
    if isinstance(cache, dict) and cache.get("fusion_within_label"):
        within = str(cache["fusion_within_label"])
    fr, ranking, orders = fuse_anchor(ctx, anchor, within_label=within)
    payload = {
        "result": fr,
        "ranking": ranking,
        "orders": orders,
        "within_label": within,
        "fusion_weights": params,
    }
    if isinstance(cache, dict):
        cache[key] = payload
    return payload
