from __future__ import annotations

from collections import Counter
from typing import Any, Callable

import numpy as np

from aps.retrieval.fusion import (
    FusionResult,
    ensure_fusion,
    fused_case_ranking,
)
from aps.retrieval.neighbourhood import family_of

DEFAULT_UTILITY_WEIGHTS = np.array(
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
    dtype=float,
)
CANDIDATE_LABELS = 6
CASES_PER_LABEL = 5


def _hit_at_k(k: int, arr: list[str], target: str) -> float:
    """1.0 if target is among the first k items, else 0.0."""
    return float(any(item == target for item in arr[:k]))


def _majority_hit_at_k(k: int, arr: list[str], target: str) -> float:
    """1.0 if the most common of the first k items is target."""
    window = arr[:k]
    if not window:
        return 0.0
    counts = Counter(window)
    best = max(counts.values())
    for item in window:
        if counts[item] == best:
            return float(item == target)
    return 0.0


def fast_metrics(
    labs: list[str],
    fams: list[str],
    y: str,
    fy: str,
) -> np.ndarray:
    """Compute per-list Acc, MVAcc, FamAcc, FamMVAcc, and FamP@5."""
    famp = sum(1 for f in fams[:5] if f == fy) / 5.0
    vec = np.array(
        [
            _hit_at_k(1, labs, y),
            _hit_at_k(3, labs, y),
            _hit_at_k(5, labs, y),
            _majority_hit_at_k(3, labs, y),
            _majority_hit_at_k(5, labs, y),
            _hit_at_k(1, fams, fy),
            _hit_at_k(3, fams, fy),
            _hit_at_k(5, fams, fy),
            _majority_hit_at_k(3, fams, fy),
            _majority_hit_at_k(5, fams, fy),
            famp,
        ],
        dtype=float,
    )
    return vec


def expected_utility(
    slots: list[str],
    lab_of: dict[str, str],
    fam_of: Callable[[str], str],
    label_shares: dict[str, float],
    cand_labels: list[str],
    weights: np.ndarray = DEFAULT_UTILITY_WEIGHTS,
) -> float:
    """Expected differential utility of slots under fused label shares."""
    labs = [lab_of[s] for s in slots]
    fams = [fam_of(c) for c in labs]
    total = 0.0
    for cand in cand_labels:
        share = float(label_shares.get(cand, 0.0))
        util = float(fast_metrics(labs, fams, cand, fam_of(cand)) @ weights)
        total += share * util
    return total


def _collect_candidates(
    ranking: list[str],
    labels: dict[str, str],
    top_labs: list[str],
    per_label: int,
    near_pool: set[str] | None,
) -> list[tuple[str, str]]:
    """Take up to per_label bank cases for each top label, in rank order."""
    cands: list[tuple[str, str]] = []
    for lab in top_labs:
        taken = 0
        for sid in ranking:
            if labels.get(sid) != lab:
                continue
            if near_pool is not None and sid not in near_pool:
                continue
            cands.append((sid, lab))
            taken += 1
            if taken >= per_label:
                break
    return cands


def _greedy_fill(
    chosen: list[str],
    cands: list[tuple[str, str]],
    eval_fn: Callable[[list[str]], float],
    n_slots: int,
) -> list[str]:
    """Add the case that most raises the padded list's utility until full."""
    chosen = list(chosen)
    while len(chosen) < n_slots:
        best: tuple[float, str] | None = None
        for sid, _lab in cands:
            if sid in chosen:
                continue
            cur = chosen + [sid]
            rem = [x for x, _ in cands if x not in cur]
            pad = cur + rem[: n_slots - len(cur)]
            val = eval_fn(pad) if len(pad) == n_slots else -1.0
            if (
                best is None
                or val > best[0] + 1e-12
                or (abs(val - best[0]) <= 1e-12 and sid < best[1])
            ):
                best = (val, sid)
        assert best is not None
        chosen.append(best[1])
    return chosen


def _local_search(
    chosen: list[str],
    cands: list[tuple[str, str]],
    eval_fn: Callable[[list[str]], float],
    n_slots: int,
    start_pos: int,
) -> list[str]:
    """Swap cases into open slots while the list's utility keeps rising."""
    cur = eval_fn(chosen)
    improved = True
    while improved:
        improved = False
        for pos in range(start_pos, n_slots):
            for sid, _lab in cands:
                if sid in chosen:
                    continue
                trial = list(chosen)
                trial[pos] = sid
                val = eval_fn(trial)
                better = val > cur + 1e-9
                tied = abs(val - cur) <= 1e-9 and trial < chosen
                if better or tied:
                    cur = val
                    chosen = trial
                    improved = True
        for a in range(start_pos, n_slots):
            for b in range(a + 1, n_slots):
                trial = list(chosen)
                trial[a], trial[b] = trial[b], trial[a]
                val = eval_fn(trial)
                better = val > cur + 1e-9
                tied = abs(val - cur) <= 1e-9 and trial < chosen
                if better or tied:
                    cur = val
                    chosen = trial
                    improved = True
    return chosen


def build_arranged_list(
    ranking: list[str],
    labels: dict[str, str],
    label_shares: dict[str, float],
    fam_of: Callable[[str], str],
    *,
    n_slots: int = 5,
    ncand_labels: int = CANDIDATE_LABELS,
    per_label: int = CASES_PER_LABEL,
    weights: np.ndarray | None = None,
    near_pool: set[str] | None = None,
) -> list[str]:
    """Select n_slots via greedy init and local search over EU."""
    w = (
        DEFAULT_UTILITY_WEIGHTS
        if weights is None
        else np.asarray(weights, dtype=float)
    )
    top_labs = sorted(
        label_shares,
        key=lambda c: (-label_shares[c], c),
    )[:ncand_labels]
    cands = _collect_candidates(ranking, labels, top_labs, per_label, near_pool)
    if len(cands) < n_slots:
        base = [s for s in ranking if near_pool is None or s in near_pool][
            :n_slots
        ]
        if len(base) < n_slots:
            base = list(ranking[:n_slots])
        return base[:n_slots]
    lab_of = dict(cands)

    def eval_fn(lst: list[str]) -> float:
        return expected_utility(lst, lab_of, fam_of, label_shares, top_labs, w)

    chosen = _greedy_fill([], cands, eval_fn, n_slots)
    out = _local_search(chosen, cands, eval_fn, n_slots, 0)
    return out


def slot_reasons(
    slots: list[str],
    labels: dict[str, str],
    fr: FusionResult,
    fam_of: Callable[[str], str],
) -> dict[str, dict[str, Any]]:
    """Build numeric slot-level reasons for the arranged list."""
    out: dict[str, dict[str, Any]] = {}
    lead_fam = None
    if fr.family_shares:
        lead_fam = max(
            fr.family_shares,
            key=lambda f: (fr.family_shares[f], f),
        )
    for idx, sid in enumerate(slots, start=1):
        lab = labels.get(sid, "")
        fam = fam_of(lab) if lab else ""
        share = float(fr.label_shares.get(lab, 0.0))
        fshare = float(fr.family_shares.get(fam, 0.0))
        if idx == 1:
            role = "lead"
        elif lead_fam and fam != lead_fam:
            role = "hedge"
        else:
            role = "support"
        out[sid] = {
            "text": (
                f"slot {idx} ({role}): label_share={share:.4f} family={fam} "
                f"family_share={fshare:.4f}"
            ),
            "evidence": ["arranged"],
            "role": role,
            "label_share": round(share, 6),
            "family_share": round(fshare, 6),
        }
    return out


def reassign_label_shares_by_rank(
    label_shares: dict[str, float],
    ordered_labels: list[str],
) -> dict[str, float]:
    """Reassign fused shares to match ordered_labels rank order."""
    listed = [lab for lab in ordered_labels if lab in label_shares]
    if not listed:
        tot = sum(label_shares.values()) + 1e-12
        return {k: float(v) / tot for k, v in label_shares.items()}
    ranked_vals = sorted(
        (float(label_shares[lab]) for lab in listed),
        reverse=True,
    )
    out = {k: float(v) for k, v in label_shares.items()}
    for lab, share in zip(listed, ranked_vals):
        out[lab] = share
    tot = sum(out.values()) + 1e-12
    normed = {k: v / tot for k, v in out.items()}
    return normed


def arrange(
    ctx: Any,
    *,
    near_pool: set[str] | None = None,
    within_label: str | None = None,
    label_shares: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build the five-slot arranged list for a query context."""
    payload = ensure_fusion(ctx, "query")
    fr: FusionResult = payload["result"]
    rule = within_label or "rrf"
    shares = label_shares if label_shares is not None else fr.label_shares
    ranking = fused_case_ranking(
        payload["orders"],
        ctx.labels,
        shares,
        within_label=rule,
    )

    def fam_fn(lab: str) -> str:
        return family_of(ctx, lab)

    slots = build_arranged_list(
        ranking,
        ctx.labels,
        shares,
        fam_fn,
        near_pool=near_pool,
    )
    fr_for_reasons = fr
    if label_shares is not None and label_shares is not fr.label_shares:
        fr_for_reasons = FusionResult(
            label_shares=shares,
            family_shares=fr.family_shares,
            label_raw=fr.label_raw,
            family_raw=fr.family_raw,
            label_encoders=fr.label_encoders,
            family_encoders=fr.family_encoders,
            encoder_top1_families=fr.encoder_top1_families,
            disputed=fr.disputed,
            sharpening=fr.sharpening,
            encoder_weights=dict(fr.encoder_weights or {}),
            rank_count_mix=float(fr.rank_count_mix),
            label_feats=fr.label_feats,
        )
    out = {
        "arranged_list": slots,
        "reasons": slot_reasons(slots, ctx.labels, fr_for_reasons, fam_fn),
        "fused_families": fr.family_rows(fam_fn),
        "disputed": fr.disputed,
        "sharpening": fr.sharpening,
        "within_label": rule,
        "label_shares": shares,
    }
    return out


def build_honour_lead_list(
    ranking: list[str],
    labels: dict[str, str],
    label_shares: dict[str, float],
    fam_of: Callable[[str], str],
    lead_sid: str,
    *,
    near_pool: set[str] | None = None,
    n_slots: int = 5,
    weights: np.ndarray | None = None,
) -> list[str]:
    """Fix slot 1 to lead_sid and optimize slots 2..n_slots."""
    w = (
        DEFAULT_UTILITY_WEIGHTS
        if weights is None
        else np.asarray(weights, dtype=float)
    )
    top_labs = sorted(
        label_shares,
        key=lambda c: (-label_shares[c], c),
    )[:CANDIDATE_LABELS]
    cands = _collect_candidates(
        ranking, labels, top_labs, CASES_PER_LABEL, near_pool
    )
    if lead_sid not in [s for s, _ in cands]:
        cands.append((lead_sid, labels[lead_sid]))
    if len(cands) < n_slots:
        tail = [
            s
            for s in ranking
            if s != lead_sid and (near_pool is None or s in near_pool)
        ]
        return ([lead_sid] + tail)[:n_slots]
    lab_of = dict(cands)

    def eval_fn(lst: list[str]) -> float:
        return expected_utility(lst, lab_of, fam_of, label_shares, top_labs, w)

    chosen = _greedy_fill([lead_sid], cands, eval_fn, n_slots)
    out = _local_search(chosen, cands, eval_fn, n_slots, 1)
    return out


def slots_from_labels(
    ctx: Any,
    label_ranking: list[dict[str, Any]],
    *,
    near_pool: set[str] | None = None,
    n_slots: int = 5,
) -> dict[str, Any]:
    """Compile an ordered label ranking into five confirmed bank cases."""
    ordered = [
        str(row["label"])
        for row in label_ranking
        if isinstance(row, dict) and row.get("label")
    ]
    payload = ensure_fusion(ctx, "query")
    fr: FusionResult = payload["result"]
    new_shares = reassign_label_shares_by_rank(fr.label_shares, ordered)

    def fam_fn(lab: str) -> str:
        return family_of(ctx, lab)

    ranking = fused_case_ranking(
        payload["orders"],
        ctx.labels,
        new_shares,
        within_label="rrf",
    )
    lead_lab = ordered[0] if ordered else None
    lead_sid: str | None = None
    if lead_lab and lead_lab in fr.label_shares:
        lead_sid = next(
            (
                s
                for s in ranking
                if ctx.labels.get(s) == lead_lab
                and (near_pool is None or s in near_pool)
            ),
            None,
        )
        if lead_sid is None:
            lead_sid = next(
                (s for s in ranking if ctx.labels.get(s) == lead_lab),
                None,
            )
    if lead_sid is None or lead_lab is None or lead_lab not in fr.label_shares:
        built = arrange(ctx, near_pool=near_pool, label_shares=new_shares)
        slots = list(built["arranged_list"])[:n_slots]
        disputed = built.get("disputed")
    else:
        slots = build_honour_lead_list(
            ranking,
            ctx.labels,
            new_shares,
            fam_fn,
            lead_sid,
            near_pool=near_pool,
            n_slots=n_slots,
        )
        disputed = fr.disputed
    by_lab = {
        str(row["label"]): row
        for row in label_ranking
        if isinstance(row, dict) and row.get("label")
    }
    reasons: dict[str, dict[str, Any]] = {}
    for idx, sid in enumerate(slots, start=1):
        lab = ctx.labels.get(sid, "")
        src = by_lab.get(lab) or {}
        text = str(src.get("reason") or "").strip() or (
            f"slot {idx}: label={lab} from agent label_ranking"
        )
        evidence = list(src.get("evidence") or ["E0"])
        if not evidence:
            evidence = ["E0"]
        reasons[sid] = {
            "text": text[:400],
            "evidence": evidence,
            "label": lab,
            "family": family_of(ctx, lab) if lab else "",
            "from_label_ranking": True,
        }
    out = {
        "arranged_list": slots,
        "reasons": reasons,
        "label_shares": new_shares,
        "label_ranking": label_ranking,
        "disputed": disputed,
        "engine": "label_ranking",
        "honour_lead": lead_sid is not None,
    }
    return out
