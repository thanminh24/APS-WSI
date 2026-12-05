from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass, field
import hashlib
import math
from typing import Any

import numpy as np

from aps.config import ENCODERS, active_encoders
from aps.retrieval.bank import (
    bare_label,
    display_name,
    format_label,
    l2_normalize,
    load_family_map,
)

K_GRID = (5, 10, 20, 50)
K_TOP = 10
CENTERINGS = ("bank", "class_balanced")
OOD_QUANTILE = 0.05
SPLIT_QUANTILE = 0.25
BORDERLINE_QUANTILE = 0.25
HUB_QUANTILE = 0.95
STATES = ("COHERENT", "SPLIT", "ENCODER_CONFLICT", "DRIFT", "OUT_OF_BANK")
STATE_TEXT: dict[str, str] = {
    "COHERENT": "Coherent",
    "SPLIT": "Split",
    "ENCODER_CONFLICT": "Encoder-conflict",
    "DRIFT": "Drift",
    "OUT_OF_BANK": "Out-of-bank",
}
PRIMARY_SPACE = "titan"
MAX_CLASSES_SHOWN = 5
_CACHE: OrderedDict[tuple, Profile] = OrderedDict()
_PROFILE_CACHE_SIZE = 6


class NeighbourhoodError(Exception):
    """Error raised for invalid bank anchor or insufficient bank size."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def round4(x: Any) -> float | None:
    """Round finite numbers to 4 decimal places."""
    if x is None:
        return None
    val = float(x)
    if math.isnan(val) or math.isinf(val):
        return None
    return round(val, 4)


def percentile_of(dist: np.ndarray, x: float) -> float:
    """Share of finite dist entries at or below x, in percent."""
    arr = np.asarray(dist, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0 or x is None or not np.isfinite(x):
        return float("nan")
    pct = round(100.0 * float(np.mean(arr <= x)), 1)
    return pct


def entropy_bits(counts: np.ndarray) -> float:
    """Shannon entropy in bits over a count vector."""
    arr = np.asarray(counts, dtype=np.float64)
    tot = arr.sum()
    if tot <= 0:
        return 0.0
    probs = arr[arr > 0] / tot
    bits = float(-(probs * np.log2(probs)).sum())
    return bits


@dataclass
class Profile:
    """Bank leave-one-out similarity profile for one encoder and centering."""

    space: str
    centering: str
    ids: list[str]
    classes: list[str]
    y: np.ndarray
    patients: np.ndarray
    mu: np.ndarray
    xn: np.ndarray
    idrank: np.ndarray
    S: np.ndarray
    order: np.ndarray
    n_valid: np.ndarray
    _feat: dict = field(default_factory=dict)

    def counts(self, k: int) -> np.ndarray:
        """Per-case class counts in top-k LOO neighbours."""
        key = ("counts", k)
        if key not in self._feat:
            n = len(self.ids)
            n_cls = len(self.classes)
            out = np.zeros((n, n_cls), dtype=np.int64)
            top = self.order[:, :k]
            bound = np.minimum(self.n_valid, k)[:, None]
            valid = np.arange(top.shape[1])[None, :] < bound
            rows = np.repeat(np.arange(n), top.shape[1])
            mask = valid.ravel()
            np.add.at(out, (rows[mask], self.y[top].ravel()[mask]), 1)
            self._feat[key] = out
        return self._feat[key]

    def majority(self, k: int) -> np.ndarray:
        """Strict plurality class index per bank case (-1 on tie)."""
        key = ("maj", k)
        if key not in self._feat:
            cnt = self.counts(k)
            best = cnt.max(axis=1)
            n_best = (cnt == best[:, None]).sum(axis=1)
            maj = cnt.argmax(axis=1)
            maj[(n_best > 1) | (best == 0)] = -1
            self._feat[key] = maj
        return self._feat[key]

    def gap(self, k: int) -> np.ndarray:
        """Normalized vote gap between top two classes in top-k."""
        key = ("gap", k)
        if key not in self._feat:
            cnt = np.sort(self.counts(k), axis=1)[:, ::-1].astype(np.float64)
            tot = np.maximum(cnt.sum(axis=1), 1)
            sec = cnt[:, 1] if cnt.shape[1] > 1 else np.zeros(len(cnt))
            self._feat[key] = (cnt[:, 0] - sec) / tot
        return self._feat[key]

    def top1(self) -> np.ndarray:
        """Nearest-neighbour LOO similarity per bank case."""
        vals = np.take_along_axis(self.S, self.order[:, :1], axis=1)[:, 0]
        return vals

    def purity(self, k: int = K_TOP) -> np.ndarray:
        """Fraction of top-k LOO neighbours sharing the case label."""
        cnt = self.counts(k)
        own = cnt[np.arange(len(self.y)), self.y]
        denom = np.maximum(np.minimum(self.n_valid, k), 1)
        out = own / denom
        return out

    def hub_counts(self, k: int = K_TOP) -> np.ndarray:
        """Number of bank cases listing each case in their top-k."""
        top = self.order[:, :k]
        bound = np.minimum(self.n_valid, k)[:, None]
        valid = np.arange(top.shape[1])[None, :] < bound
        counts = np.bincount(top[valid], minlength=len(self.ids))
        return counts

    def medoids(self) -> dict[int, tuple[int, np.ndarray]]:
        """Class index to (medoid bank index, intra-class distances)."""
        if "medoids" not in self._feat:
            out: dict[int, tuple[int, np.ndarray]] = {}
            for cls_idx in range(len(self.classes)):
                idx = np.flatnonzero(self.y == cls_idx)
                if idx.size == 0:
                    continue
                gram = self.xn[idx] @ self.xn[idx].T
                dist = np.sqrt(np.clip(2.0 - 2.0 * gram, 0.0, None))
                med_local = int(
                    np.lexsort((self.idrank[idx], dist.sum(axis=1)))[0]
                )
                others = np.delete(dist[med_local], med_local)
                out[cls_idx] = (int(idx[med_local]), others)
            self._feat["medoids"] = out
        return self._feat["medoids"]


@dataclass
class QueryView:
    """Similarity and rank order around a query or bank anchor."""

    anchor: str
    sims: np.ndarray
    order: np.ndarray
    n_valid: int
    qn: np.ndarray


def patient_of(ctx: Any, sid: str) -> str:
    """Return patient id for sid, falling back to sid."""
    meta = getattr(ctx, "meta", {}) or {}
    pid = meta.get(sid, {}).get("patient_id")
    return pid or sid


def site_of(ctx: Any, sid: str) -> str | None:
    """Return tissue source site code for sid if present."""
    meta = getattr(ctx, "meta", {}) or {}
    return meta.get(sid, {}).get("site")


def family_of(ctx: Any, label: str) -> str:
    """Return primary-partition display family name for a label."""
    cfg = getattr(ctx, "cfg", None)
    if cfg is None:
        return label
    fmap = load_family_map(cfg)
    disp = display_name(fmap, bare_label(label))
    return disp or label


def annotate_row(ctx: Any, row: dict[str, Any]) -> dict[str, Any]:
    """Attach the display family annotation to a slide row."""
    cfg = getattr(ctx, "cfg", None)
    out = dict(row)
    lab = out.get("label")
    if lab is None or cfg is None:
        return out
    fmap = load_family_map(cfg)
    bare = bare_label(str(lab))
    fam = display_name(fmap, bare)
    out["label"] = format_label(bare, fam)
    if fam is not None:
        out["family"] = fam
    return out


def annotate_rows(
    ctx: Any,
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Annotate a list of rows with display family names."""
    annotated = [annotate_row(ctx, r) for r in rows]
    return annotated


def _sorted_order(sims: np.ndarray, idrank: np.ndarray) -> np.ndarray:
    """Indices by descending similarity; ties broken by id rank."""
    key = -np.round(sims, 9)
    if sims.ndim == 1:
        return np.lexsort((idrank, key))
    bcast = np.broadcast_to(idrank, sims.shape)
    return np.lexsort((bcast, key), axis=-1)


def _bank_key(ctx: Any, space: str, centering: str) -> tuple[str, str, str]:
    """Cache key for a bank's vectors, labels and patients."""
    bank, _ = ctx.vectors[space]
    buf = np.ascontiguousarray(bank, dtype=np.float32).tobytes()
    h = hashlib.sha1(buf)
    lines = "\n".join(
        f"{i}\t{ctx.labels[i]}\t{patient_of(ctx, i)}" for i in ctx.ids
    )
    h.update(lines.encode("utf-8"))
    return (space, centering, h.hexdigest())


def profile(ctx: Any, space: str, centering: str = "bank") -> Profile:
    """Build or fetch cached leave-one-out profile for space and centering."""
    if centering not in CENTERINGS:
        raise ValueError(f"unknown centering {centering!r}")
    key = _bank_key(ctx, space, centering)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    bank, _ = ctx.vectors[space]
    x = np.asarray(bank, dtype=np.float32)
    ids = list(ctx.ids)
    labels = [ctx.labels[i] for i in ids]
    classes = sorted(set(labels))
    y = np.array([classes.index(lab) for lab in labels], dtype=np.int64)
    if centering == "bank":
        mu = x.mean(axis=0)
    else:
        means = [x[y == c].mean(axis=0) for c in range(len(classes))]
        mu = np.mean(means, axis=0)
    xn = l2_normalize(x - mu[None, :])
    patients = np.array([patient_of(ctx, i) for i in ids])
    idrank = np.empty(len(ids), dtype=np.int64)
    idrank[np.argsort(np.array(ids), kind="mergesort")] = np.arange(len(ids))
    sim_mat = (xn @ xn.T).astype(np.float64)
    sim_mat[patients[:, None] == patients[None, :]] = -np.inf
    order = _sorted_order(sim_mat, idrank)
    n_valid = np.isfinite(sim_mat).sum(axis=1)
    prof = Profile(
        space,
        centering,
        ids,
        classes,
        y,
        patients,
        mu,
        xn,
        idrank,
        sim_mat,
        order,
        n_valid,
    )
    _CACHE[key] = prof
    while len(_CACHE) > _PROFILE_CACHE_SIZE:
        _CACHE.popitem(last=False)
    return prof


def query_view(
    ctx: Any,
    prof: Profile,
    anchor: str = "query",
) -> QueryView:
    """Compute similarities and rank order around query or bank anchor."""
    if anchor == "query":
        _, q = ctx.vectors[prof.space]
        qv = np.asarray(q, dtype=np.float32).reshape(-1)
        qn = l2_normalize((qv - prof.mu)[None, :])[0]
        sims = (prof.xn @ qn).astype(np.float64)
    else:
        idx = prof.ids.index(anchor)
        qn = prof.xn[idx]
        sims = (prof.xn @ qn).astype(np.float64)
        sims[prof.patients == prof.patients[idx]] = -np.inf
    order = _sorted_order(sims, prof.idrank)
    n_valid = int(np.isfinite(sims).sum())
    return QueryView(anchor, sims, order, n_valid, qn)


def view_counts(prof: Profile, qv: QueryView, k: int) -> np.ndarray:
    """Class counts in top-k of a QueryView."""
    top = qv.order[: min(k, qv.n_valid)]
    counts = np.bincount(prof.y[top], minlength=len(prof.classes))
    return counts


def strict_majority(counts: np.ndarray) -> int:
    """Strict plurality class index, or -1 on tie or empty."""
    if counts.sum() == 0:
        return -1
    best = counts.max()
    if (counts == best).sum() == 1:
        return int(counts.argmax())
    return -1


def vote_gap_of(counts: np.ndarray) -> float:
    """Normalized vote gap between top two counts."""
    sorted_c = np.sort(counts)[::-1].astype(np.float64)
    tot = max(sorted_c.sum(), 1.0)
    second = sorted_c[1] if len(sorted_c) > 1 else 0.0
    gap = float((sorted_c[0] - second) / tot)
    return gap


def thresholds(prof: Profile) -> dict[str, float]:
    """Leave-one-out quantile thresholds for states and vetting."""
    key = "thresholds"
    if key not in prof._feat:
        top1 = prof.top1()
        finite_top1 = top1[np.isfinite(top1)]
        prof._feat[key] = {
            "ood_top1_similarity": float(
                np.quantile(finite_top1, OOD_QUANTILE)
            ),
            "split_gap_k10": float(
                np.quantile(prof.gap(K_TOP), SPLIT_QUANTILE)
            ),
            "borderline_purity": float(
                np.quantile(prof.purity(), BORDERLINE_QUANTILE)
            ),
            "hub_n10": float(np.quantile(prof.hub_counts(), HUB_QUANTILE)),
        }
    return prof._feat[key]


def classify_state(
    *,
    gap10: float,
    n_labels_k10: int,
    majorities_by_k: list[int],
    encoder_majorities: list[int],
    top1: float,
    th: dict[str, float],
) -> list[str]:
    """Classify neighbourhood state flags from leave-one-out thresholds."""
    out: list[str] = []
    if np.isfinite(top1) and top1 < th["ood_top1_similarity"]:
        out.append("OUT_OF_BANK")
    if n_labels_k10 >= 2 and gap10 <= th["split_gap_k10"]:
        out.append("SPLIT")
    if len({m for m in encoder_majorities if m >= 0}) > 1:
        out.append("ENCODER_CONFLICT")
    if len({m for m in majorities_by_k if m >= 0}) > 1:
        out.append("DRIFT")
    return out or ["COHERENT"]


def leave_one_out_states(
    profs: dict[str, Profile],
    primary: str = PRIMARY_SPACE,
) -> dict[str, Any]:
    """Compute leave-one-out state distribution and accuracy reference."""
    p = profs[primary]
    key = ("loo_states", tuple(sorted(profs)))
    if key in p._feat:
        return p._feat[key]
    th = thresholds(p)
    n = len(p.ids)
    top1 = p.top1()
    gap10 = p.gap(K_TOP)
    nlab = (p.counts(K_TOP) > 0).sum(axis=1)
    maj_k = np.stack([p.majority(k) for k in K_GRID], axis=1)
    enc_cols = [profs[s].majority(K_TOP) for s in ENCODERS if s in profs]
    enc = np.stack(enc_cols, axis=1)
    states = [
        classify_state(
            gap10=gap10[i],
            n_labels_k10=int(nlab[i]),
            majorities_by_k=list(maj_k[i]),
            encoder_majorities=list(enc[i]),
            top1=float(top1[i]),
            th=th,
        )
        for i in range(n)
    ]
    correct = p.majority(K_TOP) == p.y
    ref: dict[str, dict[str, Any]] = {}
    for st in STATES:
        mask = np.array([st in row for row in states])
        acc = round4(correct[mask].mean()) if mask.any() else None
        ref[st] = {
            "n": int(mask.sum()),
            "share": round4(mask.mean()),
            "majority_k10_accuracy": acc,
        }
    out = {"states": states, "reference": ref, "thresholds": th}
    p._feat[key] = out
    return out


def signature(
    prof: Profile,
    qv: QueryView,
    enc_majorities: dict[str, int],
) -> dict[str, Any]:
    """Label-free numeric summary of a neighbourhood for experience."""
    c5 = view_counts(prof, qv, 5)
    c10 = view_counts(prof, qv, 10)
    c20 = view_counts(prof, qv, 20)
    finite = qv.sims[np.isfinite(qv.sims)]
    top1 = float(qv.sims[qv.order[0]]) if qv.n_valid else float("nan")
    class_max: list[float] = []
    for cls_idx in range(len(prof.classes)):
        mask = (prof.y == cls_idx) & np.isfinite(qv.sims)
        class_max.append(float(qv.sims[mask].max()) if mask.any() else -np.inf)
    sorted_cm = np.sort(np.array(class_max))[::-1]
    has_margin = len(sorted_cm) > 1 and np.isfinite(sorted_cm[1])
    margin = float(sorted_cm[0] - sorted_cm[1]) if has_margin else float("nan")
    titan_maj = strict_majority(c10)
    agree = [m for m in enc_majorities.values() if m >= 0]
    if titan_maj >= 0:
        enc_agr = round4(
            sum(1 for m in agree if m == titan_maj)
            / max(len(enc_majorities), 1)
        )
    else:
        enc_agr = 0.0
    majs = {strict_majority(view_counts(prof, qv, k)) for k in K_GRID}
    drift = int(len(majs - {-1}) > 1)
    ood_pct = percentile_of(prof.top1(), top1) if finite.size else None
    out = {
        "H5": round4(entropy_bits(c5)),
        "H20": round4(entropy_bits(c20)),
        "gap5": round4(vote_gap_of(c5)),
        "gap10": round4(vote_gap_of(c10)),
        "margin": round4(margin),
        "ood_pct": ood_pct,
        "encoder_agreement": enc_agr,
        "drift": drift,
    }
    return out


def space_query_ranks(ctx: Any, space: str) -> dict[str, int] | None:
    """Return 1-based similarity-tie-broken ranks for one encoder space."""
    vectors = getattr(ctx, "vectors", None) or {}
    if space not in vectors:
        return None
    prof = profile(ctx, space, "bank")
    qv = query_view(ctx, prof, "query")
    ranks = {
        prof.ids[int(idx)]: rank
        for rank, idx in enumerate(qv.order[: qv.n_valid], start=1)
    }
    return ranks


def near_pool_ids(ctx: Any, k: int) -> set[str] | None:
    """Union of top-k bank ids across active encoder spaces."""
    titan = space_query_ranks(ctx, "titan")
    if titan is None:
        return None
    pool: set[str] = set()
    for space in active_encoders(getattr(ctx, "cfg", None)):
        ranks = space_query_ranks(ctx, space)
        if ranks is None:
            continue
        pool.update(sid for sid, rank in ranks.items() if rank <= k)
    return pool


def supported_labels(ctx: Any, top_n: int = 5) -> list[dict[str, Any]]:
    """Labels appearing in at least 2 of 3 encoder top-n lists."""
    lists: list[list[tuple[str, int]]] = []
    for space in active_encoders(getattr(ctx, "cfg", None)):
        ranks = space_query_ranks(ctx, space)
        if ranks is None:
            continue
        top = sorted(ranks, key=ranks.get)[:top_n]
        lists.append(
            [(ctx.labels[sid], ranks[sid]) for sid in top if sid in ctx.labels]
        )
    enc: Counter = Counter()
    tot: Counter = Counter()
    best: dict[str, int] = {}
    for lst in lists:
        for lab in {lab for lab, _ in lst}:
            enc[lab] += 1
        for lab, rk in lst:
            tot[lab] += 1
            best[lab] = min(best.get(lab, 10**9), int(rk))
    min_enc = 2 if len(lists) >= 2 else 1
    labs = [lab for lab, n in enc.items() if n >= min_enc]
    labs.sort(key=lambda lab: (-enc[lab], -tot[lab], best[lab], lab))
    out = [
        {
            "label": lab,
            "encoders": int(enc[lab]),
            "cases": int(tot[lab]),
            "best_rank": int(best[lab]),
        }
        for lab in labs
    ]
    return out


def disagreement_pattern(rank1: dict[str, str]) -> str | None:
    """Describe rank-1 disagreement across TITAN, PRISM, and PRISM2."""
    t = rank1.get("titan")
    p = rank1.get("prism")
    p2 = rank1.get("prism2")
    if t is None or p is None or p2 is None:
        return None
    if t == p == p2:
        return None
    if p == p2 and t != p:
        return "TITAN differs from PRISM and PRISM2, which agree"
    if t == p and t != p2:
        return "PRISM2 differs from TITAN and PRISM, which agree"
    if t == p2 and t != p:
        return "PRISM differs from TITAN and PRISM2, which agree"
    return "TITAN, PRISM and PRISM2 each differ at rank 1"


def _counts_dict(prof: Profile, counts: np.ndarray) -> dict[str, int]:
    """Non-zero class counts, largest first."""
    pairs = sorted(
        enumerate(counts),
        key=lambda t: (-t[1], prof.classes[t[0]]),
    )
    out = {prof.classes[c]: int(n) for c, n in pairs if n > 0}
    return out


def inspect_query(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Compute neighbourhood state, k-grid counts, and encoder agreement."""
    anchor = args.get("anchor", "query")
    centering = args.get("centering", "bank")
    if anchor != "query" and (
        anchor not in ctx.ids or anchor in (ctx.query_id, ctx.opaque_id)
    ):
        raise NeighbourhoodError(
            "not_a_bank_case",
            f"anchor {anchor!r} is not an eligible bank slide id",
        )
    if len(ctx.ids) < 3:
        raise NeighbourhoodError(
            "bank_too_small",
            "the bank needs at least three cases",
        )
    key = ("inspect", anchor, centering)
    if key in ctx.cache:
        return ctx.cache[key]
    spaces = [s for s in ENCODERS if s in ctx.vectors]
    profs = {s: profile(ctx, s, centering) for s in spaces}
    views = {s: query_view(ctx, profs[s], anchor) for s in spaces}
    p = profs[PRIMARY_SPACE]
    v = views[PRIMARY_SPACE]
    th = thresholds(p)
    per_k: list[dict[str, Any]] = []
    majorities: list[int] = []
    for k in K_GRID:
        cnt = view_counts(p, v, k)
        maj = strict_majority(cnt)
        majorities.append(maj)
        per_k.append(
            {
                "k": int(min(k, v.n_valid)),
                "counts": _counts_dict(p, cnt),
                "entropy_bits": round4(entropy_bits(cnt)),
                "majority": p.classes[maj] if maj >= 0 else None,
                "vote_gap": round4(vote_gap_of(cnt)),
            }
        )
    flips: list[dict[str, Any]] = []
    prev: tuple[int, int] | None = None
    for k, m in zip(K_GRID, majorities):
        if m >= 0:
            if prev is not None and prev[1] != m:
                flips.append(
                    {
                        "from_k": prev[0],
                        "to_k": k,
                        "from": p.classes[prev[1]],
                        "to": p.classes[m],
                    }
                )
            prev = (k, m)
    enc_maj = {
        s: strict_majority(view_counts(profs[s], views[s], K_TOP))
        for s in spaces
    }
    tops = {s: set(views[s].order[:K_TOP].tolist()) for s in spaces}
    jac: dict[str, float | None] = {}
    for i, a in enumerate(spaces):
        for b in spaces[i + 1 :]:
            union = tops[a] | tops[b]
            val = round4(len(tops[a] & tops[b]) / len(union)) if union else None
            jac[f"{a}-{b}"] = val
    nearest: list[dict[str, Any]] = []
    for cls_idx, lab in enumerate(p.classes):
        mask = (p.y == cls_idx) & np.isfinite(v.sims)
        if mask.any():
            idx = np.flatnonzero(mask)
            best_pos = int(_sorted_order(v.sims[idx], p.idrank[idx])[0])
            j = idx[best_pos]
            nearest.append(
                {
                    "label": lab,
                    "similarity": round4(v.sims[j]),
                    "slide_id": p.ids[j],
                }
            )
    nearest.sort(key=lambda r: (-r["similarity"], r["label"]))
    margin = (
        nearest[0]["similarity"] - nearest[1]["similarity"]
        if len(nearest) > 1
        else None
    )
    top1 = float(v.sims[v.order[0]])
    ood = {
        "top1_similarity": round4(top1),
        "percentile_in_bank_loo": percentile_of(p.top1(), top1),
        "threshold_percentile": round(100 * OOD_QUANTILE, 1),
    }
    c20 = view_counts(p, v, 20)
    cand = [c for c in np.argsort(-c20, kind="stable") if c20[c] > 0][
        :MAX_CLASSES_SHOWN
    ]
    meds = p.medoids()
    typ: list[dict[str, Any]] = []
    for cls_idx in cand:
        if cls_idx not in meds:
            continue
        mi, intra = meds[cls_idx]
        dist = float(np.sqrt(max(2.0 - 2.0 * float(p.xn[mi] @ v.qn), 0.0)))
        pct = percentile_of(intra, dist) if intra.size else None
        typ.append(
            {
                "label": p.classes[cls_idx],
                "distance_to_medoid": round4(dist),
                "percentile_in_class": pct,
                "class_size": int((p.y == cls_idx).sum()),
            }
        )
    c10 = view_counts(p, v, K_TOP)
    nlab10 = int((c10 > 0).sum())
    state = classify_state(
        gap10=vote_gap_of(c10),
        n_labels_k10=nlab10,
        majorities_by_k=majorities,
        encoder_majorities=list(enc_maj.values()),
        top1=top1,
        th=th,
    )
    ref = leave_one_out_states(profs, PRIMARY_SPACE)["reference"]
    enc_labels = {
        s: (profs[s].classes[m] if m >= 0 else None) for s, m in enc_maj.items()
    }
    th_out = {
        k: round4(val)
        for k, val in th.items()
        if k in ("ood_top1_similarity", "split_gap_k10")
    }
    th_out["source"] = (
        "bank-LOO quantiles (5th of top-1 similarity, 25th of k=10 vote gap)"
    )
    result = {
        "anchor": anchor,
        "space": PRIMARY_SPACE,
        "centering": centering,
        "n_bank": len(ctx.ids),
        "state": state,
        "state_text": " + ".join(STATE_TEXT[s] for s in state),
        "neighbourhood": per_k,
        "majority_flips": flips,
        "encoders": {"majority_k10": enc_labels, "jaccard_top10": jac},
        "nearest_per_class": nearest[:MAX_CLASSES_SHOWN],
        "margin": round4(margin),
        "out_of_distribution": ood,
        "typicality": typ,
        "thresholds": th_out,
        "bank_loo_reference": {s: ref[s] for s in STATES},
        "provenance": (
            "computed from bank embeddings and bank labels; no query label"
        ),
    }
    ctx.cache[key] = result
    ctx.cache["last_inspect_states"] = list(state)
    if anchor == "query" and "query_inspect_states" not in ctx.cache:
        ctx.cache["query_inspect_states"] = list(state)
    return result


def query_neighbours(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Similarity search in one encoder space around query or bank anchor."""
    space = args["space"]
    prof = profile(ctx, space, "bank")
    n_bank = len(ctx.ids)
    id_to_idx = {sid: i for i, sid in enumerate(ctx.ids)}
    for sid in args.get("ids", []):
        bad_id = sid in (ctx.query_id, getattr(ctx, "opaque_id", None))
        if sid not in id_to_idx or bad_id:
            raise NeighbourhoodError(
                "not_a_bank_case",
                f"{sid!r} is not an eligible bank slide id",
            )
    search = args.get("search")
    anchor = search["anchor"] if search is not None else None
    if anchor is not None:
        bad_q = anchor in (ctx.query_id, getattr(ctx, "opaque_id", None))
        if bad_q or (anchor != "query" and anchor not in id_to_idx):
            raise NeighbourhoodError(
                "not_a_bank_case",
                f"anchor {anchor!r} is not an eligible bank slide id",
            )
    qv = query_view(ctx, prof, "query")
    query_sims = qv.sims
    query_order = qv.order.tolist()
    query_rank_map = {
        ctx.ids[i]: rank for rank, i in enumerate(query_order, start=1)
    }
    query_dists = np.linalg.norm(prof.xn - qv.qn[None, :], axis=1)
    search_indices: list[int] = []
    anchor_rank_map: dict[str, int | None] = {}
    if search is not None:
        offset = search.get("offset", 0)
        limit = search.get("limit", 10)
        if anchor == "query":
            anchor_order = query_order
            anchor_rank_map = dict(query_rank_map)
        else:
            av = query_view(ctx, prof, anchor)
            anchor_order = [int(i) for i in av.order[: av.n_valid]]
            anchor_rank_map = {
                ctx.ids[i]: rank for rank, i in enumerate(anchor_order, start=1)
            }
            anchor_rank_map[anchor] = None
        want = search.get("label")
        if want:
            want = bare_label(want)
            if want not in set(ctx.labels.values()):
                raise NeighbourhoodError(
                    "bad_arguments",
                    f"label {want!r} is not a bank label",
                )
            anchor_order = [
                i for i in anchor_order if ctx.labels[ctx.ids[i]] == want
            ]
        search_indices = anchor_order[offset : offset + limit]
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx in search_indices:
        sid = ctx.ids[idx]
        seen.add(sid)
        rows.append(
            {
                "slide_id": sid,
                "rank_from_anchor": anchor_rank_map[sid],
                "query_rank": query_rank_map[sid],
                "similarity": float(query_sims[idx]),
                "distance": float(query_dists[idx]),
                "label": ctx.labels[sid],
            }
        )
    for sid in args.get("ids", []):
        if sid in seen:
            continue
        seen.add(sid)
        idx = id_to_idx[sid]
        if anchor == "query":
            r_anchor: int | None = query_rank_map[sid]
        elif anchor is not None:
            r_anchor = anchor_rank_map.get(sid)
        else:
            r_anchor = None
        rows.append(
            {
                "slide_id": sid,
                "rank_from_anchor": r_anchor,
                "query_rank": query_rank_map[sid],
                "similarity": float(query_sims[idx]),
                "distance": float(query_dists[idx]),
                "label": ctx.labels[sid],
            }
        )
    rows = annotate_rows(ctx, rows[:50])
    result: dict[str, Any] = {
        "space": space,
        "anchor": anchor,
        "metric": "cosine on bank-centred L2-normalised vectors",
        "n_bank": n_bank,
        "rows": rows,
    }
    return result


def _by_label_vet(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group vetted rows by label with mean purity and hubness."""
    groups: dict[str, dict[str, Any]] = {}
    for row in rows:
        lab = row["label"]
        grp = groups.get(lab)
        if grp is None:
            grp = {
                "label": lab,
                "n": 0,
                "purities": [],
                "n_borderline": 0,
                "n_mutual": 0,
                "ids": [],
            }
            groups[lab] = grp
        grp["n"] += 1
        grp["purities"].append(float(row["loo_purity"]))
        if "borderline" in row["flags"]:
            grp["n_borderline"] += 1
        if row["mutual"]:
            grp["n_mutual"] += 1
        grp["ids"].append(row["slide_id"])
    out = [
        {
            "label": g["label"],
            "n": g["n"],
            "mean_loo_purity": round4(float(np.mean(g["purities"]))),
            "n_borderline": g["n_borderline"],
            "n_mutual": g["n_mutual"],
            "ids": g["ids"],
        }
        for g in groups.values()
    ]
    out.sort(key=lambda x: (-x["n"], x["label"]))
    return out


def _purity_contrast(by_label: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Compare leave-one-out purity between the vetted labels."""
    cands = [r for r in by_label if int(r.get("n") or 0) >= 1]
    if len(cands) < 2:
        return None
    per = {
        r["label"]: {
            "mean_loo_purity": float(r["mean_loo_purity"]),
            "n": int(r["n"]),
        }
        for r in cands
    }
    ranked = sorted(
        cands,
        key=lambda r: (-float(r["mean_loo_purity"]), -int(r["n"]), r["label"]),
    )
    top = ranked[0]
    second = ranked[1]
    delta = float(top["mean_loo_purity"]) - float(second["mean_loo_purity"])
    out = {
        "per_label": per,
        "favoured": top["label"],
        "favoured_purity": round4(float(top["mean_loo_purity"])),
        "runner_up": second["label"],
        "runner_up_purity": round4(float(second["mean_loo_purity"])),
        "delta": round4(delta),
        "n_labels": len(cands),
        "note": (
            "mean leave-one-out purity among the requested nearest cases "
            "of each candidate label"
        ),
    }
    return out


def vet_cases(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Leave-one-out purity, hubness and mutual rank of candidate cases."""
    ids = list(args["ids"])
    space = args.get("space", PRIMARY_SPACE)
    for sid in ids:
        bad_id = sid in (ctx.query_id, getattr(ctx, "opaque_id", None))
        if sid not in ctx.ids or bad_id:
            raise NeighbourhoodError(
                "not_a_bank_case",
                f"{sid!r} is not an eligible bank slide id",
            )
    if len(ctx.ids) < 3:
        raise NeighbourhoodError(
            "bank_too_small",
            "the bank needs at least three cases",
        )
    spaces = [s for s in ENCODERS if s in ctx.vectors]
    profs = {s: profile(ctx, s) for s in spaces}
    views = {s: query_view(ctx, profs[s], "query") for s in spaces}
    p = profs[space]
    v = views[space]
    th = thresholds(p)
    purity = p.purity()
    hubs = p.hub_counts()
    hub_mu = float(hubs.mean())
    hub_sd = float(hubs.std()) or 1.0
    qranks: dict[str, np.ndarray] = {}
    for sp in spaces:
        r = np.empty(len(profs[sp].ids), dtype=np.int64)
        r[views[sp].order] = np.arange(1, len(r) + 1)
        qranks[sp] = r
    q_site = (getattr(ctx, "query_meta", None) or {}).get("site")
    rows: list[dict[str, Any]] = []
    seen_patients: dict[str, str] = {}
    for sid in ids:
        idx = p.ids.index(sid)
        q_sim = float(v.sims[idx])
        row_sims = p.S[idx]
        recip = 1 + int(np.sum(row_sims[np.isfinite(row_sims)] > q_sim))
        pat = patient_of(ctx, sid)
        flags: list[str] = []
        dup = seen_patients.get(pat) if pat != sid else None
        if dup is not None:
            flags.append(f"same_patient_as:{dup}")
        same_site = bool(q_site) and site_of(ctx, sid) == q_site
        if same_site:
            flags.append("same_site_as_query")
        if purity[idx] < th["borderline_purity"]:
            flags.append("borderline")
        if hubs[idx] >= th["hub_n10"] and hubs[idx] > hub_mu:
            flags.append("hub")
        if recip > K_TOP:
            flags.append("not_mutual")
        seen_patients.setdefault(pat, sid)
        rows.append(
            {
                "slide_id": sid,
                "label": ctx.labels[sid],
                "similarity": round4(q_sim),
                "query_rank": {sp: int(qranks[sp][idx]) for sp in spaces},
                "loo_purity": round4(purity[idx]),
                "hub_n10": int(hubs[idx]),
                "hub_z": round4((hubs[idx] - hub_mu) / hub_sd),
                "reciprocal_rank": recip,
                "mutual": recip <= K_TOP,
                "same_site_as_query": same_site if q_site else None,
                "flags": flags,
            }
        )
    by_label = _by_label_vet(rows)
    rows = annotate_rows(ctx, rows)
    by_label = annotate_rows(ctx, by_label)
    out: dict[str, Any] = {
        "space": space,
        "n_bank": len(ctx.ids),
        "rows": rows,
        "by_label": by_label,
        "thresholds": {
            "borderline_purity": round4(th["borderline_purity"]),
            "hub_n10": round4(th["hub_n10"]),
            "mutual_rank": K_TOP,
            "source": "bank-LOO quantiles (25th of purity, 95th of N10)",
        },
        "note": (
            "flags only: a borderline case can be the right precedent "
            "for a borderline query"
        ),
        "provenance": (
            "computed from bank embeddings, bank labels and slide metadata; "
            "no query label"
        ),
    }
    contrast = _purity_contrast(by_label)
    if contrast is not None:
        out["purity_contrast"] = contrast
        out["note"] = (
            "flags plus purity_contrast when two or more candidate labels "
            "appear: mean leave-one-out purity per label among the requested "
            "cases; favoured is the higher-purity label"
        )
    return out
