from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from aps.config import DATASET_ORDER, DATASET_VIEWS, ENCODERS, Config
from aps.retrieval.bank import (
    Bank,
    eligible_bank,
    first_list,
    label_of,
    open_bank,
    partition_maps_for,
)

METHODS = (
    "TITAN raw",
    "PRISM raw",
    "PRISM2 raw",
    "Reciprocal Rank Fusion",
    "agent",
)
BASELINES = (
    "TITAN raw",
    "PRISM raw",
    "PRISM2 raw",
    "Reciprocal Rank Fusion",
)
START = "TITAN raw"
BOOTSTRAP_SEED = 20261111
BOOTSTRAP_SAMPLES = 10_000
WITHIN_MARGIN = 0.01

LABEL_METRICS = ("Acc@1", "Acc@3", "Acc@5", "MVAcc@3", "MVAcc@5")
FAMILY_BINARY_METRICS = (
    "FamAcc@1",
    "FamAcc@3",
    "FamAcc@5",
    "FamMVAcc@3",
    "FamMVAcc@5",
)
GRADED_HIGHER_BETTER = ("FamP@5",)
GRADED_LOWER_BETTER = ("HopSev@1", "HopSev@1_cf")
ALL_METRICS = (
    LABEL_METRICS
    + FAMILY_BINARY_METRICS
    + GRADED_HIGHER_BETTER
    + GRADED_LOWER_BETTER
)
LOWER_BETTER = frozenset(GRADED_LOWER_BETTER)
FAM_METRICS = FAMILY_BINARY_METRICS + GRADED_HIGHER_BETTER + GRADED_LOWER_BETTER
PAPER_METRICS = (
    "Acc@1",
    "FamAcc@3",
    "FamAcc@5",
    "FamMVAcc@3",
    "FamMVAcc@5",
)

METRICS_DOC_SHA256 = (
    "30e8261216e55b83ba00d7bbdc41667d27b6f482df6fa7061d3cb7cc38837941"
)


def _bootstrap_seed(dataset: str, method: str, full: str) -> int:
    """Fixed bootstrap seed for one dataset, method and metric."""
    raw = f"{dataset}:{method}:{full}".encode("utf-8")
    offset = int.from_bytes(hashlib.sha256(raw).digest()[:4], "little") % 100000
    seed = BOOTSTRAP_SEED + offset
    return seed


def sign_test_two_sided(better: int, worse: int) -> float:
    """Exact two-sided binomial sign test p-value."""
    n = better + worse
    if n == 0:
        return 1.0
    k = max(better, worse)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / (2**n)
    pval = float(min(1.0, 2.0 * tail))
    return pval


def bootstrap_mean_ci(
    xs: list[float],
    seed: int,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> tuple[float, float, float]:
    """Compute mean and deterministic 95% bootstrap percentile CI."""
    arr = np.asarray(xs, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    out = (mean, float(lo), float(hi))
    return out


def family_mapper(mapping: dict[str, str]) -> Callable[[str], str]:
    """Return leaf-to-family mapper defaulting unlisted labels to self."""

    def fam(lab: str) -> str:
        return mapping.get(lab, lab)

    return fam


def majority_class(
    ranked: list[str],
    label_of_id: dict[str, str],
    k: int,
    mapper: Callable[[str], str] | None = None,
) -> str | None:
    """Plurality class in first k slots; ties go to earliest-ranked."""
    top = ranked[:k]
    if not top:
        return None
    mapped: list[str] = []
    for sid in top:
        if sid not in label_of_id:
            continue
        lab = label_of_id[sid]
        mapped.append(mapper(lab) if mapper is not None else lab)
    if not mapped:
        return None
    counts = Counter(mapped)
    best = max(counts.values())
    for val in mapped:
        if counts[val] == best:
            return val
    return None


def acc_at_k(
    ranked: list[str],
    true_label: str,
    label_of_id: dict[str, str],
    k: int,
) -> int:
    """Return 1 if any of top k slots matches true_label."""
    hit = any(
        sid in label_of_id and label_of_id[sid] == true_label
        for sid in ranked[:k]
    )
    out = int(hit)
    return out


def mvacc_at_k(
    ranked: list[str],
    true_label: str,
    label_of_id: dict[str, str],
    k: int,
) -> int:
    """Return 1 if plurality label in top k equals true_label."""
    maj = majority_class(ranked, label_of_id, k)
    out = int(maj == true_label)
    return out


def fam_acc_at_k(
    ranked: list[str],
    true_label: str,
    label_of_id: dict[str, str],
    fam: Callable[[str], str],
    k: int,
) -> int:
    """Return 1 if any of top k slots shares true_label's family."""
    target = fam(true_label)
    hit = any(
        sid in label_of_id and fam(label_of_id[sid]) == target
        for sid in ranked[:k]
    )
    out = int(hit)
    return out


def fam_mvacc_at_k(
    ranked: list[str],
    true_label: str,
    label_of_id: dict[str, str],
    fam: Callable[[str], str],
    k: int,
) -> int:
    """Return 1 if plurality family in top k equals true_label's family."""
    maj = majority_class(ranked, label_of_id, k, mapper=fam)
    out = int(maj == fam(true_label))
    return out


def fam_p_at_5(
    ranked: list[str],
    true_label: str,
    label_of_id: dict[str, str],
    fam: Callable[[str], str],
) -> float:
    """Bag family precision over available prefix up to 5 slots."""
    top = ranked[:5]
    if not top:
        return 0.0
    target = fam(true_label)
    hits = sum(
        1
        for sid in top
        if sid in label_of_id and fam(label_of_id[sid]) == target
    )
    val = hits / len(top)
    return val


def hop_sev_top1(
    ranked: list[str],
    true_label: str,
    label_of_id: dict[str, str],
    fam: Callable[[str], str],
) -> int:
    """Discrete 3-level top-1 hop severity (0 leaf, 1 family, 2 cross)."""
    if not ranked or ranked[0] not in label_of_id:
        return 2
    pred = label_of_id[ranked[0]]
    if pred == true_label:
        return 0
    if fam(pred) == fam(true_label):
        return 1
    return 2


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = 5,
    c: int = 60,
) -> list[str]:
    """Fuse rankings by 1/(c + rank), breaking ties by slide_id ascending."""
    ranks_by_id: dict[str, list[int]] = {}
    for ranking in rankings:
        for rank, sid in enumerate(ranking, start=1):
            ranks_by_id.setdefault(sid, []).append(rank)
    scores: dict[str, float] = {}
    for sid, rank_list in ranks_by_id.items():
        scores[sid] = sum(1.0 / (c + r) for r in rank_list)
    ordered = sorted(scores.keys(), key=lambda sid: (-scores[sid], sid))
    out = ordered[:k]
    return out


def load_query_labels(cfg: Config) -> dict[str, str]:
    """Load scorer ground-truth labels for a view without logging them."""
    path = Path(cfg.datasets_root) / cfg.dataset / "scorer" / "query_labels.csv"
    col = "label_fine" if cfg.view == "fine" else "label"
    with path.open(encoding="utf-8") as handle:
        out = {
            row["slide_id"]: row[col]
            for row in csv.DictReader(handle)
            if row.get(col)
        }
    return out


def _extract_ranked_ids(record: dict[str, Any]) -> list[str]:
    """Ranked slide ids of a finished, uncensored result."""
    if record.get("outcome") != "FINISHED":
        return []
    if record.get("censored") or record.get("stop_cause") == "censored":
        return []
    ranked = record.get("ranked") or []
    if not isinstance(ranked, list) or not ranked:
        return []
    if isinstance(ranked[0], dict):
        ids = [str(item["slide_id"]) for item in ranked if item.get("slide_id")]
    else:
        ids = [str(item) for item in ranked if isinstance(item, str) and item]
    return ids


def load_agent_lists(run_dir: Path) -> dict[str, list[str]]:
    """Load ranked lists keyed by real query id; invalid/censored map to []."""
    root = Path(run_dir)
    mapping = json.loads((root / "mapping.json").read_text(encoding="utf-8"))
    rev_map = {qid: oid for oid, qid in mapping.items()}
    sched_path = root / "scheduled_ids.json"
    if sched_path.is_file():
        qids = json.loads(sched_path.read_text(encoding="utf-8"))
    else:
        qids = list(mapping.values())
    out: dict[str, list[str]] = {}
    results_dir = root / "results"
    for qid in sorted(set(qids)):
        oid = rev_map.get(qid)
        if not oid:
            out[qid] = []
            continue
        res_file = results_dir / f"{oid}.json"
        if not res_file.is_file():
            out[qid] = []
            continue
        rec = json.loads(res_file.read_text(encoding="utf-8"))
        out[qid] = _extract_ranked_ids(rec)
    return out


def comparator_lists(
    bank: Bank,
    qid: str,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Compute baseline top-5 lists and eligible bank label lookup."""
    rankings = {
        sp: [n.slide_id for n in first_list(bank, qid, encoder=sp)]
        for sp in ENCODERS
    }
    rows = eligible_bank(bank, qid)
    labels = {r["slide_id"]: label_of(bank.cfg, r) for r in rows}
    rrf_full = reciprocal_rank_fusion(list(rankings.values()), k=len(rows))
    lists = {
        "TITAN raw": rankings["titan"][:5],
        "PRISM raw": rankings["prism"][:5],
        "PRISM2 raw": rankings["prism2"][:5],
        "Reciprocal Rank Fusion": rrf_full[:5],
    }
    return lists, labels


def _score_label_metrics(
    ranked: list[str],
    true_label: str,
    labels: dict[str, str],
) -> dict[str, float]:
    """Label metrics (Acc@K, MVAcc@K) of one ranked list."""
    out = {
        "Acc@1": float(acc_at_k(ranked, true_label, labels, 1)),
        "Acc@3": float(acc_at_k(ranked, true_label, labels, 3)),
        "Acc@5": float(acc_at_k(ranked, true_label, labels, 5)),
        "MVAcc@3": float(mvacc_at_k(ranked, true_label, labels, 3)),
        "MVAcc@5": float(mvacc_at_k(ranked, true_label, labels, 5)),
    }
    return out


def _score_family_metrics(
    ranked: list[str],
    true_label: str,
    labels: dict[str, str],
    fam: Callable[[str], str],
) -> dict[str, float]:
    """Family metrics of one ranked list for one partition."""
    sev = hop_sev_top1(ranked, true_label, labels, fam)
    out = {
        "FamAcc@1": float(fam_acc_at_k(ranked, true_label, labels, fam, 1)),
        "FamAcc@3": float(fam_acc_at_k(ranked, true_label, labels, fam, 3)),
        "FamAcc@5": float(fam_acc_at_k(ranked, true_label, labels, fam, 5)),
        "FamMVAcc@3": float(fam_mvacc_at_k(ranked, true_label, labels, fam, 3)),
        "FamMVAcc@5": float(fam_mvacc_at_k(ranked, true_label, labels, fam, 5)),
        "FamP@5": float(fam_p_at_5(ranked, true_label, labels, fam)),
        "HopSev@1": float(sev),
        "HopSev@1_cf": float(sev == 2),
    }
    return out


def score_query(
    ranked: list[str],
    true_label: str,
    labels: dict[str, str],
    fams: dict[str, Callable[[str], str]],
) -> dict[tuple[str, str], float]:
    """Score one ranked list across label and all family partitions."""
    valid = [sid for sid in ranked if sid in labels][:5]
    if not valid:
        scores: dict[tuple[str, str], float] = {
            ("label", m): 0.0 for m in LABEL_METRICS
        }
        for pid in fams:
            for m in FAMILY_BINARY_METRICS + GRADED_HIGHER_BETTER:
                scores[(pid, m)] = 0.0
            scores[(pid, "HopSev@1")] = 2.0
            scores[(pid, "HopSev@1_cf")] = 1.0
        return scores
    scores = {
        ("label", m): v
        for m, v in _score_label_metrics(valid, true_label, labels).items()
    }
    for pid, fam in fams.items():
        f_vals = _score_family_metrics(valid, true_label, labels, fam)
        for m, v in f_vals.items():
            scores[(pid, m)] = v
    return scores


def rescued_broken(
    agent_bin: list[int],
    start_bin: list[int],
) -> dict[str, Any]:
    """Compute rescued/broken counts and exact sign test on binary pairs."""
    rescued = sum(1 for a, s in zip(agent_bin, start_bin) if a == 1 and s == 0)
    broken = sum(1 for a, s in zip(agent_bin, start_bin) if a == 0 and s == 1)
    n = len(agent_bin)
    pval = round(sign_test_two_sided(rescued, broken), 6)
    out = {
        "rescued": rescued,
        "broken": broken,
        "net": rescued - broken,
        "sign_test_p_two_sided": pval,
        "n": n,
    }
    return out


def win_tag(agent_val: float, best_b: float, metric: str) -> str:
    """Classify agent vs best baseline as win, within, tie, or lose."""
    if metric in LOWER_BETTER:
        if agent_val < best_b:
            return "win"
        if abs(agent_val - best_b) <= WITHIN_MARGIN:
            return "within" if agent_val != best_b else "tie"
        return "lose"
    if agent_val > best_b:
        return "win"
    if abs(agent_val - best_b) <= WITHIN_MARGIN:
        return "within" if agent_val != best_b else "tie"
    return "lose"


def metric_gain(agent_val: float, best_b: float, metric: str) -> float:
    """Compute signed gain over best baseline (positive means better)."""
    if metric in LOWER_BETTER:
        gain = float(best_b) - float(agent_val)
        return gain
    gain = float(agent_val) - float(best_b)
    return gain


def _build_sign_row(
    dataset: str,
    arm: str,
    met: str,
    pid: str,
    a_xs: list[float],
    t_xs: list[float],
    n: int,
) -> dict[str, Any]:
    """Better, worse and sign test of agent vs TITAN for a metric."""
    if met in LOWER_BETTER:
        better = sum(1 for a, t in zip(a_xs, t_xs) if a < t)
        worse = sum(1 for a, t in zip(a_xs, t_xs) if a > t)
        diffs = [float(a - t) for a, t in zip(a_xs, t_xs)]
        dmean, dlo, dhi = bootstrap_mean_ci(
            diffs,
            _bootstrap_seed(dataset, "agent-titan", met),
            BOOTSTRAP_SAMPLES,
        )
        rb: dict[str, Any] = {
            "rescued": better,
            "broken": worse,
            "net": better - worse,
            "sign_test_p_two_sided": round(
                sign_test_two_sided(better, worse), 6
            ),
            "n": n,
            "mean_delta": round(dmean, 6),
            "delta_ci_lo": round(dlo, 6),
            "delta_ci_hi": round(dhi, 6),
        }
    elif met in GRADED_HIGHER_BETTER:
        diffs = [float(a - t) for a, t in zip(a_xs, t_xs)]
        dmean, dlo, dhi = bootstrap_mean_ci(
            diffs,
            _bootstrap_seed(dataset, "agent-titan", met),
            BOOTSTRAP_SAMPLES,
        )
        better = sum(1 for d in diffs if d > 0)
        worse = sum(1 for d in diffs if d < 0)
        rb = {
            "rescued": better,
            "broken": worse,
            "net": better - worse,
            "sign_test_p_two_sided": round(
                sign_test_two_sided(better, worse), 6
            ),
            "n": n,
            "mean_delta": round(dmean, 6),
            "delta_ci_lo": round(dlo, 6),
            "delta_ci_hi": round(dhi, 6),
        }
    else:
        rb = rescued_broken([int(x) for x in a_xs], [int(x) for x in t_xs])
    row = {
        "dataset": dataset,
        "arm": arm,
        "metric": met,
        "partition": pid,
        "vs": START,
        **rb,
        "scope": (
            f"{dataset}/{arm} n={n}; scored against true labels (ceiling)"
        ),
    }
    return row


def _best_baseline_val(
    means_map: dict[str, dict[str, float]],
    met: str,
) -> tuple[float, str]:
    """Best baseline value and name for a metric."""
    if met in LOWER_BETTER:
        best_b = min(means_map[b][met] for b in BASELINES)
        best_name = min(BASELINES, key=lambda b: means_map[b][met])
    else:
        best_b = max(means_map[b][met] for b in BASELINES)
        best_name = max(BASELINES, key=lambda b: means_map[b][met])
    out = (best_b, best_name)
    return out


def score_dataset(
    *,
    root: Path,
    dataset: str,
    view: str,
    run_dir: Path,
    arm: str = "exp",
    knowledge_dir: Path | None = None,
    agent_lists: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Score one fixed-bank run and return tables matching summary.json."""
    lock_hash = METRICS_DOC_SHA256
    cfg = Config(
        datasets_root=Path(root),
        dataset=dataset,
        view=view or DATASET_VIEWS.get(dataset, "main"),
        llm="local",
        knowledge_dir=knowledge_dir,
    )
    bank = open_bank(cfg)
    truth = load_query_labels(cfg)
    agent = (
        agent_lists
        if agent_lists is not None
        else load_agent_lists(Path(run_dir))
    )
    parts = partition_maps_for(
        dataset, root=Path(root), knowledge_dir=knowledge_dir
    )
    primary = next(p for p in parts if p["role"] == "primary")
    part_by_id = {p["id"]: p for p in parts}
    fams = {p["id"]: family_mapper(p["mapping"]) for p in parts}
    metric_keys: list[tuple[str, str]] = [("label", m) for m in LABEL_METRICS]
    for pid in fams:
        for m in FAM_METRICS:
            metric_keys.append((pid, m))
    per_method: dict[str, dict[tuple[str, str], list[float]]] = {
        m: {mk: [] for mk in metric_keys} for m in METHODS
    }
    if not agent:
        raise ValueError(f"{dataset}/{arm}: no results under {run_dir}")
    query_ids = sorted(truth.keys())
    for qid in query_ids:
        if qid not in truth or not truth[qid]:
            raise KeyError(f"{dataset}: missing true label for {qid}")
        lists, labels = comparator_lists(bank, qid)
        ranked_agent = list(agent.get(qid) or [])
        all_lists = {**lists, "agent": ranked_agent}
        y_true = truth[qid]
        for method, ranked in all_lists.items():
            q_scores = score_query(ranked, y_true, labels, fams)
            for mk in metric_keys:
                per_method[method][mk].append(q_scores[mk])
    n = len(query_ids)
    results_rows: list[dict[str, Any]] = []
    means: dict[str, dict[str, float]] = {m: {} for m in METHODS}
    for method in METHODS:
        for pid, met in metric_keys:
            xs = per_method[method][(pid, met)]
            full = met if pid == "label" else f"{met}[{pid}]"
            seed = _bootstrap_seed(dataset, method, full)
            mean, lo, hi = bootstrap_mean_ci(xs, seed, BOOTSTRAP_SAMPLES)
            p_info = part_by_id.get(pid, {})
            kind = "" if pid == "label" else str(p_info.get("kind") or "")
            role = "" if pid == "label" else str(p_info.get("role") or "")
            results_rows.append(
                {
                    "dataset": dataset,
                    "arm": arm,
                    "n": n,
                    "method": method,
                    "partition": pid,
                    "partition_role": role,
                    "partition_kind": kind,
                    "metric": met,
                    "full": full,
                    "mean": round(mean, 6),
                    "ci_lo": round(lo, 6),
                    "ci_hi": round(hi, 6),
                    "scope": (
                        f"{dataset}/{arm} n={n}; "
                        "scored against true labels (ceiling)"
                    ),
                }
            )
            if pid == "label" or pid == primary["id"]:
                means[method][met] = mean
    sign_rows = [
        _build_sign_row(
            dataset,
            arm,
            met,
            "label" if met in LABEL_METRICS else primary["id"],
            per_method["agent"][
                ("label" if met in LABEL_METRICS else primary["id"], met)
            ],
            per_method[START][
                ("label" if met in LABEL_METRICS else primary["id"], met)
            ],
            n,
        )
        for met in ALL_METRICS
    ]
    means_by_part: dict[str, dict[str, dict[str, float]]] = {
        p["id"]: {m: {} for m in METHODS} for p in parts
    }
    for method in METHODS:
        for pid, met in metric_keys:
            if pid != "label":
                xs = per_method[method][(pid, met)]
                means_by_part[pid][method][met] = float(np.mean(xs))
    win_rows: list[dict[str, Any]] = []
    for met in LABEL_METRICS:
        agent_v = means["agent"][met]
        best_b, best_name = _best_baseline_val(means, met)
        gain = metric_gain(agent_v, best_b, met)
        win_rows.append(
            {
                "dataset": dataset,
                "arm": arm,
                "metric": met,
                "partition": "label",
                "partition_role": "label",
                "partition_kind": "",
                "agent": round(agent_v, 6),
                "best_baseline": round(best_b, 6),
                "best_baseline_name": best_name,
                "gain": round(gain, 6),
                "tag": win_tag(agent_v, best_b, met),
                "scope": (
                    f"{dataset}/{arm} n={n}; "
                    "scored against true labels (ceiling)"
                ),
            }
        )
    for part in parts:
        pid = part["id"]
        for met in FAM_METRICS:
            agent_v = means_by_part[pid]["agent"][met]
            best_b, best_name = _best_baseline_val(means_by_part[pid], met)
            gain = metric_gain(agent_v, best_b, met)
            win_rows.append(
                {
                    "dataset": dataset,
                    "arm": arm,
                    "metric": met,
                    "partition": pid,
                    "partition_role": part["role"],
                    "partition_kind": part.get("kind") or "",
                    "agent": round(agent_v, 6),
                    "best_baseline": round(best_b, 6),
                    "best_baseline_name": best_name,
                    "gain": round(gain, 6),
                    "tag": win_tag(agent_v, best_b, met),
                    "scope": (
                        f"{dataset}/{arm} n={n}; "
                        "scored against true labels (ceiling)"
                    ),
                }
            )
    means_primary = {
        m: {met: round(means[m][met], 6) for met in ALL_METRICS}
        for m in METHODS
    }
    means_by_part_rounded = {
        pid: {
            m: {
                met: round(means_by_part[pid][m][met], 6) for met in FAM_METRICS
            }
            for m in METHODS
        }
        for pid in means_by_part
    }
    out = {
        "schema": "final-score/1",
        "lock_sha256": lock_hash,
        "dataset": dataset,
        "view": cfg.view,
        "arm": arm,
        "n": n,
        "root": str(root),
        "run_dir": str(run_dir),
        "primary_partition": primary["id"],
        "partitions": [
            {
                "id": p["id"],
                "role": p["role"],
                "kind": p.get("kind") or "",
            }
            for p in parts
        ],
        "means_primary": means_primary,
        "means_by_partition": means_by_part_rounded,
        "results": results_rows,
        "sign_tests": sign_rows,
        "win_table": win_rows,
        "caveat": "scored against true labels (ceiling)",
        "scope": (
            f"{dataset}/{arm} n={n}; scored against true labels (ceiling)"
        ),
    }
    return out


def cross_view_gaps(per_dataset: list[dict[str, Any]]) -> dict[str, float]:
    """Compute mean agent minus best baseline gap in percentage points."""
    gaps: dict[str, list[float]] = {m: [] for m in PAPER_METRICS}
    for rep in per_dataset:
        mp = rep["means_primary"]
        for met in PAPER_METRICS:
            agent_v = mp["agent"][met]
            best_b = max(mp[b][met] for b in BASELINES)
            gaps[met].append((agent_v - best_b) * 100.0)
    out = {
        met: round(sum(vals) / len(vals), 4) if vals else 0.0
        for met, vals in gaps.items()
    }
    return out


def score_all_views(
    *,
    root: Path,
    runs_views_dir: Path,
    arm: str = "exp",
    knowledge_dir: Path | None = None,
    datasets: tuple[str, ...] = DATASET_ORDER,
) -> dict[str, Any]:
    """Score all four benchmark views and compute cross-view mean gaps."""
    reports: list[dict[str, Any]] = []
    for ds in datasets:
        run_dir = Path(runs_views_dir) / ds / "_all" / "merged"
        if not run_dir.is_dir():
            continue
        rep = score_dataset(
            root=root,
            dataset=ds,
            view=DATASET_VIEWS.get(ds, "main"),
            run_dir=run_dir,
            arm=arm,
            knowledge_dir=knowledge_dir,
        )
        reports.append(rep)
    gaps = cross_view_gaps(reports)
    out = {
        "datasets": [r["dataset"] for r in reports],
        "reports": reports,
        "cross_view_mean_gap_pp": gaps,
    }
    return out
