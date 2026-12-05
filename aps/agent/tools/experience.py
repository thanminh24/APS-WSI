from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from aps.agent.card import PAYLOAD_CAP, canonical, opaque_id
from aps.agent.tools import ToolContext
from aps.config import ENCODERS, Config
from aps.retrieval.bank import (
    bare_label,
    display_name,
    eligible_bank,
    format_label,
    label_of,
    load_family_map,
    open_bank,
    row_meta,
)
from aps.retrieval.neighbourhood import (
    K_TOP,
    inspect_query,
    profile,
    query_view,
    round4,
    signature,
    space_query_ranks,
    strict_majority,
    supported_labels,
    view_counts,
)

SCHEMA = "experience-memory/3"
ACCEPTED_SCHEMAS = (SCHEMA, "experience-memory/1", "experience-memory/2")
ONLINE_SCHEMA = "experience-online/1"
ONLINE_NAME = "experience-online.json"
DEFAULT_RECALL_COUNT = 10
FEATURES = (
    "H5",
    "H20",
    "gap5",
    "gap10",
    "margin",
    "ood_pct",
    "encoder_agreement",
    "drift",
)
MAX_STRATEGIES = 6
CASE_FIELDS = (
    "case_id",
    "true_label",
    "strategy",
    "correct",
    "edit_effect",
    "encoder_right",
    "distance",
)


def _records_sha256(records: list[Any]) -> str:
    """SHA-256 of records as canonical JSON."""
    raw = json.dumps(records, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return digest


def _clip_text(text: Any, n: int) -> str:
    """Collapse whitespace and cut text to n characters."""
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= n:
        return cleaned
    return cleaned[: n - 1] + "…"


def _majority_class(
    ranked: list[str],
    labels: dict[str, str],
    k: int,
) -> str | None:
    """Most common label among the first k cases; ties go to rank."""
    window = [labels[sid] for sid in ranked[:k] if sid in labels]
    if not window:
        return None
    counts = Counter(window)
    best = max(counts.values())
    for lab in window:
        if counts[lab] == best:
            return lab
    return None


def _rrf_top_case(tops: dict[str, list[str]]) -> str | None:
    """Top case after reciprocal rank fusion of the encoder lists."""
    scores: dict[str, float] = {}
    for order in tops.values():
        for idx, sid in enumerate(order):
            scores[sid] = scores.get(sid, 0.0) + 1.0 / (60 + idx + 1)
    if not scores:
        return None
    best = min(scores, key=lambda sid: (-scores[sid], sid))
    return best


def online_only_memory(cfg: Config) -> dict[str, Any]:
    """Create an empty experience memory shell."""
    out = {
        "schema": SCHEMA,
        "dataset": cfg.dataset,
        "view": cfg.view,
        "source_run": "online-only",
        "frozen_at": None,
        "n_records": 0,
        "skipped_unfinished": 0,
        "sha256": _records_sha256([]),
        "records": [],
        "online_records": 0,
    }
    return out


def load_memory_doc(path: Path, cfg: Config) -> dict[str, Any]:
    """Load and verify a frozen or batch experience memory JSON file."""
    mem = json.loads(Path(path).read_text(encoding="utf-8"))
    if mem.get("schema") not in ACCEPTED_SCHEMAS:
        raise ValueError(f"{path}: not an experience memory")
    if _records_sha256(mem["records"]) != mem["sha256"]:
        raise ValueError(f"{path}: records do not match sha256")
    rel = mem.get("encoder_reliability")
    if rel is not None and _records_sha256([rel]) != mem.get(
        "encoder_reliability_sha256"
    ):
        raise ValueError(f"{path}: encoder_reliability sha256 mismatch")
    if (mem["dataset"], mem["view"]) != (cfg.dataset, cfg.view):
        raise ValueError(f"{path}: memory view mismatch")
    return mem


def _cards_from_trace(trace: dict[str, Any]) -> list[dict[str, Any]]:
    """Evidence cards of successful tool calls in a trace."""
    cards = [
        ev["card"]
        for ev in trace["events"]
        if ev["kind"] == "tool_card" and ev["card"].get("error") is None
    ]
    return cards


def _tool_labels(cards: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """First label each tool pointed to in a case."""
    out: dict[str, dict[str, Any]] = {}
    for card in cards:
        tool = card["tool"]
        if tool not in out and tool != "finish":
            out[tool] = {"label": None, "basis": "run outcome"}
    return out


def _rank1_labels(ctx: ToolContext) -> dict[str, str]:
    """Rank-1 label of each encoder and of their fusion."""
    tops: dict[str, list[str]] = {}
    out: dict[str, str] = {}
    for sp in ENCODERS:
        ranks = space_query_ranks(ctx, sp)
        if ranks is None:
            continue
        ordered = sorted(ranks, key=ranks.get)
        tops[sp] = ordered
        if ordered:
            out[sp] = ctx.labels[ordered[0]]
    if len(tops) == 3:
        best = _rrf_top_case(tops)
        if best and best in ctx.labels:
            out["rrf"] = ctx.labels[best]
    return out


def query_signature(ctx: ToolContext) -> dict[str, Any]:
    """Compute label-free neighbourhood signature for a query."""
    spaces = [s for s in ENCODERS if s in ctx.vectors]
    profs = {s: profile(ctx, s) for s in spaces}
    views = {s: query_view(ctx, profs[s], "query") for s in spaces}
    enc = {
        s: strict_majority(view_counts(profs[s], views[s], K_TOP))
        for s in spaces
    }
    sig = signature(profs["titan"], views["titan"], enc)
    return sig


def outcome_fields(
    truth: str,
    ranked: list[str],
    e0: list[str],
    labels: dict[str, str],
) -> dict[str, Any]:
    """Compute confirmation outcome fields for a finished case."""
    fin = [labels[s] for s in ranked]
    st = [labels[s] for s in e0]
    top1 = fin[0] == truth
    e0_top1 = st[0] == truth
    in_fin = truth in fin
    in_e0 = truth in st
    better = (top1 and not e0_top1) or (in_fin and not in_e0)
    worse = (e0_top1 and not top1) or (in_e0 and not in_fin)
    if list(ranked) == list(e0):
        effect = "unchanged"
    elif better and not worse:
        effect = "helped"
    elif worse and not better:
        effect = "hurt"
    else:
        effect = "neutral"
    out = {
        "top1_correct": top1,
        "true_in_final": in_fin,
        "e0_top1_correct": e0_top1,
        "true_in_e0": in_e0,
        "edit_effect": effect,
    }
    return out


def _process_detail(
    ctx: ToolContext,
    trace: dict[str, Any],
    cards: list[dict[str, Any]],
    ins: dict[str, Any],
    ranked: list[str],
) -> dict[str, Any]:
    """How the agent's final list differs from the start list."""
    from aps.agent.tools.finish import start_list_ids

    labels = ctx.labels
    e0 = start_list_ids(ctx, len(ranked)) or []
    fin_card = next((c for c in cards if c["tool"] == "finish"), None) or {}
    reasons = (fin_card.get("args") or {}).get("reasons") or {}
    table = None
    for card in cards:
        res = card.get("result") or {}
        if card["tool"] == "search" and res.get("label_table"):
            table = [
                {
                    "label": r["label"],
                    "weight": r["weight"],
                    "encoders_majority": r["encoders_majority_k10"],
                }
                for r in res["label_table"][:4]
            ]
            break
    eo: list[dict[str, Any]] = []
    for card in cards:
        res = card.get("result") or {}
        if card["tool"] == "expert_opinion" and res.get("combined"):
            cb = res["combined"]
            eo.append(
                {
                    "pair": list(res.get("pair") or []),
                    "favours": cb.get("favours"),
                    "lr": cb.get("lr"),
                    "n_counted": cb.get("n_counted"),
                }
            )
    out = {
        "e0": [[s, labels[s]] for s in e0],
        "listed": [
            {
                "id": s,
                "label": labels[s],
                "reason": _clip_text((reasons.get(s) or {}).get("text"), 160),
            }
            for s in ranked
        ],
        "added": [[s, labels[s]] for s in ranked if s not in e0],
        "removed": [[s, labels[s]] for s in e0 if s not in ranked],
        "stop_reason": _clip_text(
            (fin_card.get("args") or {}).get("stop_reason"), 200
        ),
        "supported": [e["label"] for e in supported_labels(ctx)[:3]],
        "encoder_majority": dict(
            ((ins.get("encoders") or {}).get("majority_k10")) or {}
        ),
        "rank1_labels": _rank1_labels(ctx),
        "label_table": table,
        "expert_opinion": eo,
        "n_turns": sum(1 for e in trace["events"] if e["kind"] == "reply"),
    }
    return out


def _record_process(
    trace: dict[str, Any],
    query_id: str,
    ctx: ToolContext,
    bank_label_map: dict[str, str],
) -> dict[str, Any] | None:
    """Memory record of a finished case, without true labels."""
    if trace.get("outcome") != "FINISHED" or not trace.get("ranked"):
        return None
    stop = str(trace.get("stop_cause") or "")
    coherent = stop == "coherent_route"
    if stop != "finish" and not coherent:
        return None
    final = _majority_class(trace["ranked"], bank_label_map, 5)
    cards = _cards_from_trace(trace)
    ins = inspect_query(ctx, {"anchor": "query", "centering": "bank"})
    seq: list[str] = []
    for card in cards:
        if card["tool"] != "finish" and card["tool"] not in seq:
            seq.append(card["tool"])
    top = list(ins["neighbourhood"][1]["counts"])[:2]
    pair = top if len(top) == 2 else None
    decisive = None
    src = next((c for c in cards if c["tool"] == "expert_opinion"), None)
    if src and final:
        rows = [
            r
            for r in (src.get("result") or {}).get("rows") or []
            if r.get("points_to") == final and r.get("bank")
        ]
        if rows:
            best_row = max(
                rows,
                key=lambda r: (r["bank"].get("d") or 0, r["question_id"]),
            )
            decisive = best_row["question_id"]
    pid = (ctx.query_meta or {}).get("patient_id")
    out: dict[str, Any] = {
        "query_id": query_id,
        "patient_id": pid if pid and pid != query_id else None,
        "signature": query_signature(ctx),
        "state": ins["state"],
        "pair": pair,
        "tools": seq,
        "strategy": ">".join(seq) or "finish-only",
        "decisive_question": decisive,
        "final_label": final,
        "tool_labels": _tool_labels(cards),
        "kind": "online",
    }
    if coherent:
        ranked = list(trace["ranked"])
        detail = _process_detail(ctx, trace, cards, ins, ranked)
        detail["stop_reason"] = "coherent_route"
        out.update(detail)
    return out


def _enrich_record(cfg: Config, rec: dict[str, Any]) -> dict[str, Any]:
    """Add true and predicted families to a memory record."""
    fmap = load_family_map(cfg)
    out = dict(rec)
    truth = out.get("true_label")
    if truth:
        out["true_family"] = display_name(fmap, truth)
        if fmap.get("secondary"):
            sec = display_name(fmap, truth, secondary=True)
            if sec is not None:
                out["true_family_secondary"] = sec
    if out.get("supported"):
        out["supported_families"] = {
            lab: display_name(fmap, bare_label(lab)) for lab in out["supported"]
        }
    if out.get("listed"):
        listed: list[dict[str, Any]] = []
        for item in out["listed"]:
            it = dict(item)
            lab = bare_label(it.get("label") or "")
            fam = display_name(fmap, lab)
            if fam is not None:
                it["family"] = fam
            listed.append(it)
        out["listed"] = listed
    if out.get("e0"):
        out["e0_families"] = [
            display_name(fmap, bare_label(lab)) for _, lab in out["e0"]
        ]
    if out.get("added"):
        out["added_families"] = [
            display_name(fmap, bare_label(lab)) for _, lab in out["added"]
        ]
    if out.get("removed"):
        out["removed_families"] = [
            display_name(fmap, bare_label(lab)) for _, lab in out["removed"]
        ]
    return out


def finalize_memory(
    *,
    step: int,
    run_dir: Path | str,
    root: Path | str,
    batch_ids: list[str],
    truth: dict[str, str],
    memory_in: Path | str | None,
    memory_out: Path | str,
    dataset: str = "bracs",
    view: str = "fine",
    knowledge_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Confirm batch process records with truth and write next memory file."""
    from aps.agent.tools.finish import start_list_ids

    run_path = Path(run_dir)
    root_path = Path(root)
    out_path = Path(memory_out)
    map_path = run_path / "mapping.json"
    mapping = json.loads(map_path.read_text(encoding="utf-8"))
    inv = {qid: oid for oid, qid in mapping.items()}
    cfg = Config(
        datasets_root=root_path,
        dataset=dataset,
        view=view,
        layout_engine=False,
        knowledge_dir=Path(knowledge_dir) if knowledge_dir else None,
    )
    bank = open_bank(cfg)
    bank_label_map = {
        r["slide_id"]: label_of(cfg, r)
        for r in bank.bank_rows
        if r["dataset_id"] == dataset
    }
    if memory_in and Path(memory_in).is_file():
        mem = load_memory_doc(Path(memory_in), cfg)
        records = list(mem.get("records") or [])
    else:
        mem = online_only_memory(cfg)
        records = []
    by_id = {r["query_id"]: r for r in records}
    added: list[str] = []
    skipped: list[dict[str, Any]] = []
    for qid in batch_ids:
        oid = inv.get(qid)
        if oid is None:
            skipped.append({"query_id": qid, "reason": "not in mapping"})
            continue
        case_path = run_path / "cases" / f"{oid}.json"
        if not case_path.is_file():
            skipped.append({"query_id": qid, "reason": "missing cases file"})
            continue
        trace = json.loads(case_path.read_text(encoding="utf-8"))
        elig = eligible_bank(bank, qid)
        ids = [r["slide_id"] for r in elig]
        labels = {r["slide_id"]: label_of(cfg, r) for r in elig}
        meta = {r["slide_id"]: row_meta(r) for r in elig}
        q_row = bank.slides.get(qid, {"slide_id": qid})
        vectors = {
            sp: (
                np.stack([bank.vectors[sp][sid] for sid in ids]),
                bank.vectors[sp][qid],
            )
            for sp in ENCODERS
        }
        ctx = ToolContext(
            cfg=cfg,
            query_id=qid,
            opaque_id=opaque_id(cfg, qid),
            ids=ids,
            labels=labels,
            vectors=vectors,
            n_classes=len(set(labels.values())),
            meta=meta,
            query_meta=row_meta(q_row),
        )
        rec = _record_process(trace, qid, ctx, bank_label_map)
        if rec is None:
            skipped.append({"query_id": qid, "reason": "skipped"})
            continue
        if "e0" not in rec:
            cards = _cards_from_trace(trace)
            ins = inspect_query(ctx, {"anchor": "query", "centering": "bank"})
            ranked = list(trace["ranked"])
            detail = _process_detail(ctx, trace, cards, ins, ranked)
            if str(trace.get("stop_cause") or "") == "coherent_route":
                detail["stop_reason"] = "coherent_route"
            rec.update(detail)
        ranked = list(trace["ranked"])
        e0_list = [s for s, _ in rec.get("e0") or []]
        if not e0_list:
            e0_list = start_list_ids(ctx, len(ranked)) or []
        if qid not in truth:
            skipped.append({"query_id": qid, "reason": "missing truth"})
            continue
        rec.update(
            {
                "true_label": truth[qid],
                "correct": rec.get("final_label") == truth[qid],
                **outcome_fields(truth[qid], ranked, e0_list, ctx.labels),
                "kind": "online-confirmed",
            }
        )
        maj = rec.get("encoder_majority") or {}
        if maj:
            rec["encoder_right"] = {
                s: lab == truth[qid] for s, lab in maj.items()
            }
        r1 = rec.get("rank1_labels") or {}
        if r1:
            rec["rank1_right"] = {s: lab == truth[qid] for s, lab in r1.items()}
        rec = _enrich_record(cfg, rec)
        by_id[qid] = rec
        added.append(qid)
    new_records = sorted(by_id.values(), key=lambda r: r["query_id"])
    out = dict(mem)
    out["schema"] = SCHEMA
    out["dataset"] = dataset
    out["view"] = view
    out["records"] = new_records
    out["n_records"] = len(new_records)
    out["sha256"] = _records_sha256(new_records)
    out["source_run"] = str(run_path)
    out["growing_bank_step"] = step
    out["family_aware"] = True
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(out, indent=1, sort_keys=True),
        encoding="utf-8",
    )
    summary = {
        "step": step,
        "memory_out": str(out_path),
        "n_records": len(new_records),
        "added": added,
        "skipped": skipped,
        "sha256": out["sha256"],
    }
    return summary


def maybe_grow(
    cfg: Config,
    run_dir: Path,
    trace: dict[str, Any],
    query_id: str,
    ctx: ToolContext,
) -> bool:
    """Append a process-only online record to experience-online.json."""
    if "experience" in (cfg.disabled_tools or ()):
        return False
    bank_label_map = dict(ctx.labels)
    rec = _record_process(trace, query_id, ctx, bank_label_map)
    if rec is None:
        return False
    path = Path(run_dir) / ONLINE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        doc = json.loads(path.read_text(encoding="utf-8"))
    else:
        doc = {
            "schema": ONLINE_SCHEMA,
            "dataset": cfg.dataset,
            "view": cfg.view,
            "updated": None,
            "records": [],
            "sha256": _records_sha256([]),
        }
    recs = [r for r in doc["records"] if r["query_id"] != rec["query_id"]]
    recs.append(rec)
    recs.sort(key=lambda r: r["query_id"])
    doc["records"] = recs
    doc["sha256"] = _records_sha256(recs)
    doc["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    doc["n_records"] = len(recs)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8")
    return True


def _signature_vector(sig: dict[str, Any]) -> np.ndarray:
    """Signature features as a vector, NaN where missing."""
    vals = [np.nan if sig.get(f) is None else float(sig[f]) for f in FEATURES]
    return np.array(vals, dtype=np.float64)


def _is_usable_record(ctx: ToolContext, rec: dict[str, Any]) -> bool:
    """False for records of the query itself or its patient."""
    if rec["query_id"] in (ctx.query_id, ctx.opaque_id):
        return False
    pid = (ctx.query_meta or {}).get("patient_id")
    return not (pid and rec.get("patient_id") == pid)


def _compact_case(rec: dict[str, Any], distance: float) -> dict[str, Any]:
    """Short view of a past case for the experience card."""
    out: dict[str, Any] = {
        "case_id": rec["query_id"],
        "distance": round4(distance),
        "true_label": rec.get("true_label"),
        "strategy": rec.get("strategy"),
        "correct": rec.get("correct"),
        "edit_effect": rec.get("edit_effect"),
        "encoder_right": rec.get("encoder_right"),
    }
    if out["true_label"] is not None and rec.get("true_family"):
        out["true_label"] = format_label(
            str(out["true_label"]), rec.get("true_family")
        )
    keep = ("case_id", "distance", "correct")
    filtered = {
        k: out[k]
        for k in CASE_FIELDS
        if k in out and (out[k] is not None or k in keep)
    }
    return filtered


def _reliability_view(mem: dict[str, Any], labels: list[str]) -> dict[str, Any]:
    """Recorded encoder reliability for the labels in play."""
    rel = mem.get("encoder_reliability")
    if not rel:
        return {"note": "encoder reliability not recorded"}
    by_lab = rel.get("by_label") or {}
    return {
        "overall": rel.get("overall"),
        "labels_in_play": {lab: by_lab[lab] for lab in labels if lab in by_lab},
    }


def _labels_in_play(ctx: ToolContext, top: int = 3) -> list[str]:
    """Most frequent labels among the query's TITAN neighbours."""
    prof = profile(ctx, "titan")
    qv = query_view(ctx, prof, "query")
    counts = view_counts(prof, qv, K_TOP)
    order = np.argsort(-counts, kind="stable")[:top]
    return [prof.classes[c] for c in order if counts[c] > 0]


def run(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Query trajectory memory for similar past neighbourhoods."""
    mem = ctx.experience
    if not mem or (
        len(mem.get("records") or []) == 0
        and int(mem.get("online_records") or 0) == 0
    ):
        return {
            "matched": 0,
            "note": "no memory yet",
            "hint": "Memory is empty and fills after each confirmed batch.",
        }
    m = int(args.get("m", DEFAULT_RECALL_COUNT))
    pair = args.get("pair")
    if pair:
        pair = [bare_label(x) for x in pair]
    recs = [r for r in mem["records"] if _is_usable_record(ctx, r)]
    if pair:
        recs = [
            r for r in recs if r.get("pair") and set(r["pair"]) == set(pair)
        ]
    in_play = list(pair) if pair else _labels_in_play(ctx)
    if not recs:
        return {
            "matched": 0,
            "pair": pair,
            "note": "no earlier run matches",
            "encoder_reliability": _reliability_view(mem, in_play),
        }
    sig = query_signature(ctx)
    mat = np.stack([_signature_vector(r["signature"]) for r in recs])
    mu = np.nanmean(mat, axis=0)
    sd = np.nanstd(mat, axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    z_mat = np.nan_to_num((mat - mu) / sd)
    z_q = np.nan_to_num((_signature_vector(sig) - mu) / sd)
    dist = np.sqrt(((z_mat - z_q) ** 2).sum(axis=1) / len(FEATURES))
    order = sorted(
        range(len(recs)),
        key=lambda i: (round(float(dist[i]), 9), recs[i]["query_id"]),
    )[:m]
    near = [recs[i] for i in order]
    bank = [r for r in near if "correct" in r]
    online = [r for r in near if "correct" not in r]
    strategies: dict[str, dict[str, Any]] = {}
    for rec in near:
        st_name = rec["strategy"]
        entry = strategies.setdefault(
            st_name,
            {
                "strategy": st_name,
                "runs": 0,
                "bank_runs": 0,
                "online_runs": 0,
                "correct": 0,
            },
        )
        entry["runs"] += 1
        if "correct" in rec:
            entry["bank_runs"] += 1
            entry["correct"] += int(bool(rec["correct"]))
        else:
            entry["online_runs"] += 1
    strat_list = sorted(
        strategies.values(),
        key=lambda s: (-s["runs"], s["strategy"]),
    )
    for item in strat_list:
        item["success"] = (
            f"{item['correct']}/{item['bank_runs']}"
            if item["bank_runs"]
            else None
        )
    base: dict[str, Any] = {
        "encoder_reliability": _reliability_view(mem, in_play),
        "matched": len(near),
        "pair": pair,
        "signature": sig,
        "max_signature_distance": round4(float(dist[order[-1]])),
        "states": sorted({"+".join(r.get("state", [])) for r in near}),
        "strategies": strat_list[:MAX_STRATEGIES],
        "accuracy_of_matched_runs": (
            f"{sum(bool(r['correct']) for r in bank)}/{len(bank)}"
            if bank
            else None
        ),
        "online_matched": len(online),
    }
    cands = [
        _compact_case(r, float(dist[i]))
        for i, r in zip(order, near)
        if "correct" in r
    ]
    kept: list[dict[str, Any]] = []
    for case in cands:
        trial = {"cases": kept + [case], **base}
        if len(canonical(trial)) > PAYLOAD_CAP:
            break
        kept.append(case)
    out = {"cases": kept, **base}
    if len(kept) < len(cands):
        out["payload_note"] = (
            f"dropped {len(cands) - len(kept)} of {len(cands)} cases"
        )
    return out
