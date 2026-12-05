from __future__ import annotations

from typing import Any

from aps.agent.tools import ToolContext, ToolError
from aps.config import knowledge_dataset, paths
from aps.retrieval.bank import bare_label, display_name, load_family_map
from aps.retrieval.knowledge import KnowledgeBase, load_kb
from aps.retrieval.neighbourhood import annotate_row

KIND_PROVENANCE: dict[str, str] = {
    "kb_report": "template",
    "path_report": "patient_report",
    "llava": "generated",
    "clinical": "source_data",
    "roi": "source_data",
}


def provenance_of(kind: str) -> str:
    """Return provenance tag for a bank document kind."""
    for prefix, prov in KIND_PROVENANCE.items():
        if kind == prefix or kind.startswith(f"{prefix}_"):
            return prov
    raise ToolError(
        "unknown_document_kind",
        f"document kind {kind!r} has no provenance mapping",
    )


def _labels_in_text(text: str, labels: list[str]) -> list[str]:
    """Labels named in text, longest names first."""
    blob = (text or "").lower()
    hits: list[str] = []
    ordered = sorted(labels, key=lambda lab: (-len(lab), lab))
    for lab in ordered:
        if lab and lab.lower() in blob:
            hits.append(lab)
    return hits


def _annotate_passages(
    ctx: ToolContext,
    text: str,
    passages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Tag passages with the labels and families they mention."""
    fmap = load_family_map(ctx.cfg)
    known = list(fmap["primary"].keys())
    matched = _labels_in_text(text, known)
    sorted_bank_labels = sorted(set(ctx.labels.values()))
    matched += [
        lab
        for lab in _labels_in_text(text, sorted_bank_labels)
        if lab in fmap["primary"]
    ]
    seen: set[str] = set()
    ordered: list[str] = []
    for lab in matched:
        if lab not in seen:
            seen.add(lab)
            ordered.append(lab)
    primary_lab = ordered[0] if ordered else None
    fam = display_name(fmap, primary_lab) if primary_lab else None
    out: list[dict[str, Any]] = []
    for passage in passages:
        row = dict(passage)
        if fam:
            row["family"] = fam
            body = row.get("text") or ""
            if not body.lower().startswith("family:"):
                row["text"] = f"family: {fam}\n{body}"
        out.append(row)
    return out


def _get_kb(ctx: ToolContext) -> KnowledgeBase:
    """Knowledge base for the configured knowledge folder."""
    kb = load_kb(str(paths(ctx.cfg).knowledge_dir))
    return kb


def run(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Retrieve approved knowledge passages or bank case documents."""
    kind = args["kind"]
    if kind == "knowledge":
        limit = args.get("limit", 3)
        if ctx.knowledge_fn is not None:
            dataset = getattr(ctx.cfg, "dataset", "")
            res = ctx.knowledge_fn(args["text"], dataset, limit)
        else:
            kb = _get_kb(ctx)
            dataset = knowledge_dataset(ctx.cfg)
            res = kb.retrieve_passages(args["text"], dataset, k=limit)
        raw_passages = (
            res.get("passages", [])
            if isinstance(res, dict) and "passages" in res
            else res
        )
        passages = _annotate_passages(ctx, args["text"], list(raw_passages))
        return {"kind": "knowledge", "passages": passages}
    if kind == "cases":
        bank_ids = set(ctx.ids)
        for sid in args["ids"]:
            bad = sid in (ctx.query_id, getattr(ctx, "opaque_id", None))
            if sid not in bank_ids or bad:
                raise ToolError(
                    "not_a_bank_case",
                    f"{sid!r} is not an eligible bank slide id",
                )
        documents: list[dict[str, Any]] = []
        for sid in args["ids"]:
            raw_docs = ctx.documents.get(sid, [])
            docs = [
                {
                    "kind": d["kind"],
                    "provenance": provenance_of(d["kind"]),
                    "text": d["text"],
                    "flags": d.get("flags", {}),
                }
                for d in raw_docs
            ]
            row = annotate_row(
                ctx,
                {
                    "slide_id": sid,
                    "label": bare_label(ctx.labels.get(sid, "")),
                    "docs": docs,
                },
            )
            documents.append(row)
        return {"kind": "cases", "documents": documents}
    raise ToolError("bad_arguments", f"unknown rag kind: {kind!r}")
