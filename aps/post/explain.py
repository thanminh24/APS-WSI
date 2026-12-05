from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

from aps.agent.card import canonical
from aps.config import PROMPTS_DIR, Config, knowledge_dataset, paths
from aps.post.verify import (
    audit_case,
    card_index,
    check_claims,
    fallback_failing_claims,
    grade_claims,
    knowledge_claim,
)
from aps.retrieval.bank import Bank, bare_label, eligible_bank
from aps.retrieval.knowledge import KnowledgeBase, load_kb

EXPLAIN_PROMPT_PATH = PROMPTS_DIR / "explain.md"
TOOL_PROVENANCE: dict[str, str] = {
    "start": "retrieval",
    "search": "retrieval",
    "vet": "computed",
    "expert_opinion": "generated",
    "experience": "dev_memory",
}
MAX_REWRITES = 2
EXPLAIN_TIMEOUT = 300.0
REWRITE_PROMPT = (
    "Your explanation failed these checks:\n{problems}\n"
    "Rewrite the whole explanation so every claim passes. "
    "Do not put card ids such as E0 or K1 in the claim text; "
    "name case ids and labels instead. "
    "Answer with the same JSON format only."
)


class ListChangedError(RuntimeError):
    """Raised if post-processing ever alters the sealed ranked list."""


def explain_prompt_text() -> str:
    """Read the explainer system prompt from aps/prompts/explain.md."""
    text = EXPLAIN_PROMPT_PATH.read_text(encoding="utf-8")
    return text


def explain_prompt_hash() -> str:
    """Return the SHA-256 hex digest of the explainer prompt."""
    digest = hashlib.sha256(explain_prompt_text().encode("utf-8")).hexdigest()
    return digest


def _sha256_of(obj: Any) -> str:
    """SHA-256 of an object as canonical JSON."""
    digest = hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()
    return digest


def card_provenance(card: dict[str, Any]) -> list[str]:
    """Return provenance tags for a tool card."""
    tool = card["tool"]
    if tool in TOOL_PROVENANCE:
        return [TOOL_PROVENANCE[tool]]
    res = card.get("result") or {}
    if res.get("kind") == "knowledge":
        return ["knowledge"]
    provs = sorted(
        {
            d["provenance"]
            for doc in res.get("documents") or []
            for d in doc.get("docs") or []
            if d.get("provenance")
        }
    )
    return provs or ["template"]


def knowledge_cards(
    listed: list[dict[str, Any]],
    kb: KnowledgeBase | None,
    kb_dataset: str,
) -> list[dict[str, Any]]:
    """Reference passages on how the labels in the list relate to each other."""
    labels = [row["label"] for row in listed if row.get("label")]
    if kb is None or not labels:
        return []
    lead = labels[0]
    others = list(dict.fromkeys(lab for lab in labels if lab != lead))
    pairs = [(lead, other, False) for other in others or [lead]]
    pairs += [
        (a, b, True) for i, a in enumerate(others) for b in others[i + 1 :]
    ]
    cards: list[dict[str, Any]] = []
    for first, other, joint in pairs:
        passages = kb.pair_passages(kb_dataset, first, other, joint_only=joint)
        if not passages:
            continue
        result = {
            "kind": "knowledge",
            "pair": [first, other],
            "passages": [
                {
                    "text": p["text"],
                    "source_id": p["source_id"],
                    "locator": p["locator"],
                }
                for p in passages
            ],
        }
        cards.append(
            {
                "id": f"K{len(cards) + 1}",
                "tool": "rag",
                "args": {"kind": "knowledge", "pair": [first, other]},
                "result": result,
                "hash": _sha256_of(result),
                "provenance": ["knowledge"],
            }
        )
    return cards


def build_bundle(
    trace_doc: dict[str, Any],
    result_doc: dict[str, Any],
    oid: str,
    audit: dict[str, Any],
    kb: KnowledgeBase | None = None,
    kb_dataset: str = "",
) -> dict[str, Any]:
    """Build the evidence bundle: listed rows, cited cards, reference notes."""
    idx = card_index(trace_doc)
    cited_ids: list[str] = []
    for row in result_doc.get("ranked") or []:
        for cid in row.get("evidence") or []:
            if cid not in cited_ids and cid in idx:
                cited_ids.append(cid)
    cited_ids.sort(key=lambda cid: idx[cid][0])
    cards = [
        {
            "id": cid,
            "tool": idx[cid][1]["tool"],
            "args": idx[cid][1]["args"],
            "result": idx[cid][1]["result"],
            "hash": idx[cid][1]["hash"],
            "provenance": card_provenance(idx[cid][1]),
        }
        for cid in cited_ids
    ]
    row_labels = audit.get("row_labels") or {}
    listed: list[dict[str, Any]] = []
    for row in result_doc.get("ranked") or []:
        item: dict[str, Any] = {
            "rank": row["rank"],
            "slide_id": row["slide_id"],
            "cites": list(row.get("evidence") or []),
        }
        if row_labels.get(row["slide_id"]):
            item["label"] = row_labels[row["slide_id"]]
        listed.append(item)
    flagged = [
        {"row": c["row"], "check": c["check"], "detail": c["detail"]}
        for c in audit.get("checks") or []
        if c["status"] == "fail" and c["severity"] == "flag"
    ]
    body = {
        "query": oid,
        "view": audit["view"],
        "dataset": audit["dataset"],
        "view_labels": audit["view_labels"],
        "list": listed,
        "cards": cards + knowledge_cards(listed, kb, kb_dataset),
        "audit": {"verdict": audit["verdict"], "flagged": flagged},
    }
    out = {"schema": "post-bundle/1", "bundle_hash": _sha256_of(body), **body}
    return out


def _bundle_payload(bundle: dict[str, Any]) -> dict[str, Any]:
    """The bundle fields sent to the explainer."""
    keys = ("query", "view", "view_labels", "list", "cards", "audit")
    out = {k: bundle[k] for k in keys}
    return out


def _cases_by_id(bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every case row in the bundle's cards, by slide id."""
    by_id: dict[str, dict[str, Any]] = {}
    for card in bundle.get("cards") or []:
        res = card.get("result") or {}
        for key in ("fused_rows", "rows", "arranged_list"):
            for row in res.get(key) or []:
                sid = row.get("slide_id") if isinstance(row, dict) else None
                if sid:
                    by_id.setdefault(sid, {}).update(
                        {k: v for k, v in row.items() if v is not None}
                    )
    for row in bundle.get("list") or []:
        sid = row.get("slide_id")
        if sid and row.get("label"):
            by_id.setdefault(sid, {})["label"] = row["label"]
    return by_id


def template_claims(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Build deterministic fallback claims strictly from bundle facts."""
    claims: list[dict[str, Any]] = []
    cards = {c["id"]: c for c in bundle.get("cards") or []}
    listed = bundle.get("list") or []
    e0 = cards.get("E0")
    search = next((c for c in cards.values() if c["tool"] == "search"), None)
    vet = next((c for c in cards.values() if c["tool"] == "vet"), None)
    expert = next(
        (c for c in cards.values() if c["tool"] == "expert_opinion"),
        None,
    )
    by_id = _cases_by_id(bundle)
    fams: list[str] = []
    for row in listed:
        info = by_id.get(row["slide_id"]) or {}
        fam = str(info.get("family") or info.get("label") or "").strip()
        if fam:
            fams.append(fam)
    if fams:
        top_fam, count = Counter(fams).most_common(1)[0]
        lead = listed[0]["slide_id"] if listed else "the lead case"
        lead_lab = str((by_id.get(lead) or {}).get("label") or "its bank label")
        cite = [
            cid
            for cid in ((e0 or {}).get("id"), (search or {}).get("id"))
            if cid
        ]
        claims.append(
            {
                "text": (
                    f"The similar cases lean toward {top_fam} "
                    f"({count} of {len(fams)} listed), with {lead} "
                    f"({lead_lab}) as the lead."
                ),
                "cards": cite,
                "subject": "query",
                "type": "retrieval",
            }
        )
    if vet:
        pc = (vet.get("result") or {}).get("purity_contrast") or {}
        fav = pc.get("favoured")
        pur = pc.get("favoured_purity")
        if fav is not None and pur is not None:
            claims.append(
                {
                    "text": (
                        "Among the nearest bank cases, "
                        f"{bare_label(fav)} is the most consistent label "
                        f"(agreement {pur})."
                    ),
                    "cards": [vet["id"]],
                    "subject": "query",
                    "type": "retrieval",
                }
            )
    if expert:
        comb = (expert.get("result") or {}).get("combined") or {}
        lr = comb.get("lr") if isinstance(comb, dict) else None
        if lr is None or lr == 1.0:
            claims.append(
                {
                    "text": (
                        "Model-generated morphology evidence was not decisive "
                        "for one label."
                    ),
                    "cards": [expert["id"]],
                    "subject": "query",
                    "type": "limitation",
                }
            )
    for card in cards.values():
        if card["tool"] == "rag" and (card.get("result") or {}).get("pair"):
            claims.append(knowledge_claim(card))
    if not expert and not any(
        c["tool"] == "expert_opinion" for c in cards.values()
    ):
        claims.append(
            {
                "text": "No morphology evidence was cited for this list.",
                "cards": [],
                "subject": "query",
                "type": "limitation",
            }
        )
    return claims[:6]


def parse_claims(content: str | None) -> list[dict[str, Any]] | None:
    """Extract the first JSON claim list from an explainer reply."""
    if not content:
        return None
    dec = json.JSONDecoder()
    for idx, ch in enumerate(content):
        if ch in "{[":
            try:
                obj, _ = dec.raw_decode(content[idx:])
            except ValueError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("claims"), list):
                return obj["claims"]
            if isinstance(obj, list) and all(
                isinstance(item, dict) for item in obj
            ):
                return obj
    return None


def _problems_text(res: dict[str, Any]) -> str:
    """Rule-check problems as a bullet list for a rewrite."""
    lines = list(res.get("case") or [])
    for idx, probs in enumerate(res.get("claims") or []):
        for prob in probs:
            lines.append(f"claim {idx + 1}: {prob}")
    body = "\n".join(f"- {line}" for line in lines)
    return body or "- the reply holds no JSON claim list"


def report_text(
    bundle: dict[str, Any],
    claims: list[dict[str, Any]],
) -> str:
    """Format a plain-text pathology explanation report."""
    by_id = _cases_by_id(bundle)
    lines = [
        "EXPLAIN REPORT",
        f"Query: {bundle.get('query')}",
        f"View: {bundle.get('view')}",
        f"Audit: {(bundle.get('audit') or {}).get('verdict') or 'pending'}",
        "",
        "SIMILAR CASES",
    ]
    for row in bundle.get("list") or []:
        info = by_id.get(row["slide_id"]) or {}
        lab = row.get("label") or info.get("label") or "label unknown"
        fam = info.get("family") or "family unknown"
        lines.append(f"{row['rank']}. {row['slide_id']} - {lab} ({fam})")
    lean: list[str] = []
    weigh: list[str] = []
    notice: list[str] = []
    other: list[str] = []
    for claim in claims:
        txt = claim.get("text") or ""
        low = txt.lower()
        if claim.get("type") == "limitation":
            notice.append(txt)
        elif low.startswith("weigh more"):
            weigh.append(txt)
        elif "lean toward" in low or low.startswith("the similar cases lean"):
            lean.append(txt)
        else:
            other.append(txt)
    lines.extend(["", "FAMILY LEAN"])
    lines.extend(lean or other[:1] or ["Not stated from the cited evidence."])
    lines.extend(["", "WEIGH MORE"])
    lines.extend(weigh or other[1:2] or ["Not stated from the cited evidence."])
    lines.extend(["", "NOTICE ALSO"])
    lines.extend(notice or ["None beyond the list above."])
    lines.extend(
        ["", "Note: similarity evidence only; not a diagnosis of the query."]
    )
    out = "\n".join(lines) + "\n"
    return out


def explain(
    bundle: dict[str, Any],
    transport: Any,
    bank_ids: set[str],
    *,
    model: str | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    """Draft, rule-check, rewrite, and per-statement fallback claims."""
    base: dict[str, Any] = {
        "schema": "post-explain/1",
        "query": bundle["query"],
        "inputs": {
            "bundle": bundle["bundle_hash"],
            "prompt": explain_prompt_hash(),
            "provider": provider,
            "model": model,
        },
        "attempts": [],
        "rewrites": 0,
        "fallback_indices": [],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
    }
    defaults = template_claims(bundle)
    if transport is None:
        return {
            **base,
            "status": "template",
            "claims": defaults,
            "report_text": report_text(bundle, defaults),
            "error": None,
        }
    messages = [
        {"role": "system", "content": explain_prompt_text()},
        {"role": "user", "content": canonical(_bundle_payload(bundle))},
    ]
    last_claims: list[dict[str, Any]] | None = None
    last_res: dict[str, Any] = {"ok": False, "case": [], "claims": []}
    for attempt in range(MAX_REWRITES + 1):
        try:
            reply = transport.chat(messages, [], EXPLAIN_TIMEOUT)
        except Exception as exc:
            return {
                **base,
                "status": "explain_failed",
                "claims": defaults,
                "report_text": report_text(bundle, defaults),
                "error": f"{type(exc).__name__}: {str(exc)[:200]}",
            }
        for key in base["usage"]:
            base["usage"][key] += (reply.usage or {}).get(key) or 0
        parsed = parse_claims(reply.content)
        res = (
            check_claims(parsed, bundle, bank_ids)
            if parsed is not None
            else {
                "ok": False,
                "case": ["the reply holds no JSON claim list"],
                "claims": [],
            }
        )
        base["attempts"].append(
            {
                "content": reply.content,
                "usage": reply.usage,
                "cached": reply.cached,
                "check": res,
            }
        )
        last_claims = parsed
        last_res = res
        if res["ok"] and parsed is not None:
            return {
                **base,
                "status": "ok",
                "rewrites": attempt,
                "claims": parsed,
                "report_text": report_text(bundle, parsed),
                "error": None,
            }
        messages.extend(
            [
                {"role": "assistant", "content": reply.content or ""},
                {
                    "role": "user",
                    "content": REWRITE_PROMPT.format(
                        problems=_problems_text(res)
                    ),
                },
            ]
        )
    merged, replaced = fallback_failing_claims(
        last_claims, last_res, bundle, defaults
    )
    return {
        **base,
        "status": "partial_fallback" if last_claims else "template_fallback",
        "rewrites": MAX_REWRITES,
        "fallback_indices": replaced,
        "claims": merged,
        "report_text": report_text(bundle, merged),
        "error": None,
    }


def run_post(
    cfg: Config,
    bank: Bank,
    run_dir: Path,
    oid: str,
    *,
    explain_transport: Any = None,
    grade_transport: Any = None,
    model: str | None = None,
    provider: str | None = None,
    out_dir: Path | None = None,
    post_name: str | None = None,
) -> dict[str, Any]:
    """Run explain and verify on one case and write post/<id>.json."""
    root = Path(run_dir)
    res_path = root / "results" / f"{oid}.json"
    trace_path = root / "cases" / f"{oid}.json"
    res_bytes_before = res_path.read_bytes()
    result_doc = json.loads(res_bytes_before.decode("utf-8"))
    trace_doc = json.loads(trace_path.read_text(encoding="utf-8"))
    mapping = json.loads((root / "mapping.json").read_text(encoding="utf-8"))
    qid = mapping[oid]
    ranked_before = [r["slide_id"] for r in result_doc.get("ranked") or []]
    audit = audit_case(cfg, bank, trace_doc, result_doc, qid, oid)
    bundle = build_bundle(
        trace_doc,
        result_doc,
        oid,
        audit,
        kb=load_kb(str(paths(cfg).knowledge_dir)),
        kb_dataset=knowledge_dataset(cfg),
    )
    bank_ids = {r["slide_id"] for r in eligible_bank(bank, qid)}
    explanation = explain(
        bundle,
        explain_transport,
        bank_ids,
        model=model,
        provider=provider,
    )
    post_checks = check_claims(explanation["claims"], bundle, bank_ids)
    grade = grade_claims(
        explanation,
        bundle,
        post_checks["claims"],
        grade_transport,
        model=model,
        provider=provider,
    )
    doc = {
        "schema": "post-case/1",
        "oid": oid,
        "dataset": cfg.dataset,
        "view": cfg.view,
        "ranked": ranked_before,
        "audit": audit,
        "bundle_hash": bundle["bundle_hash"],
        "explanation": explanation,
        "checks": post_checks,
        "grade": grade,
    }
    dest_root = Path(out_dir) if out_dir is not None else root
    post_dir = dest_root / "post"
    post_dir.mkdir(parents=True, exist_ok=True)
    stem = post_name or oid
    (post_dir / f"{stem}.json").write_text(
        json.dumps(doc, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    res_bytes_after = res_path.read_bytes()
    if res_bytes_after != res_bytes_before:
        raise ListChangedError(f"{oid}: result file changed during post")
    after_doc = json.loads(res_bytes_after.decode("utf-8"))
    if [r["slide_id"] for r in after_doc.get("ranked") or []] != ranked_before:
        raise ListChangedError(f"{oid}: ranked list altered during post")
    return doc
