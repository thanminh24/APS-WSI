from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from aps.agent.card import canonical, card_hash
from aps.config import PROMPTS_DIR, Config
from aps.retrieval.bank import Bank, bare_label, eligible_bank, label_of

GRADE_PROMPT_PATH = PROMPTS_DIR / "grade.md"
TYPES = (
    "retrieval",
    "classification",
    "morphology",
    "knowledge",
    "limitation",
)
TYPE_TOOL: dict[str, tuple[str, ...]] = {
    "classification": ("search", "expert_opinion", "vet"),
    "morphology": ("expert_opinion",),
    "knowledge": ("rag",),
    "retrieval": ("start", "search", "vet"),
}
FORBIDDEN = (
    "confirm the diagnosis",
    "confirms the diagnosis",
    "confirmed the diagnosis",
    "diagnosis is confirmed",
    "diagnosis was confirmed",
    "certainly",
    "certain that",
    "definitely",
    "definitive",
    "undoubtedly",
    "without doubt",
    "conclusively",
    "proves",
    "proven",
    "guarantee",
)
SYSTEM_TERMS = (
    "hedge",
    "slot",
    "slots",
    "arranged list",
    "layout",
    "fused",
    "purity",
    "leave-one-out",
    "entropy",
    "vote gap",
    "encoder",
    "encoders",
    "embedding",
    "titan",
    "prism",
    "prism2",
    "borderline",
    "drift",
)
GENERATED_MARK = re.compile(
    r"generated|model-written|model written", re.IGNORECASE
)
SENTENCE_END = re.compile(r"(?<=[A-Za-z0-9)])\.\s+(?=[A-Z])")
CARD_REF = re.compile(r"\b[EK]\d+\b")
WORD_TOKEN = re.compile(r"[\w\-.]+")
PERCENT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%")
DECIMAL = re.compile(r"(?<![\w.])(\d+\.\d+)(?!\s*%)")
FRACTION = re.compile(r"(?<![\w./])(\d+)\s*/\s*(\d+)(?![\w./])")
RANK_MENTION = re.compile(
    r"\b(?:rank(?:ed)?)\s*#?\s*(\d+)\b|\b(\d+)(?:st|nd|rd|th)\b",
    re.IGNORECASE,
)
VERDICTS = ("supported", "not_supported", "contradicted")
GRADE_TIMEOUT = 120.0


def grade_prompt_text() -> str:
    """Read the grader system prompt from aps/prompts/grade.md."""
    text = GRADE_PROMPT_PATH.read_text(encoding="utf-8")
    return text


def grade_prompt_hash() -> str:
    """Return the SHA-256 hex digest of the grader prompt."""
    digest = hashlib.sha256(grade_prompt_text().encode("utf-8")).hexdigest()
    return digest


def card_index(
    trace_doc: dict[str, Any],
) -> dict[str, tuple[int, dict[str, Any]]]:
    """Map card id -> (event position, card) with E0 at -1."""
    out: dict[str, tuple[int, dict[str, Any]]] = {
        "E0": (-1, trace_doc["header"]["dossier"])
    }
    for idx, ev in enumerate(trace_doc.get("events") or []):
        if ev.get("kind") == "tool_card":
            card = ev["card"]
            pos = ev.get("i", idx)
            out[card["id"]] = (pos, card)
    return out


def _finish_card(
    trace_doc: dict[str, Any],
) -> tuple[int | None, dict[str, Any] | None]:
    """Position and card of the last successful finish call."""
    for idx, ev in enumerate(reversed(trace_doc.get("events") or [])):
        if (
            ev.get("kind") == "tool_card"
            and ev["card"].get("tool") == "finish"
            and ev["card"].get("error") is None
        ):
            pos = ev.get("i", len(trace_doc.get("events") or []) - 1 - idx)
            return pos, ev["card"]
    return None, None


def _make_check(
    cid: str,
    status: str,
    severity: str,
    detail: str = "",
    row: str | None = None,
    cards: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    """One audit check result."""
    out = {
        "check": cid,
        "status": status,
        "severity": severity,
        "row": row,
        "cards": list(cards),
        "detail": detail,
    }
    return out


def audit_case(
    cfg: Config,
    bank: Bank,
    trace_doc: dict[str, Any],
    result_doc: dict[str, Any],
    query_id: str,
    oid: str,
) -> dict[str, Any]:
    """Run deterministic structure, integrity, and limit checks on a case."""
    checks: list[dict[str, Any]] = []
    rows = result_doc.get("ranked") or []
    ids = [r["slide_id"] for r in rows]
    eligible = eligible_bank(bank, query_id)
    bank_labels = {r["slide_id"]: label_of(cfg, r) for r in eligible}
    ok_count = len(rows) == 5 and [r.get("rank") for r in rows] == [
        1,
        2,
        3,
        4,
        5,
    ]
    checks.append(
        _make_check(
            "1a.count",
            "pass" if ok_count else "fail",
            "reject",
            "" if ok_count else f"{len(rows)} rows",
        )
    )
    dup = sorted({i for i in ids if ids.count(i) > 1})
    checks.append(
        _make_check(
            "1a.unique",
            "fail" if dup else "pass",
            "reject",
            f"repeated {dup}" if dup else "",
        )
    )
    outside = [i for i in ids if i not in bank_labels]
    checks.append(
        _make_check(
            "1a.eligible_bank",
            "fail" if outside else "pass",
            "reject",
            f"outside bank: {outside}" if outside else "",
        )
    )
    listed_q = [i for i in ids if i in (query_id, oid, "query")]
    checks.append(
        _make_check(
            "1a.not_query",
            "fail" if listed_q else "pass",
            "reject",
            "query is listed" if listed_q else "",
        )
    )
    idx = card_index(trace_doc)
    bad_hash = [
        cid
        for cid, (_, c) in idx.items()
        if card_hash(c["tool"], c["args"], c["result"], c["error"]) != c["hash"]
    ]
    checks.append(
        _make_check(
            "1b.card_hashes",
            "fail" if bad_hash else "pass",
            "reject",
            f"hash mismatch: {bad_hash}" if bad_hash else "",
            cards=bad_hash,
        )
    )
    fi, fin = _finish_card(trace_doc)
    fin_ok = fin is not None and fin["result"]["ranked"] == ids
    checks.append(
        _make_check(
            "1b.finish_matches_result",
            "pass" if fin_ok else "fail",
            "reject",
            "" if fin_ok else "finish card and result disagree",
        )
    )
    for r in rows:
        probs: list[str] = []
        for cid in r.get("evidence") or []:
            if cid not in idx:
                probs.append(f"{cid} missing")
                continue
            pos, card = idx[cid]
            if card.get("error") is not None:
                probs.append(f"{cid} errored")
            if card.get("tool") == "finish" or (fi is not None and pos > fi):
                probs.append(f"{cid} not before finish")
        checks.append(
            _make_check(
                "1b.cited_cards",
                "fail" if probs else "pass",
                "reject",
                "; ".join(probs),
                row=r["slide_id"],
                cards=r.get("evidence") or [],
            )
        )
    cnt = trace_doc.get("counters") or {}
    turns = cnt.get("turns", 0)
    checks.append(
        _make_check(
            "1e.turns",
            "pass" if turns <= cfg.max_turns else "fail",
            "reject",
            f"{turns} of {cfg.max_turns}",
        )
    )
    verdict = "accept"
    if any(c["status"] == "fail" and c["severity"] == "reject" for c in checks):
        verdict = "reject"
    elif any(c["status"] == "fail" and c["severity"] == "flag" for c in checks):
        verdict = "flag"
    out = {
        "schema": "post-audit/1",
        "query": oid,
        "dataset": cfg.dataset,
        "view": cfg.view,
        "verdict": verdict,
        "ranked": ids,
        "row_labels": {
            sid: bank_labels[sid] for sid in ids if sid in bank_labels
        },
        "view_labels": sorted(set(bank_labels.values())),
        "checks": checks,
    }
    return out


def _card_rows(card: dict[str, Any]) -> list[dict[str, Any]]:
    """Case rows in a card, each slide id once."""
    res = card.get("result") or {}
    if not isinstance(res, dict):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for key in ("fused_rows", "rows", "arranged_list"):
        for row in res.get(key) or []:
            if not isinstance(row, dict):
                continue
            sid = row.get("slide_id")
            if sid and sid in seen:
                continue
            if sid:
                seen.add(sid)
            out.append(row)
    return out


def _case_ids(card: dict[str, Any]) -> set[str]:
    """Slide ids a card mentions."""
    out = {r["slide_id"] for r in _card_rows(card) if r.get("slide_id")}
    res = card.get("result") or {}
    if isinstance(res, dict):
        for doc in res.get("documents") or []:
            if isinstance(doc, dict) and doc.get("slide_id"):
                out.add(doc["slide_id"])
    target = (card.get("args") or {}).get("target")
    if card.get("tool") == "expert_opinion" and target not in (None, "query"):
        out.add(str(target))
    return out


def _mentions(card: dict[str, Any], sid: str) -> bool:
    """True when a card mentions slide id sid."""
    return sid in _case_ids(card)


def _labels_in_card(card: dict[str, Any]) -> set[str]:
    """Labels and families in a card's rows."""
    out: set[str] = set()
    for r in _card_rows(card):
        for key in ("label", "family"):
            val = r.get(key)
            if val:
                out.add(str(val))
                if "[" in str(val):
                    out.add(str(val).split("[", 1)[0].strip())
    res = card.get("result") or {}
    if isinstance(res, dict):
        for doc in res.get("documents") or []:
            if isinstance(doc, dict) and doc.get("label"):
                out.add(str(doc["label"]))
        pc = res.get("purity_contrast") or {}
        for key in ("favoured", "runner_up"):
            if pc.get(key):
                out.add(str(pc[key]))
    return out


def _all_strings(obj: Any) -> list[str]:
    """Every string inside a nested structure."""
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _all_strings(v)]
    if isinstance(obj, (list, tuple)):
        return [s for v in obj for s in _all_strings(v)]
    return []


def _all_numbers(obj: Any) -> list[float]:
    """Every number inside a nested structure."""
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in _all_numbers(v)]
    if isinstance(obj, (list, tuple)):
        return [x for v in obj for x in _all_numbers(v)]
    return []


def _mentioned_labels(text: str, view_labels: list[str]) -> list[str]:
    """View labels named in text, longest names first."""
    found: list[str] = []
    low = text.lower()
    for lab in sorted(view_labels, key=len, reverse=True):
        pat = re.compile(
            r"(?<![a-z0-9])" + re.escape(lab.lower()) + r"(?![a-z0-9])"
        )
        m = pat.search(low)
        if m:
            found.append(lab)
            low = (
                low[: m.start()] + " " * (m.end() - m.start()) + low[m.end() :]
            )
    return found


def _number_claims(text: str) -> list[dict[str, Any]]:
    """Percentages, decimals, fractions and ranks quoted in text."""
    out: list[dict[str, Any]] = []
    for m in PERCENT.finditer(text):
        raw = m.group(1)
        dec = len(raw.split(".")[1]) if "." in raw else 0
        out.append(
            {
                "kind": "percent",
                "raw": m.group(0),
                "value": float(raw) / 100.0,
                "decimals": dec + 2,
            }
        )
    for m in DECIMAL.finditer(text):
        raw = m.group(1)
        out.append(
            {
                "kind": "decimal",
                "raw": raw,
                "value": float(raw),
                "decimals": len(raw.split(".")[1]),
            }
        )
    for m in FRACTION.finditer(text):
        out.append(
            {
                "kind": "fraction",
                "raw": m.group(0),
                "k": int(m.group(1)),
                "n": int(m.group(2)),
            }
        )
    for m in RANK_MENTION.finditer(text):
        out.append(
            {
                "kind": "rank",
                "raw": m.group(0),
                "value": int(m.group(1) or m.group(2)),
            }
        )
    return out


def _number_found(num: dict[str, Any], cited: list[dict[str, Any]]) -> bool:
    """True when a quoted number appears in a cited card."""
    vals = [v for c in cited for v in _all_numbers(c.get("result"))]
    if num["kind"] in ("decimal", "percent"):
        step = 10.0 ** -num["decimals"]
        tol = max(0.05, step / 2.0 + 1e-9)
        return any(abs(v - num["value"]) <= tol for v in vals)
    if num["kind"] == "fraction":
        if num["n"] <= 0:
            return False
        ratio = num["k"] / num["n"]
        return (float(num["k"]) in vals and float(num["n"]) in vals) or any(
            abs(v - ratio) <= 0.05 for v in vals
        )
    if num["kind"] == "rank":
        return float(num["value"]) in vals
    return False


def _ids_in(text: str, bank_ids: set[str]) -> set[str]:
    """Bank slide ids named in text."""
    out = {
        tok.rstrip(".")
        for tok in WORD_TOKEN.findall(text)
        if tok.rstrip(".") in bank_ids
    }
    return out


def check_claim(
    claim: Any,
    bundle: dict[str, Any],
    bank_ids: set[str],
) -> list[str]:
    """Validate one explanation claim against the evidence bundle."""
    if not isinstance(claim, dict):
        return ["a claim must be an object"]
    text = claim.get("text")
    cites = claim.get("cards")
    subject = claim.get("subject")
    kind = claim.get("type")
    if (
        not isinstance(text, str)
        or not text.strip()
        or not isinstance(cites, list)
        or not isinstance(subject, str)
        or kind not in TYPES
    ):
        return ["a claim needs text, cards list, subject, and valid type"]
    problems: list[str] = []
    cards = {c["id"]: c for c in bundle["cards"]}
    listed = {r["slide_id"] for r in bundle["list"]}
    named = listed | {sid for c in bundle["cards"] for sid in _case_ids(c)}
    unknown = [c for c in cites if c not in cards]
    if unknown:
        problems.append(f"cites cards not in the bundle: {unknown}")
    cited = [cards[c] for c in cites if c in cards]
    if not cites and kind != "limitation":
        problems.append("cites no card")
    if subject != "query" and subject not in named:
        problems.append(f"subject {subject!r} is not in bundle")
    if (
        subject != "query"
        and cited
        and not any(_mentions(c, subject) for c in cited)
    ):
        problems.append(f"no cited card names {subject}")
    foreign = sorted(_ids_in(text, bank_ids) - named)
    if foreign:
        problems.append(f"names cases outside bundle: {foreign}")
    if CARD_REF.search(text):
        problems.append("reader text must not contain card ids like E0")
    for num in _number_claims(text):
        if kind == "limitation" and not cited:
            problems.append(f"limitation states number {num['raw']!r} uncited")
        elif not cited or not _number_found(num, cited):
            problems.append(f"number {num['raw']!r} not in cited cards")
    all_labs = set(bundle.get("view_labels") or [])
    for c in bundle["cards"]:
        all_labs |= _labels_in_card(c)
    labs = _mentioned_labels(text, sorted(all_labs, key=len, reverse=True))
    if labs and not cited:
        problems.append(f"names {labs} without citing a card")
    elif labs:
        seen = set().union(*[_labels_in_card(c) for c in cited])
        blob = " ".join(_all_strings([c.get("result") for c in cited])).lower()
        missing = [
            lab for lab in labs if lab not in seen and lab.lower() not in blob
        ]
        if missing:
            problems.append(f"labels not in cited cards: {missing}")
    low = text.lower()
    bad_words = [
        w
        for w in FORBIDDEN
        if re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", low)
    ]
    if bad_words:
        problems.append(f"forbidden wording: {bad_words}")
    jargon = [
        w
        for w in SYSTEM_TERMS
        if re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", low)
    ]
    if jargon:
        problems.append(f"system terms a pathologist would not use: {jargon}")
    morph = [c for c in cited if c["tool"] == "expert_opinion"]
    if kind == "morphology" and not morph:
        problems.append("morphology claim must cite an expert_opinion card")
    if morph and not GENERATED_MARK.search(text):
        problems.append("morphology claim must state text is model-generated")
    if (
        kind in TYPE_TOOL
        and cited
        and not any(c["tool"] in TYPE_TOOL[kind] for c in cited)
    ):
        problems.append(f"{kind} claim must cite {'/'.join(TYPE_TOOL[kind])}")
    return problems


def check_claims(
    claims: Any,
    bundle: dict[str, Any],
    bank_ids: set[str],
) -> dict[str, Any]:
    """Check all claims against bundle; return case and per-claim problems."""
    if not isinstance(claims, list) or not claims:
        return {
            "ok": False,
            "case": ["the explanation must be a non-empty list of claims"],
            "claims": [],
        }
    per = [check_claim(c, bundle, bank_ids) for c in claims]
    out = {"ok": not any(per), "case": [], "claims": per}
    return out


def knowledge_claim(card: dict[str, Any]) -> dict[str, Any]:
    """Quote the first reference sentence on a label pair, verbatim."""
    res = card.get("result") or {}
    lead, other = res["pair"]
    sentences = [
        s.strip().rstrip(".") + "."
        for p in res["passages"]
        for s in SENTENCE_END.split(p["text"])
        if s.strip()
    ]
    plain = [s for s in sentences if not re.search(r"\d\.\d|%", s)]
    sentence = (plain or sentences)[0]
    head = (
        f"Reference notes on {lead}"
        if lead == other
        else f"Reference notes on {lead} and {other}"
    )
    claim = {
        "text": f"{head}: {sentence}",
        "cards": [card["id"]],
        "subject": "query",
        "type": "knowledge",
    }
    return claim


def template_claim_for_card(
    claim: Any,
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """Build a deterministic card-template replacement for one failing claim."""
    cards = {c["id"]: c for c in bundle.get("cards") or []}
    cites = (
        [c for c in claim.get("cards") or [] if c in cards]
        if isinstance(claim, dict)
        else []
    )
    if not cites and cards:
        cites = ["E0"] if "E0" in cards else [next(iter(cards))]
    if not cites:
        return {
            "text": "Evidence for this statement was limited in the bundle.",
            "cards": [],
            "subject": "query",
            "type": "limitation",
            "fallback": True,
        }
    card = cards[cites[0]]
    tool = card["tool"]
    if tool in ("start", "search"):
        rows = _card_rows(card)
        if rows:
            top = rows[0]
            sid = top.get("slide_id", "top case")
            lab = top.get("label") or "its bank label"
            return {
                "text": f"Nearest retrieved case {sid} carries label {lab}.",
                "cards": [card["id"]],
                "subject": sid if sid != "top case" else "query",
                "type": "retrieval",
                "fallback": True,
            }
    if tool == "vet":
        pc = (card.get("result") or {}).get("purity_contrast") or {}
        fav = pc.get("favoured")
        if fav:
            return {
                "text": (
                    f"The nearest bank cases agree most on {bare_label(fav)}."
                ),
                "cards": [card["id"]],
                "subject": "query",
                "type": "retrieval",
                "fallback": True,
            }
    if tool == "expert_opinion":
        return {
            "text": (
                "Model-generated morphology criteria were evaluated against "
                "reference cases."
            ),
            "cards": [card["id"]],
            "subject": "query",
            "type": "morphology",
            "fallback": True,
        }
    if tool == "rag" and (card.get("result") or {}).get("pair"):
        return {**knowledge_claim(card), "fallback": True}
    if tool == "rag":
        return {
            "text": "Reference knowledge notes were consulted for this case.",
            "cards": [card["id"]],
            "subject": "query",
            "type": "knowledge",
            "fallback": True,
        }
    return {
        "text": "Available card evidence for this point is limited.",
        "cards": [card["id"]],
        "subject": "query",
        "type": "limitation",
        "fallback": True,
    }


def fallback_failing_claims(
    claims: Any,
    check_res: dict[str, Any],
    bundle: dict[str, Any],
    default_claims: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[int]]:
    """Replace only failing claims with card templates; keep passing ones."""
    if not isinstance(claims, list) or not claims:
        flagged = list(range(len(default_claims)))
        return default_claims, flagged
    out: list[dict[str, Any]] = []
    replaced: list[int] = []
    per_probs = check_res.get("claims") or [[] for _ in claims]
    for idx, claim in enumerate(claims):
        probs = per_probs[idx] if idx < len(per_probs) else ["unchecked"]
        if not probs and isinstance(claim, dict):
            out.append(claim)
        else:
            out.append(template_claim_for_card(claim, bundle))
            replaced.append(idx)
    return out, replaced


def _parse_grade(content: str | None) -> dict[str, Any] | None:
    """First JSON object in a grader reply, or None."""
    if not content:
        return None
    dec = json.JSONDecoder()
    for idx, ch in enumerate(content):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(content[idx:])
            except ValueError:
                continue
            if isinstance(obj, dict) and obj.get("verdict") in VERDICTS:
                return {
                    "verdict": obj["verdict"],
                    "reason": str(obj.get("reason", ""))[:400],
                }
    return None


def grade_claim(
    claim: dict[str, Any],
    cards: list[dict[str, Any]],
    transport: Any,
    listed: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Grade one claim against its cited cards and the final list."""
    slim_cards = [
        {
            k: c[k]
            for k in ("id", "tool", "args", "result", "provenance")
            if k in c
        }
        for c in cards
    ]
    final = [
        {k: row[k] for k in ("rank", "slide_id", "label") if k in row}
        for row in listed or []
    ]
    msg = canonical(
        {"claim": claim["text"], "list": final, "cards": slim_cards}
    )
    try:
        reply = transport.chat(
            [
                {"role": "system", "content": grade_prompt_text()},
                {"role": "user", "content": msg},
            ],
            [],
            GRADE_TIMEOUT,
        )
    except Exception as exc:
        return {
            "verdict": "grade_failed",
            "reason": f"{type(exc).__name__}: {str(exc)[:160]}",
            "usage": {},
        }
    got = _parse_grade(reply.content)
    if got is None:
        return {
            "verdict": "grade_failed",
            "reason": "unparsable reply",
            "usage": reply.usage or {},
        }
    return {**got, "usage": reply.usage or {}}


def grade_claims(
    explanation: dict[str, Any],
    bundle: dict[str, Any],
    checks: list[list[str]],
    transport: Any,
    *,
    model: str | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    """Grade every claim; the grader may be the same model as the explainer."""
    base = {
        "schema": "post-grade/1",
        "query": bundle["query"],
        "label": "MODEL_AGREEMENT",
        "inputs": {
            "bundle": bundle["bundle_hash"],
            "explain_prompt": explanation["inputs"]["prompt"],
            "prompt": grade_prompt_hash(),
            "provider": provider,
            "model": model,
        },
    }
    if transport is None:
        return {
            **base,
            "status": "not_run",
            "claims": [],
            "supported_share": None,
            "contradicted": False,
        }
    cards = {c["id"]: c for c in bundle["cards"]}
    out: list[dict[str, Any]] = []
    for idx, claim in enumerate(explanation.get("claims") or []):
        probs = checks[idx] if idx < len(checks) else []
        if probs or not claim.get("cards"):
            reason = "failed rule check" if probs else "cites no card"
            out.append({"verdict": "not_graded", "reason": reason})
            continue
        cited = [cards[c] for c in claim["cards"] if c in cards]
        out.append(grade_claim(claim, cited, transport, bundle["list"]))
    graded = [g for g in out if g["verdict"] in VERDICTS]
    share = (
        sum(g["verdict"] == "supported" for g in graded) / len(graded)
        if graded
        else None
    )
    contradicted = any(g["verdict"] == "contradicted" for g in graded)
    res = {
        **base,
        "status": "ok",
        "claims": out,
        "supported_share": share,
        "contradicted": contradicted,
    }
    return res
