from __future__ import annotations

from collections import Counter
from typing import Any

from aps.post.explain import parse_claims

MAX_THINKING_CHARS = 800


def step(
    stage: str,
    title: str,
    lines: list[str],
    status: str = "info",
) -> dict[str, Any]:
    """One row of the run trace shown in the demo."""
    return {"stage": stage, "title": title, "lines": lines, "status": status}


def _bare(label: Any) -> str:
    """Label without its trailing [family] suffix."""
    return str(label or "").split(" [", 1)[0]


def _args_text(args: dict[str, Any]) -> str:
    """Short text of a tool call's arguments."""
    parts = []
    for key in sorted(args or {}):
        val = args[key]
        if val in (None, [], ""):
            continue
        if isinstance(val, list) and any(isinstance(v, dict) for v in val):
            val = f"[{len(val)} items]"
        elif isinstance(val, list) and len(val) > 3:
            val = f"[{len(val)} ids]"
        elif isinstance(val, str) and len(val) > 40:
            val = val[:40] + "..."
        parts.append(f"{key}={val}")
    return ", ".join(parts)[:140]


def _shares(rows: list[dict[str, Any]], key: str, top: int = 3) -> str:
    """Top entries as "name share" text."""
    out = [
        f"{_bare(r.get(key))} {float(r.get('share') or 0):.2f}"
        for r in rows[:top]
        if r.get(key)
    ]
    return ", ".join(out)


def route_step(reason: str, turns: int) -> dict[str, Any]:
    """How much room the agent gets, from encoder agreement."""
    if reason == "disputed":
        text = f"Encoders disagree: full investigation, up to {turns} turns."
    else:
        text = f"Encoders agree: verify the start list, up to {turns} turns."
    return step("Agent", "Route", [text])


def start_card_step(card: dict[str, Any]) -> dict[str, Any]:
    """What retrieval hands the agent: shares, neighbourhood, start list."""
    res = card.get("result") or {}
    ins = res.get("inspect") or {}
    lines = []
    if res.get("fused_labels"):
        lines.append(
            "Fused label shares: " + _shares(res["fused_labels"], "label")
        )
    if res.get("fused_families"):
        lines.append(
            "Fused family shares: " + _shares(res["fused_families"], "family")
        )
    if ins:
        counts = ", ".join(
            f"{_bare(k)} {v}" for k, v in (ins.get("counts") or {}).items()
        )
        lines.append(
            f"TITAN 10 nearest: {counts} (state {ins.get('state_text') or '-'})"
        )
    for row in res.get("arranged_list") or []:
        lines.append(
            f"Start list: {row.get('slide_id')} {_bare(row.get('label'))}"
            f" - {row.get('reason', '')}"
        )
    return step("Retrieval", "Start card (E0)", lines)


def _search_lines(res: dict[str, Any]) -> list[str]:
    """Shares, nearest labels and state from a search card."""
    lines = []
    if res.get("fused_families"):
        lines.append(
            "Family shares: " + _shares(res["fused_families"], "family")
        )
    first_share: dict[str, float] = {}
    for row in res.get("fused_rows") or []:
        lab = _bare(row.get("label"))
        first_share.setdefault(lab, float(row.get("label_share") or 0))
    if first_share:
        lines.append(
            "Fused label shares: "
            + ", ".join(f"{k} {v:.2f}" for k, v in first_share.items())
        )
    rows = res.get("rows") or []
    if rows:
        counts = Counter(_bare(r.get("label")) for r in rows)
        top = ", ".join(f"{lab} x{n}" for lab, n in counts.most_common(4))
        lines.append(f"{len(rows)} nearest cases: {top}")
    state = (res.get("inspect") or {}).get("state_text")
    if state:
        lines.append(f"Neighbourhood state: {state}")
    return lines


def _vet_lines(res: dict[str, Any]) -> list[str]:
    """Purity and borderline counts per label from a vet card."""
    lines = []
    for grp in res.get("by_label") or []:
        lines.append(
            f"{_bare(grp.get('label'))}: {grp.get('n')} cases, mean "
            f"leave-one-out purity {grp.get('mean_loo_purity')}, "
            f"{grp.get('n_borderline', 0)} borderline"
        )
    pc = res.get("purity_contrast") or {}
    if pc.get("favoured"):
        lines.append(f"Purer neighbourhood: {_bare(pc['favoured'])}")
    return lines


def _expert_lines(res: dict[str, Any]) -> list[str]:
    """Questions, answer tally and likelihood ratio of a PRISM2 card."""
    comb = res.get("combined") or {}
    tally = {
        _bare(k): v for k, v in (res.get("tally") or {}).items() if k != "note"
    }
    lines = [
        f"Asked {len(res.get('questions_asked') or [])} criteria questions "
        "(PRISM2 answers are model-generated).",
        "Answers pointing each way: "
        + ", ".join(f"{k} {v}" for k, v in tally.items()),
        f"Combined likelihood ratio {comb.get('lr')}"
        + (
            f", favours {_bare(comb['favours'])}" if comb.get("favours") else ""
        ),
    ]
    if res.get("unstable_answers"):
        lines.append(
            f"{res['unstable_answers']} answers changed with the phrasing."
        )
    return lines


def _experience_lines(res: dict[str, Any]) -> list[str]:
    """Matched past cases and how their strategies fared."""
    lines = [f"{res.get('matched', 0)} similar past cases matched."]
    for strat in res.get("strategies") or []:
        lines.append(
            f"Strategy {strat.get('strategy')}: {strat.get('correct')} of "
            f"{strat.get('runs')} right"
        )
    note = (res.get("disagreement") or {}).get("note")
    if note:
        lines.append(note)
    return lines


def _rag_lines(args: dict[str, Any], res: dict[str, Any]) -> list[str]:
    """Passages or bank documents a rag call returned."""
    lines = []
    for p in (res.get("passages") or [])[:3]:
        text = " ".join(str(p.get("text", "")).split())[:200]
        lines.append(text)
    docs = res.get("documents") or []
    if docs:
        lines.append(f"{len(docs)} bank case documents retrieved.")
    return lines or [f"No passages for '{args.get('text', '')}'."]


def _finish_lines(args: dict[str, Any], res: dict[str, Any]) -> list[str]:
    """The submitted label ranking with each label's reason."""
    lines = [
        f"{i}. {r.get('label')}: {r.get('reason', '')}"
        for i, r in enumerate(args.get("label_ranking") or [], start=1)
    ]
    if args.get("stop_reason"):
        lines.append(f"Summary: {args['stop_reason']}")
    return lines


def tool_step(card: dict[str, Any]) -> dict[str, Any]:
    """A tool call with what it found, or why it was refused."""
    tool = card.get("tool") or ""
    args = card.get("args") or {}
    title = f"{card.get('id', '')} {tool}({_args_text(args)})"
    err = card.get("error")
    if err:
        msg = err.get("message") if isinstance(err, dict) else str(err)
        return step("Agent", title, [f"Refused: {msg}"], "warn")
    res = card.get("result") or {}
    builders = {
        "search": lambda: _search_lines(res),
        "vet": lambda: _vet_lines(res),
        "expert_opinion": lambda: _expert_lines(res),
        "experience": lambda: _experience_lines(res),
        "rag": lambda: _rag_lines(args, res),
        "finish": lambda: _finish_lines(args, res),
    }
    lines = builders.get(tool, lambda: [])()
    return step("Agent", title, lines, "ok" if tool == "finish" else "info")


def thinking_step(text: str) -> dict[str, Any]:
    """The model's own words before a tool call."""
    clipped = " ".join(text.split())
    if len(clipped) > MAX_THINKING_CHARS:
        clipped = clipped[:MAX_THINKING_CHARS] + "..."
    return step("Agent", "Model thinking", [clipped])


def trace_steps(trace_doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Retrieval and agent steps of a finished trace, in order."""
    out = []
    dossier = (trace_doc.get("header") or {}).get("dossier")
    if isinstance(dossier, dict):
        out.append(start_card_step(dossier))
    for ev in trace_doc.get("events") or []:
        kind = ev.get("kind")
        if kind == "route":
            out.append(
                route_step(ev.get("reason", ""), int(ev.get("turns_max", 0)))
            )
        elif kind == "reply":
            text = ev.get("reasoning_content") or ev.get("content") or ""
            if text.strip():
                out.append(thinking_step(text))
        elif kind == "tool_card":
            out.append(tool_step(ev["card"]))
    stop = trace_doc.get("stop_cause")
    if stop and stop != "finish":
        out.append(
            step("Agent", "Stopped", [f"Ended by {stop}; start list kept."])
        )
    return out


def layout_step(
    res_doc: dict[str, Any],
    label_of_id: dict[str, str],
) -> dict[str, Any]:
    """The five cases the Layout Engine placed, with each slot's reason."""
    lines = []
    for row in (res_doc.get("ranked") or [])[:5]:
        sid = row.get("slide_id")
        lines.append(
            f"{row.get('rank')}. {sid} {label_of_id.get(sid, '')}"
            f" - {row.get('reason', '')}"
        )
    return step("Layout", "Five-case list", lines, "ok")


def explanation_steps(exp_doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Each explainer draft with its rule-check problems."""
    out = []
    for idx, att in enumerate(exp_doc.get("attempts") or [], start=1):
        claims = parse_claims(att.get("content")) or []
        check = att.get("check") or {}
        probs = check.get("claims") or []
        lines = []
        for i, claim in enumerate(claims):
            text = str(claim.get("text") or "")
            issue = probs[i] if i < len(probs) else []
            mark = "rule check failed: " + "; ".join(issue) if issue else ""
            lines.append(f"{i + 1}. {text}" + (f" [{mark}]" if mark else ""))
        lines += [f"Case problem: {p}" for p in check.get("case") or []]
        ok = bool(check.get("ok"))
        title = "Draft" if idx == 1 else f"Rewrite {idx - 1}"
        out.append(
            step(
                "Explanation",
                f"{title}: {len(claims)} statements, "
                + ("rule checks passed" if ok else "rule checks failed"),
                lines or ["No statements could be read from the reply."],
                "ok" if ok else "warn",
            )
        )
    fallback = exp_doc.get("fallback_indices") or []
    if fallback:
        nums = ", ".join(str(i + 1) for i in fallback)
        out.append(
            step(
                "Explanation",
                "Template fallback",
                [f"Statements {nums} replaced by card templates."],
                "warn",
            )
        )
    if exp_doc.get("status") not in (None, "ok"):
        out.append(
            step(
                "Explanation",
                f"Status: {exp_doc.get('status')}",
                [str(exp_doc.get("error") or "")],
                "warn",
            )
        )
    return out


def verification_steps(
    exp_doc: dict[str, Any],
    grade: dict[str, Any],
) -> list[dict[str, Any]]:
    """Grader verdict for every final statement and whether it is shown."""
    claims = exp_doc.get("claims") or []
    grades = grade.get("claims") or []
    out = []
    for idx, claim in enumerate(claims):
        g = grades[idx] if idx < len(grades) else {}
        verdict = g.get("verdict") or "not_graded"
        shown = verdict not in ("contradicted", "not_supported")
        status = {"supported": "ok", "contradicted": "fail"}.get(
            verdict, "warn"
        )
        lines = [str(claim.get("text") or "")]
        if g.get("reason"):
            lines.append(f"Grader: {g['reason']}")
        lines.append("Shown in the result." if shown else "Hidden.")
        out.append(
            step(
                "Verification",
                f"Statement {idx + 1}: {verdict.replace('_', ' ')}",
                lines,
                status,
            )
        )
    if not claims:
        out.append(step("Verification", "No statements to grade", [], "warn"))
    return out
