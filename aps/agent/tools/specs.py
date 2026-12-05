from __future__ import annotations

import json
from typing import Any

from aps.agent.tools import ToolError
from aps.config import ENCODERS, active_encoders

SEARCH_SPACES = ("titan", "prism", "prism2", "fused")
LEAD_SWAP_KINDS = ("vet", "expert_opinion", "experience", "fused_share", "rag")
LEAD_SWAP_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": list(LEAD_SWAP_KINDS)},
        "card": {"type": "string", "description": "evidence card id, e.g. E2"},
        "lr": {
            "type": "number",
            "description": "required for expert_opinion (counted LR)",
        },
        "sufficient": {
            "type": "boolean",
            "description": "required for experience",
        },
        "favours_arranged": {"type": "boolean"},
    },
    "required": ["kind", "card"],
    "additionalProperties": False,
}
SEARCH_DESC_FUSED = (
    "Retrieve bank neighbours and inspect the neighbourhood, plus a fused "
    "view of TITAN, PRISM and PRISM2 (equal-weight fusion of best-rank and "
    "top-10 count evidence with one bank-chosen sharpening). Returns "
    "fused_rows (paged fused ranking of cases), fused_families (shares and "
    "disputed flag), and trust (average bank leave-one-out accuracies — not "
    "evidence about this query). space=fused makes the main rows the fused "
    "ranking; ask for larger k or offset to see deeper fused ranks. When the "
    "anchor is the query and k<=5, also arranged_list (five-slot candidate). "
    "The fused view and arranged list are candidates, not answers; a swap of "
    "the lead family away from them needs two independent supports. Numbers "
    "only; no query label."
)
FINISH_LABELS_SPEC: dict[str, Any] = {
    "description": (
        "End the case by ranking 3 to 5 subtype labels (best first). The "
        "engine rebuilds the five bank-case slots from your order and the "
        "fused near pool. Each entry needs label, family (from the label map), "
        "a one-line reason, and evidence card ids. Do not submit case ids."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "label_ranking": {
                "type": "array",
                "minItems": 3,
                "maxItems": 5,
                "description": "ordered subtype labels, best first",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string"},
                        "family": {"type": "string"},
                        "reason": {"type": "string", "maxLength": 400},
                        "evidence": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                        },
                    },
                    "required": ["label", "family", "reason", "evidence"],
                },
            },
            "stop_reason": {"type": "string", "maxLength": 200},
            "lead_swap_evidence": {
                "type": "array",
                "description": (
                    "required when the lead label differs from the arranged "
                    "lead: at least two independent counted supports "
                    "(expert_opinion LR>=4, vet purity contrast); rag passages "
                    "never count; fused_share never counts; none may favour "
                    "the arranged lead. Each item needs kind and card; "
                    "expert_opinion needs lr; experience needs sufficient."
                ),
                "items": LEAD_SWAP_ITEM_SCHEMA,
            },
        },
        "required": ["label_ranking", "stop_reason"],
    },
}
REASON_EXAMPLE = '{"text": "why this case", "evidence": ["E0"]}'
# Five-id finish, used when the Layout Engine is off (no engine to build
# slots from a label ranking). Same schema as the recorded ablation runs.
FINISH_IDS_SPEC: dict[str, Any] = {
    "description": (
        "End the case with exactly 5 ranked bank ids, a reason with evidence "
        "card ids for each, and a stop reason."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "ranked": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 5,
                "maxItems": 5,
            },
            "reasons": {
                "type": "object",
                "description": (
                    'one entry per listed id: {"<id>": {"text": "why this '
                    'case", "evidence": ["E0", "E2"]}}'
                ),
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "maxLength": 400},
                        "evidence": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                        },
                    },
                    "required": ["text", "evidence"],
                },
            },
            "stop_reason": {"type": "string", "maxLength": 200},
            "lead_swap_evidence": {
                "type": "array",
                "description": (
                    "required when changing the lead family vs the arranged "
                    "list: at least two independent supports among "
                    "expert_opinion (LR>=4), vet purity contrast, experience "
                    "who_was_right (sufficient true); fused_share may be "
                    "shown but never counts; none may favour the arranged "
                    "lead. Each item needs kind and card; expert_opinion "
                    "needs lr; experience needs sufficient."
                ),
                "items": LEAD_SWAP_ITEM_SCHEMA,
            },
            "label_ranking": {
                "type": "array",
                "description": (
                    "finish-form=labels only: ordered subtype ranking "
                    "(engine builds case slots)"
                ),
                "items": {"type": "object"},
            },
            "evidence_ledger": {
                "type": "object",
                "description": (
                    "consensus-challenge evidence ledger: rivals, tools, "
                    "verdicts, case ids"
                ),
            },
        },
        "required": ["ranked", "reasons", "stop_reason"],
    },
}
TOOL_SPECS: dict[str, dict[str, Any]] = {
    "search": {
        "description": SEARCH_DESC_FUSED,
        "parameters": {
            "type": "object",
            "properties": {
                "anchor": {
                    "type": "string",
                    "description": "'query' (default) or a bank slide id",
                },
                "space": {
                    "type": "string",
                    "enum": list(SEARCH_SPACES),
                    "description": (
                        "encoder for retrieved rows, or 'fused' for the "
                        "fused ranking; default titan"
                    ),
                },
                "k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "description": "rows to retrieve; default 10",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "default 0",
                },
                "label": {
                    "type": "string",
                    "description": (
                        "optional exact bank label restricting retrieved "
                        "rows (look only)"
                    ),
                },
                "ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 20,
                },
                "retrieve": {
                    "type": "boolean",
                    "description": (
                        "default true; false = inspect-only (plus optional "
                        "ids lookup)"
                    ),
                },
            },
            "required": [],
        },
    },
    "rag": {
        "description": (
            "kind=knowledge: cited passages from the approved pathology "
            "knowledge base. kind=cases: the document rows (with provenance) "
            "of up to 8 bank cases."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["knowledge", "cases"]},
                "text": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 5},
                "ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 8,
                },
            },
            "required": ["kind"],
        },
    },
    "vet": {
        "description": (
            "Check up to 20 candidate bank cases as precedents: "
            "leave-one-out label purity of each case's own neighbourhood, "
            "hubness, whether the query is among the case's own nearest "
            "(mutual), its rank under each encoder, and same-patient or "
            "same-site duplicates. Also returns by_label: per-label counts, "
            "mean LOO purity, borderline and mutual counts. Flags only; "
            "computed by code."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 20,
                },
                "space": {
                    "type": "string",
                    "enum": list(ENCODERS),
                    "description": "default titan",
                },
            },
            "required": ["ids"],
        },
    },
    "expert_opinion": {
        "description": (
            "Arbitrate two candidate labels with closed, sourced criteria "
            "(same procedure as contrast). Call with no pair to see the menu "
            "of approved pairs and their criteria. Choose pair, optional "
            "target ('query' or a bank slide id), optional questions "
            "(criterion ids; the angle), m and space. Answers are "
            "model-generated and can be generic or wrong; the combined "
            "likelihood ratio is a capped sum and an upper bound."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pair": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": (
                        "two bank labels; omit to receive the criteria menu"
                    ),
                },
                "target": {
                    "type": "string",
                    "description": (
                        "'query' (default) or a bank slide id the criteria "
                        "are asked of"
                    ),
                },
                "questions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "optional criterion ids of the pair; default all of "
                        "the pair's questions"
                    ),
                },
                "m": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 5,
                    "description": "reference cases per label, default 3",
                },
                "space": {
                    "type": "string",
                    "enum": list(ENCODERS),
                    "description": (
                        "encoder used to pick reference cases, default titan"
                    ),
                },
            },
            "required": [],
        },
    },
    "experience": {
        "description": (
            "How earlier confirmed cases in a similar neighbourhood ended: for "
            "each, its true label, its start list, the answer that was given, "
            "what was added and removed, which encoders and criteria were "
            "right, and whether the edits helped; plus per-tool reliability. "
            "The memory grows with every confirmed case, so it can be empty "
            "at first."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pair": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": (
                        "optional: only runs that weighed this pair of labels"
                    ),
                },
                "m": {
                    "type": "integer",
                    "minimum": 3,
                    "maximum": 20,
                    "description": "runs to match, default 10",
                },
            },
            "required": [],
        },
    },
    "finish": FINISH_LABELS_SPEC,
}
_JSON_CONTAINER_TYPES = {"object": dict, "array": list}
_EXAMPLES: dict[tuple[str, str], str] = {
    ("search", "ids"): '["B001", "B002"]',
    ("rag", "ids"): '["B001", "B002"]',
    ("vet", "ids"): '["B001", "B002", "B003"]',
    ("experience", "pair"): '["label X", "label Y"]',
    ("expert_opinion", "pair"): '["label X", "label Y"]',
    ("expert_opinion", "questions"): '["q1", "q2"]',
    (
        "finish",
        "label_ranking",
    ): '[{"label": "A", "family": "F", "reason": "why", "evidence": ["E0"]}]',
    (
        "finish",
        "lead_swap_evidence",
    ): '[{"kind": "vet", "card": "E3"}]',
    ("finish", "ranked"): '["B001", "B002", "B003", "B004", "B005"]',
    ("finish", "reasons"): '{"B001": ' + REASON_EXAMPLE + "}",
}


def ids_finish(cfg: Any = None) -> bool:
    """True when finish takes five case ids (the Layout Engine is off)."""
    return cfg is not None and not getattr(cfg, "layout_engine", True)


def tool_spec(tool: str, cfg: Any = None) -> dict[str, Any]:
    """The schema of one tool under cfg."""
    if tool == "finish" and ids_finish(cfg):
        return FINISH_IDS_SPEC
    return TOOL_SPECS[tool]


def enabled_tools(cfg: Any = None) -> list[str]:
    """Return enabled tool names in canonical schema order."""
    off = set(getattr(cfg, "disabled_tools", ()) or ())
    if "rag" in off:
        off.add("experience")
    return [name for name in TOOL_SPECS if name not in off]


def openai_tools(cfg: Any = None) -> list[dict[str, Any]]:
    """Build OpenAI-compatible tool definitions for cfg."""
    out: list[dict[str, Any]] = []
    for name in enabled_tools(cfg):
        spec = json.loads(json.dumps(tool_spec(name, cfg)))
        if name == "search" and getattr(cfg, "retrievers", None):
            spec["parameters"]["properties"]["space"]["enum"] = list(
                search_spaces(cfg)
            )
        out.append({"type": "function", "function": {"name": name, **spec}})
    return out


def _reject(msg: str) -> None:
    """Raise a bad_arguments refusal with msg."""
    raise ToolError("bad_arguments", msg)


def _is_int(val: Any) -> bool:
    """True for ints that are not bools."""
    return isinstance(val, int) and not isinstance(val, bool)


def repair_args(
    tool: str, args: Any, cfg: Any = None
) -> tuple[Any, list[str]]:
    """Parse stringified JSON containers in tool arguments."""
    if tool not in TOOL_SPECS or not isinstance(args, dict):
        return args, []
    props = tool_spec(tool, cfg)["parameters"]["properties"]
    out = dict(args)
    repaired: list[str] = []
    for key, val in args.items():
        want = _JSON_CONTAINER_TYPES.get(props.get(key, {}).get("type"))
        if want is None or not isinstance(val, str):
            continue
        try:
            parsed = json.loads(val)
        except ValueError:
            parsed = None
        if not isinstance(parsed, want):
            kind = "object" if want is dict else "array"
            ex = _EXAMPLES.get((tool, key), "{}" if want is dict else "[]")
            _reject(f"{tool}.{key} must be a JSON {kind}, e.g. {ex}")
        out[key] = parsed
        repaired.append(key)
    return out, repaired


def _validate_search(args: dict[str, Any]) -> dict[str, Any]:
    """Check search arguments and fill defaults."""
    out = dict(args)
    anchor = out.setdefault("anchor", "query")
    if not isinstance(anchor, str) or not anchor.strip():
        _reject("search.anchor must be a non-empty string")
    space = out.setdefault("space", "titan")
    if space not in SEARCH_SPACES:
        _reject(f"search.space must be one of {SEARCH_SPACES}")
    k = out.setdefault("k", 10)
    if not _is_int(k) or not (1 <= k <= 50):
        _reject("search.k must be an integer in [1, 50]")
    offset = out.setdefault("offset", 0)
    if not _is_int(offset) or offset < 0:
        _reject("search.offset must be a non-negative integer")
    if "label" in out and out["label"] is not None:
        if not isinstance(out["label"], str) or not out["label"].strip():
            _reject("search.label must be a non-empty string")
    ids = out.setdefault("ids", [])
    if not isinstance(ids, list) or len(ids) > 20:
        _reject("search.ids must be an array of at most 20 strings")
    if any(not isinstance(x, str) or not x for x in ids):
        _reject("search.ids entries must be non-empty strings")
    retrieve = out.setdefault("retrieve", True)
    if not isinstance(retrieve, bool):
        _reject("search.retrieve must be a boolean")
    return out


def _validate_rag(args: dict[str, Any]) -> dict[str, Any]:
    """Check rag arguments and fill defaults."""
    out = dict(args)
    kind = out.get("kind")
    if kind not in ("knowledge", "cases"):
        _reject("rag.kind must be 'knowledge' or 'cases'")
    if kind == "knowledge":
        text = out.get("text")
        if not isinstance(text, str) or not text.strip():
            _reject("rag.text is required for kind='knowledge'")
        limit = out.setdefault("limit", 3)
        if not _is_int(limit) or not (1 <= limit <= 5):
            _reject("rag.limit must be an integer in [1, 5]")
    else:
        ids = out.get("ids")
        if not isinstance(ids, list) or not (1 <= len(ids) <= 8):
            _reject("rag.ids must have 1 to 8 slide ids for kind='cases'")
        if any(not isinstance(x, str) or not x for x in ids):
            _reject("rag.ids entries must be non-empty strings")
    return out


def _validate_vet(args: dict[str, Any]) -> dict[str, Any]:
    """Check vet arguments and fill defaults."""
    out = dict(args)
    ids = out.get("ids")
    if not isinstance(ids, list) or not (1 <= len(ids) <= 20):
        _reject("vet.ids must be an array of 1 to 20 slide ids")
    if any(not isinstance(x, str) or not x for x in ids):
        _reject("vet.ids entries must be non-empty strings")
    if len(set(ids)) != len(ids):
        _reject("ids must not repeat an id")
    space = out.setdefault("space", "titan")
    if space not in ENCODERS:
        _reject(f"vet.space must be one of {ENCODERS}")
    return out


def _validate_pair(pair: Any, name: str) -> None:
    """Check that pair is two non-empty label strings."""
    if not isinstance(pair, list) or len(pair) != 2:
        _reject(f"{name}.pair must be a 2-element string array")
    if any(not isinstance(x, str) or not x.strip() for x in pair):
        _reject(f"{name}.pair entries must be non-empty strings")
    if pair[0] == pair[1]:
        _reject(f"{name}.pair must be two different labels")


def _validate_expert(args: dict[str, Any]) -> dict[str, Any]:
    """Check expert_opinion arguments and fill defaults."""
    out = dict(args)
    pair = out.get("pair")
    if pair == []:
        out["pair"] = None
        pair = None
    if pair is not None:
        _validate_pair(pair, "expert_opinion")
    target = out.setdefault("target", "query")
    if not isinstance(target, str) or not target.strip():
        _reject("expert_opinion.target must be a non-empty string")
    questions = out.get("questions")
    if questions is not None:
        if not isinstance(questions, list):
            _reject("expert_opinion.questions must be an array of strings")
        if any(not isinstance(x, str) or not x.strip() for x in questions):
            _reject("expert_opinion.questions entries must be non-empty")
        if len(set(questions)) != len(questions):
            _reject("questions must not repeat an id")
    m = out.setdefault("m", 3)
    if not _is_int(m) or not (1 <= m <= 5):
        _reject("expert_opinion.m must be an integer in [1, 5]")
    space = out.setdefault("space", "titan")
    if space not in ENCODERS:
        _reject(f"expert_opinion.space must be one of {ENCODERS}")
    return out


def _validate_experience(args: dict[str, Any]) -> dict[str, Any]:
    """Check experience arguments and fill defaults."""
    out = dict(args)
    pair = out.get("pair")
    if pair is not None:
        _validate_pair(pair, "experience")
    m = out.setdefault("m", 10)
    if not _is_int(m) or not (3 <= m <= 20):
        _reject("experience.m must be an integer in [3, 20]")
    return out


def _check_lead_swap_evidence(swap: Any) -> list[dict[str, Any]]:
    """Check the evidence list given for a lead swap."""
    if not isinstance(swap, list):
        _reject("finish.lead_swap_evidence must be a list")
    allowed = {"kind", "card", "lr", "sufficient", "favours_arranged"}
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(swap):
        if not isinstance(item, dict):
            _reject(f"lead_swap_evidence[{idx}] must be an object")
        unknown = set(item) - allowed
        if unknown:
            _reject(
                f"lead_swap_evidence[{idx}] unknown keys: {sorted(unknown)}"
            )
        kind = item.get("kind")
        if kind not in LEAD_SWAP_KINDS:
            _reject(f"lead_swap_evidence[{idx}].kind invalid: {kind!r}")
        card = item.get("card")
        if not isinstance(card, str) or not card.strip():
            _reject(
                f"lead_swap_evidence[{idx}].card must be a non-empty string"
            )
        row: dict[str, Any] = {"kind": kind, "card": str(card).strip()}
        if "favours_arranged" in item:
            if not isinstance(item["favours_arranged"], bool):
                _reject(
                    f"lead_swap_evidence[{idx}].favours_arranged must be bool"
                )
            row["favours_arranged"] = bool(item["favours_arranged"])
        if kind == "expert_opinion":
            if "lr" not in item:
                _reject(f"lead_swap_evidence[{idx}] requires numeric lr")
            try:
                row["lr"] = float(item["lr"])
            except (TypeError, ValueError):
                _reject(f"lead_swap_evidence[{idx}].lr must be a number")
        elif "lr" in item:
            _reject(
                f"lead_swap_evidence[{idx}] lr only allowed for expert_opinion"
            )
        if kind == "experience":
            if "sufficient" not in item:
                _reject(f"lead_swap_evidence[{idx}] requires sufficient")
            if not isinstance(item["sufficient"], bool):
                _reject(f"lead_swap_evidence[{idx}].sufficient must be bool")
            row["sufficient"] = bool(item["sufficient"])
        elif "sufficient" in item:
            _reject(f"lead_swap_evidence[{idx}] sufficient only for experience")
        out.append(row)
    return out


def _validate_finish(args: dict[str, Any]) -> dict[str, Any]:
    """Check finish arguments: label ranking, reasons and evidence."""
    out = dict(args)
    lr = out.get("label_ranking")
    if not isinstance(lr, list) or not (3 <= len(lr) <= 5):
        _reject("finish.label_ranking must have 3 to 5 entries")
    seen_labels: set[str] = set()
    for idx, entry in enumerate(lr):
        if not isinstance(entry, dict):
            _reject(f"finish.label_ranking[{idx}] must be an object")
        for req in ("label", "family", "reason"):
            val = entry.get(req)
            if not isinstance(val, str) or not val.strip():
                _reject(f"finish.label_ranking[{idx}].{req} must be non-empty")
        if entry["label"] in seen_labels:
            _reject("label_ranking must not repeat a label")
        seen_labels.add(entry["label"])
        if len(entry["reason"]) > 400:
            _reject(f"finish.label_ranking[{idx}].reason exceeds 400 chars")
        ev = entry.get("evidence")
        if not isinstance(ev, list) or not ev:
            _reject(f"finish.label_ranking[{idx}].evidence must be non-empty")
        if any(not isinstance(x, str) or not x.strip() for x in ev):
            _reject(f"finish.label_ranking[{idx}].evidence must be strings")
    stop_reason = out.get("stop_reason")
    if not isinstance(stop_reason, str) or not stop_reason.strip():
        _reject("finish.stop_reason must be a non-empty string")
    if len(stop_reason) > 200:
        out["stop_reason"] = stop_reason[:197].rstrip() + "..."
    swap = out.get("lead_swap_evidence")
    if swap is not None:
        out["lead_swap_evidence"] = _check_lead_swap_evidence(swap)
    return out


def _validate_finish_ids(args: dict[str, Any]) -> dict[str, Any]:
    """Check five-id finish arguments (Layout Engine off)."""
    for req in ("ranked", "reasons", "stop_reason"):
        if req not in args:
            _reject(f"missing argument {req!r}")
    ranked = args["ranked"]
    if (
        not isinstance(ranked, list)
        or len(ranked) != 5
        or not all(isinstance(i, str) for i in ranked)
    ):
        _reject("ranked must be a list of exactly 5 ids")
    if len(set(ranked)) != 5:
        _reject("ranked must not repeat an id")
    reasons = args["reasons"]
    if not isinstance(reasons, dict):
        _reject("reasons must be an object keyed by listed id")
    for sid in ranked:
        ent = reasons.get(sid)
        if (
            not isinstance(ent, dict)
            or not isinstance(ent.get("text"), str)
            or not 0 < len(ent["text"]) <= 400
        ):
            _reject(
                f"reasons[{sid}] must be an object like {REASON_EXAMPLE} "
                "with text of 1 to 400 characters"
            )
        ev = ent.get("evidence")
        if (
            not isinstance(ev, list)
            or not ev
            or not all(isinstance(x, str) for x in ev)
        ):
            _reject(
                f"reasons[{sid}] must be an object like {REASON_EXAMPLE} "
                "with at least one evidence card id"
            )
    if set(reasons) - set(ranked):
        _reject("reasons contain ids that are not listed")
    stop_reason = args["stop_reason"]
    if not isinstance(stop_reason, str):
        _reject("stop_reason must be a string")
    if len(stop_reason) > 200:
        stop_reason = stop_reason[:197].rstrip() + "..."
    out = {"ranked": list(ranked), "reasons": reasons, "stop_reason": stop_reason}
    swap = args.get("lead_swap_evidence")
    if swap is not None:
        out["lead_swap_evidence"] = _check_lead_swap_evidence(swap)
    if "evidence_ledger" in args:
        out["evidence_ledger"] = args["evidence_ledger"]
    return out


_VALIDATORS = {
    "search": _validate_search,
    "rag": _validate_rag,
    "vet": _validate_vet,
    "expert_opinion": _validate_expert,
    "experience": _validate_experience,
    "finish": _validate_finish,
}


def search_spaces(cfg: Any = None) -> tuple[str, ...]:
    """Spaces offered on search: the active encoders plus fused."""
    return active_encoders(cfg) + ("fused",)


def validate_args(tool: str, args: Any, cfg: Any = None) -> dict[str, Any]:
    """Validate and apply defaults to tool arguments."""
    if tool not in _VALIDATORS:
        _reject(f"unknown tool {tool!r}")
    if not isinstance(args, dict):
        _reject(f"{tool} arguments must be a JSON object")
    if tool == "finish" and ids_finish(cfg):
        extra = set(args) - set(FINISH_IDS_SPEC["parameters"]["properties"])
        if extra:
            _reject(f"unexpected arguments {sorted(extra)}")
        return _validate_finish_ids(args)
    unknown = set(args) - set(TOOL_SPECS[tool]["parameters"]["properties"])
    if unknown:
        _reject(f"unknown argument(s) for {tool}: {sorted(unknown)}")
    validated = _VALIDATORS[tool](args)
    if tool == "search" and getattr(cfg, "retrievers", None):
        allowed = search_spaces(cfg)
        if validated.get("space") not in allowed:
            _reject(f"space must be one of {list(allowed)}")
    return validated
