from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
OUTCOMES = (
    "FINISHED",
    "NO_FINISH",
    "INVALID_LIST",
    "CONTEXT_CAP",
    "FATAL",
    "PAUSED",
)
RESULT_SCHEMA = "agent-case-result/1"
TOP_LEVEL = (
    "schema",
    "run",
    "arm",
    "config_hash",
    "provider",
    "model",
    "dataset",
    "view",
    "query",
    "outcome",
    "censored",
    "ranked",
    "stop_reason",
    "failure",
    "usage",
    "cards",
    "trace",
)
OPTIONAL_TOP = frozenset({"tool_log"})
RANK_KEYS = ("rank", "slide_id", "reason", "evidence")
USAGE_KEYS = (
    "turns",
    "retries",
    "elapsed_s",
    "completion_tokens",
    "max_prompt_tokens",
)


class RunAbort(Exception):
    """Permanent provider error where retrying cannot succeed."""


class RunHalt(Exception):
    """Run halted due to repeated transport failures or tool crash."""


class RunLocked(Exception):
    """Another process holds the run directory lock."""


class ConfigMismatch(Exception):
    """Run directory belongs to a different configuration."""


def atomic_write_text(path: Path | str, text: str) -> None:
    """Atomically write UTF-8 text to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, target)


class Trace:
    """Structured per-case execution trace."""

    def __init__(self, header: dict[str, Any]) -> None:
        self.header: dict[str, Any] = {"schema": SCHEMA_VERSION, **header}
        self.events: list[dict[str, Any]] = []
        self.outcome: str | None = None
        self.ranked: list[str] | None = None
        self.stop_cause: str | None = None
        self.counters: dict[str, Any] = {}

    def event(self, kind: str, **data: Any) -> dict[str, Any]:
        """Append and return a numbered trace event."""
        ev = {"i": len(self.events), "kind": kind, **data}
        self.events.append(ev)
        return ev

    def finish(
        self,
        outcome: str,
        ranked: list[str] | None,
        stop_cause: str,
        **counters: Any,
    ) -> None:
        """Record final outcome, ranked list, stop cause, and counters."""
        if outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {outcome}")
        self.outcome = outcome
        self.ranked = ranked
        self.stop_cause = stop_cause
        self.counters = counters

    def to_dict(self) -> dict[str, Any]:
        """Serialize trace to a dictionary."""
        out = {
            "header": self.header,
            "events": self.events,
            "outcome": self.outcome,
            "ranked": self.ranked,
            "stop_cause": self.stop_cause,
            "counters": self.counters,
        }
        return out

    def write(self, path: Path) -> None:
        """Write trace JSON atomically."""
        text = json.dumps(self.to_dict(), indent=1, sort_keys=True)
        atomic_write_text(path, text)

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> Trace:
        """Reconstruct a Trace from a deserialized dictionary."""
        t = cls(doc["header"])
        t.header = doc["header"]
        t.events = doc["events"]
        t.outcome = doc["outcome"]
        t.ranked = doc["ranked"]
        t.stop_cause = doc["stop_cause"]
        t.counters = doc["counters"]
        return t


def is_transport_failure(trace: dict[str, Any]) -> bool:
    """Return True if the trace ended due to a transport failure."""
    bad = trace["outcome"] in ("FATAL", "NO_FINISH", "INVALID_LIST")
    cause = str(trace.get("stop_cause") or "")
    return bad and cause.startswith("transport_")


def build_result(
    trace: dict[str, Any],
    trace_path: str,
    censored: bool = False,
) -> dict[str, Any]:
    """Build a validated case-result dictionary from a finished trace."""
    header = trace["header"]
    events = trace["events"]
    cards = [
        {
            "id": e["card"]["id"],
            "tool": e["card"]["tool"],
            "hash": e["card"]["hash"],
            "ok": e["card"]["error"] is None,
        }
        for e in events
        if e["kind"] == "tool_card"
    ]
    finish_card = next(
        (
            e["card"]
            for e in reversed(events)
            if e["kind"] == "tool_card"
            and e["card"]["tool"] == "finish"
            and e["card"]["error"] is None
        ),
        None,
    )
    ranked: list[dict[str, Any]] = []
    stop: str | None = None
    cause = str(trace.get("stop_cause") or "")
    if trace["outcome"] == "FINISHED" and finish_card:
        res = finish_card["result"]
        ranked = [
            {
                "rank": idx,
                "slide_id": sid,
                "reason": res["reasons"][sid]["text"],
                "evidence": list(res["reasons"][sid]["evidence"]),
            }
            for idx, sid in enumerate(res["ranked"], start=1)
        ]
        stop = res["stop_reason"]
    elif (
        trace["outcome"] == "FINISHED"
        and not finish_card
        and cause.startswith("salvage_")
    ):
        sub = cause[len("salvage_") :]
        if sub == "repair":
            ev = (
                next(
                    (
                        e
                        for e in reversed(events)
                        if e.get("kind") == "salvage_repair"
                    ),
                    None,
                )
                or {}
            )
            repairs = list(ev.get("repairs") or [])
            note = ",".join(repairs) if repairs else "minimal"
            ranked = [
                {
                    "rank": idx,
                    "slide_id": sid,
                    "reason": (
                        f"salvage repair ({note}): kept proposed case "
                        f"at rank {idx}"
                    ),
                    "evidence": ["E0"],
                }
                for idx, sid in enumerate(trace.get("ranked") or [], start=1)
            ]
        else:
            ranked = [
                {
                    "rank": idx,
                    "slide_id": sid,
                    "reason": (
                        f"TITAN rank {idx} kept: agent ended by {sub} "
                        "before a valid finish"
                    ),
                    "evidence": ["E0"],
                }
                for idx, sid in enumerate(trace.get("ranked") or [], start=1)
            ]
        stop = f"salvage:{sub}"
    replies = [e for e in events if e["kind"] == "reply"]
    counters = trace["counters"]
    usage = {
        "turns": counters.get("turns", 0),
        "retries": counters.get("retries", 0),
        "elapsed_s": counters.get("elapsed_s", 0.0),
        "completion_tokens": sum(
            (e["usage"] or {}).get("completion_tokens") or 0 for e in replies
        ),
        "max_prompt_tokens": max(
            [(e["usage"] or {}).get("prompt_tokens") or 0 for e in replies]
            or [0]
        ),
    }
    failure = None if trace["outcome"] == "FINISHED" else {"cause": cause}
    out: dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "run": header.get("run"),
        "arm": header.get("arm"),
        "config_hash": header.get("config_hash"),
        "provider": header.get("provider"),
        "model": header.get("model"),
        "dataset": header.get("dataset"),
        "view": header.get("view"),
        "query": header["opaque_query_id"],
        "outcome": trace["outcome"],
        "censored": censored,
        "ranked": ranked,
        "stop_reason": stop,
        "failure": failure,
        "usage": usage,
        "cards": cards,
        "trace": trace_path,
    }
    for ev in reversed(events):
        if ev.get("kind") == "tool_log":
            out["tool_log"] = list(ev.get("entries") or [])
            break
    return out


def validate_result(doc: dict[str, Any]) -> list[str]:
    """Validate a case-result dict against the output contract."""
    problems: list[str] = []
    if doc.get("schema") != RESULT_SCHEMA:
        problems.append(f"schema must be {RESULT_SCHEMA}")
    for key in TOP_LEVEL:
        if key not in doc:
            problems.append(f"missing {key}")
    if problems:
        return problems
    extra = set(doc) - set(TOP_LEVEL) - OPTIONAL_TOP
    if extra:
        problems.append(f"unexpected keys {sorted(extra)}")
    if not isinstance(doc["censored"], bool):
        problems.append("censored must be a boolean")
    cause = str((doc["failure"] or {}).get("cause", ""))
    if doc["censored"] and not cause.startswith("transport_"):
        problems.append("only a transport failure may be censored")
    if doc["outcome"] not in OUTCOMES:
        problems.append(f"unknown outcome {doc['outcome']}")
    if doc["outcome"] == "FINISHED":
        ranks = [r["rank"] for r in doc["ranked"]]
        if len(doc["ranked"]) != 5 or ranks != [1, 2, 3, 4, 5]:
            problems.append("FINISHED needs 5 ranked rows numbered 1 to 5")
        if len({r["slide_id"] for r in doc["ranked"]}) != len(doc["ranked"]):
            problems.append("ranked ids repeat")
        for row in doc["ranked"]:
            bad_keys = set(row) != set(RANK_KEYS)
            if bad_keys or not row["evidence"] or not row["reason"]:
                problems.append(f"bad ranked row {row.get('slide_id')}")
        if doc["failure"] is not None or not doc["stop_reason"]:
            problems.append("FINISHED needs no failure and a stop reason")
    else:
        if doc["ranked"] or doc["failure"] is None:
            problems.append(
                "non-FINISHED result needs failure and empty ranked"
            )
    if set(doc["usage"]) != set(USAGE_KEYS):
        problems.append("usage keys")
    known = {c["id"] for c in doc["cards"]} | {"E0"}
    for row in doc["ranked"]:
        for cid in row["evidence"]:
            if cid not in known:
                problems.append(f"{row['slide_id']} cites unknown card {cid}")
    return problems


def dumps(doc: dict[str, Any]) -> str:
    """Serialize result dict as deterministic JSON."""
    text = json.dumps(doc, sort_keys=True, indent=1)
    return text
