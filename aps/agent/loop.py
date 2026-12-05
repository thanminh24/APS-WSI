from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable

from aps.agent.card import (
    EXPERIENCE_CAP,
    EXPERT_OPINION_CAP,
    FINISH_REFUSAL_CAP,
    RAG_CAP,
    SEARCH_CAP_K10,
    SEARCH_CAP_K20,
    VET_CAP,
    canonical,
    estimate_tokens,
    fit_to_token_cap,
    make_card,
)
from aps.agent.card import (
    REPLY_RESERVE as _RESERVE,
)
from aps.agent.tools import ToolContext, ToolError
from aps.agent.tools import registry as default_registry
from aps.agent.tools.finish import repair, start_list_ids
from aps.agent.tools.specs import openai_tools, repair_args, validate_args
from aps.agent.trace import Trace
from aps.agent.transport import RealClock, TransportError
from aps.config import Config
from aps.retrieval.fusion import ensure_fusion

BACKOFF = (5, 10, 20, 40, 60)
REQUEST_TIMEOUT_S = 300
SOFT_NOTICE = (
    "Budget notice: you have {n} replies left. Call finish within them; "
    "use a reply on another tool only if it can change which five cases "
    "you list."
)
LAST_NOTICE = (
    "Last reply: only finish is available now. Submit exactly five distinct "
    "bank ids, best first, with reasons and a stop reason, from what you "
    "have already seen."
)
REPAIR_MSG = (
    "Your reply contained no tool call. Call exactly one tool ({names}) "
    "using the tool-call interface."
)


def _tool_names_text(tools: list[dict[str, Any]]) -> str:
    """Join tool names as readable text ("a, b or c")."""
    n = [t["function"]["name"] for t in tools]
    if len(n) == 1:
        return n[0]
    return ", ".join(n[:-1]) + " or " + n[-1]


def conservative_token_count(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> int:
    """Upper-bound prompt token count from UTF-8 JSON bytes."""
    raw = json.dumps(
        {"messages": messages, "tools": tools}, ensure_ascii=False
    ).encode("utf-8")
    tokens = len(raw) // 2 + 1
    return tokens


def _fit_with_reserve(
    result: dict[str, Any],
    *,
    tool: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    context_cap: int,
    reserve: int = _RESERVE,
    hard_cap: int | None = None,
) -> dict[str, Any]:
    """Shrink a tool result so the context keeps room for the reply."""
    out = dict(result)
    if hard_cap is not None:
        out = fit_to_token_cap(out, hard_cap, tool=tool)
    used = conservative_token_count(messages, tools or [])
    room = max(0, int(context_cap) - used - int(reserve))
    if room <= 0:
        return {
            "truncated": {
                "tool": tool,
                "note": (
                    f"{tool} result omitted: no room left under context cap "
                    f"with {reserve}-token reply reserve"
                ),
                "dropped": ["entire_result"],
            }
        }
    if estimate_tokens(out) <= room:
        return out
    return fit_to_token_cap(out, room, tool=tool)


@dataclass
class CaseState:
    """Resumable per-case loop state."""

    messages: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    elapsed: float = 0.0
    card_n: int = 0
    retries: int = 0
    last_finish_invalid: bool = False
    last_finish_proposal: dict[str, Any] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize loop state to a dictionary."""
        return {
            "messages": self.messages,
            "turns": self.turns,
            "elapsed": self.elapsed,
            "card_n": self.card_n,
            "retries": self.retries,
            "last_finish_invalid": self.last_finish_invalid,
            "last_finish_proposal": self.last_finish_proposal,
            "events": self.events,
        }

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> CaseState:
        """Restore CaseState from a serialized dictionary."""
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in doc.items() if k in known}
        return cls(**filtered)


@dataclass
class CaseResult:
    """Result of running one case through the agent loop."""

    outcome: str
    ranked: list[str] | None
    turns: int
    trace: Trace
    state: CaseState


def _budget_status(
    cfg: Config, state: CaseState, elapsed: float
) -> dict[str, Any]:
    """Turns and minutes used so far, shown to the model."""
    return {
        "turns_used": state.turns,
        "turns_max": cfg.max_turns,
        "minutes_used": round(elapsed / 60, 1),
        "minutes_max": cfg.wall_seconds // 60,
    }


def _classify_route(ctx: ToolContext) -> str:
    """Return "disputed" when the encoders disagree, else "verify"."""
    cache = ctx.cache or {}
    if "fusion_disputed" in cache:
        disputed = bool(cache["fusion_disputed"])
    else:
        disputed = bool(ensure_fusion(ctx)["result"].disputed)
    return "disputed" if disputed else "verify"


def _as_args_dict(raw: Any) -> dict[str, Any]:
    """Return tool arguments as a dict, parsing JSON text if needed."""
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
        return {"raw": parsed}
    except (TypeError, json.JSONDecodeError):
        return {"raw": str(raw)[:500]}


def _card_token_cap(tool: str, args: Any, error: Any) -> int | None:
    """Token cap for one tool's evidence card."""
    if tool == "search":
        k = int((args or {}).get("k") or 10)
        return SEARCH_CAP_K10 if k <= 10 else SEARCH_CAP_K20
    if tool == "vet":
        return VET_CAP
    if tool == "rag":
        return RAG_CAP
    if tool == "expert_opinion":
        return EXPERT_OPINION_CAP
    if tool == "experience":
        return EXPERIENCE_CAP
    if tool == "finish" and error is not None:
        return FINISH_REFUSAL_CAP
    return None


class _CaseRun:
    """State and steps of one query's agent loop."""

    def __init__(
        self,
        ctx: ToolContext,
        transport: Any,
        cfg: Config,
        system_prompt: str,
        dossier: dict[str, Any],
        *,
        registry: dict[str, Callable] | None,
        clock: Any,
        state: CaseState | None,
        on_event: Callable[[dict[str, Any]], None] | None,
        header: dict[str, Any] | None,
    ) -> None:
        self.ctx = ctx
        self.transport = transport
        self.cfg = cfg
        self.dossier = dossier
        self.reg = registry if registry is not None else default_registry(cfg)
        self.clk = clock or RealClock()
        self.tools = openai_tools(cfg)
        self.finish_only = [
            t for t in self.tools if t["function"]["name"] == "finish"
        ]
        self.t0 = self.clk.now()
        self.resumed = state is not None
        if state is None:
            init_user = canonical(
                {
                    "card": dossier,
                    "budget": _budget_status(cfg, CaseState(), 0.0),
                }
            )
            state = CaseState(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": init_user},
                ]
            )
        self.state = state
        self.on_event = on_event
        self.trace = Trace(
            {
                "opaque_query_id": ctx.opaque_id,
                "view": cfg.view,
                "dataset": cfg.dataset,
                "model": cfg.model,
                "provider": cfg.cache_label,
                "dossier": dossier,
                **(header or {}),
            }
        )
        self.trace.events = state.events
        self.route_reason = _classify_route(ctx)
        self.max_turns = int(cfg.max_turns)
        if self.route_reason == "verify":
            self.max_turns = min(self.max_turns, int(cfg.verify_turns))
        self.emit(
            "route",
            route_kind="cook",
            reason=self.route_reason,
            turns_max=self.max_turns,
        )

    def emit(self, kind: str, **data: Any) -> dict[str, Any]:
        """Add an event to the trace and pass it to the listener."""
        ev = self.trace.event(kind, **data)
        if self.on_event is not None:
            self.on_event(ev)
        return ev

    def elapsed(self) -> float:
        """Seconds spent on this case, including earlier resumed runs."""
        return self.state.elapsed + (self.clk.now() - self.t0)

    def stop_outcome(self) -> str:
        """Outcome when the case stops without a valid finish."""
        return "INVALID_LIST" if self.state.last_finish_invalid else "NO_FINISH"

    def _transport_attr(self, name: str) -> Any:
        """Read a flag from the transport or the transport it wraps."""
        val = getattr(self.transport, name, None)
        if val is not None:
            return val
        inner = getattr(self.transport, "inner", None)
        return getattr(inner, name, None) if inner is not None else None

    def _salvage_e0(self) -> list[str] | None:
        """The start list (E0) used when the agent gives no valid finish."""
        start_k = int(self.cfg.start_k)
        if self.cfg.layout_engine:
            computed = start_list_ids(self.ctx, start_k)
            if computed is not None and len(computed) == start_k:
                return list(computed)
        rows = ((self.dossier or {}).get("result") or {}).get("rows") or []
        from_card = [
            r["slide_id"]
            for r in rows[:start_k]
            if isinstance(r, dict) and r.get("slide_id")
        ]
        if len(from_card) == start_k:
            return from_card
        computed = start_list_ids(self.ctx, start_k)
        if computed is not None and len(computed) == start_k:
            return list(computed)
        return None

    def _close(
        self, outcome: str, ranked: list[str] | None, cause: str
    ) -> CaseResult:
        """Seal the trace with the outcome and build the case result."""
        st = self.state
        st.elapsed = self.elapsed()
        self.trace.finish(
            outcome,
            ranked,
            cause,
            turns=st.turns,
            elapsed_s=round(st.elapsed, 1),
            retries=st.retries,
            resumed=self.resumed,
        )
        return CaseResult(outcome, ranked, st.turns, self.trace, st)

    def end(
        self, outcome: str, ranked: list[str] | None, cause: str
    ) -> CaseResult:
        """Log the tool summary, fall back to E0 if needed, and close."""
        st = self.state
        self.emit(
            "tool_log", entries=list(self.ctx.cache.get("tool_log") or [])
        )
        self.emit(
            "route_turns",
            reason=self.route_reason,
            turns_used=st.turns,
            turns_max=self.max_turns,
        )
        salvage_ok = (
            ranked is None
            and cause in ("context_cap", "turn_limit", "wall_limit")
            and outcome in ("CONTEXT_CAP", "NO_FINISH", "INVALID_LIST")
        )
        if not salvage_ok:
            return self._close(outcome, ranked, cause)
        e0 = self._salvage_e0()
        if e0 is not None and st.last_finish_proposal:
            repaired, repairs = repair(self.ctx, st.last_finish_proposal, e0)
            if repaired is not None:
                self.emit(
                    "salvage_repair",
                    cause=cause,
                    ranked=repaired,
                    repairs=list(repairs),
                    problems=list(
                        st.last_finish_proposal.get("problems") or []
                    ),
                )
                return self._close("FINISHED", repaired, "salvage_repair")
            self.emit(
                "salvage_repair_fallback",
                cause=cause,
                repairs=list(repairs),
                problems=list(st.last_finish_proposal.get("problems") or []),
            )
        if e0 is not None:
            self.emit("salvage", cause=cause, ranked=e0)
            return self._close("FINISHED", e0, f"salvage_{cause}")
        return self._close(outcome, ranked, cause)

    def emit_card(
        self,
        call_id: str,
        tool: str,
        args: Any,
        result: dict[str, Any] | None,
        error: dict[str, Any] | None,
        prov: dict[str, Any] | None,
        turn_tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Fit a tool result into an evidence card and add it to the chat."""
        st = self.state
        st.card_n += 1
        if result is not None:
            result = _fit_with_reserve(
                result,
                tool=tool,
                messages=st.messages,
                tools=turn_tools,
                context_cap=int(self.cfg.context_cap_tokens),
                hard_cap=_card_token_cap(tool, args, error),
            )
        card = make_card(
            f"E{st.card_n}",
            tool,
            args,
            result,
            error,
            prov,
            cap=self.cfg.payload_cap_chars,
        )
        self.emit("tool_card", card=card)
        msg_body = canonical(
            {
                "card": card,
                "budget": _budget_status(self.cfg, st, self.elapsed()),
            }
        )
        st.messages.append(
            {"role": "tool", "tool_call_id": call_id, "content": msg_body}
        )
        return card

    def _call_tool(
        self, call: dict[str, Any], meta: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Parse, validate and run one tool call."""
        name = call["name"]
        raw = call["arguments"]
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError as exc:
            raise ToolError(
                "bad_arguments",
                f"arguments are not valid JSON: {exc.msg}",
            ) from exc
        args, repaired = repair_args(name, args, self.cfg)
        if repaired:
            meta["prov"] = {"repaired_arguments": repaired}
        args = validate_args(name, args, self.cfg)
        if name not in self.reg:
            raise ToolError("unknown_tool", f"tool {name!r} is disabled")
        return args, self.reg[name](self.ctx, args)

    def _finish(
        self,
        call: dict[str, Any],
        args: dict[str, Any],
        result: dict[str, Any],
        prov: dict[str, Any] | None,
        turn_tools: list[dict[str, Any]],
    ) -> list[str] | None:
        """Handle a finish call; return a result when the case ends."""
        st = self.state
        if result.get("problems"):
            self.emit_card(
                call["id"],
                "finish",
                args,
                None,
                {
                    "code": "invalid_list",
                    "message": "; ".join(result["problems"]),
                },
                prov,
                turn_tools,
            )
            st.last_finish_invalid = True
            st.last_finish_proposal = {
                "ranked": list(result.get("ranked") or []),
                "reasons": dict(result.get("reasons") or {}),
                "stop_reason": str(
                    result.get("stop_reason") or args.get("stop_reason") or ""
                ),
                "problems": list(result["problems"]),
                "label_ranking": list(
                    result.get("label_ranking")
                    or args.get("label_ranking")
                    or []
                ),
            }
            return None
        body = {k: v for k, v in result.items() if k != "problems"}
        self.emit_card(call["id"], "finish", args, body, None, prov, turn_tools)
        st.last_finish_proposal = None
        ranked = list(result["ranked"])
        if result.get("label_ranking") is not None:
            self.ctx.cache["label_ranking"] = list(result["label_ranking"])
            self.ctx.cache["label_ranking_engine"] = {
                "ranked": ranked,
                "reasons": dict(result.get("reasons") or {}),
            }
            self.emit(
                "label_ranking_finish",
                label_ranking=list(result["label_ranking"]),
                ranked=ranked,
            )
        return ranked

    def handle_call(
        self, call: dict[str, Any], turn_tools: list[dict[str, Any]]
    ) -> list[str] | None:
        """Run one tool call and record its card or refusal."""
        name = call["name"]
        meta: dict[str, Any] = {}
        try:
            args, result = self._call_tool(call, meta)
        except ToolError as exc:
            self.emit_card(
                call["id"],
                name,
                _as_args_dict(call["arguments"]),
                None,
                {"code": exc.code, "message": exc.message},
                meta.get("prov"),
                turn_tools,
            )
            if name == "finish":
                self.state.last_finish_invalid = True
            return None
        prov = meta.get("prov")
        if name == "finish":
            return self._finish(call, args, result, prov, turn_tools)
        self.emit_card(call["id"], name, args, result, None, prov, turn_tools)
        if name == "search":
            pending = list(self.ctx.cache.pop("trace_events_pending", []) or [])
            for ev in pending:
                kind = str(ev.pop("kind", "search_wasted") or "search_wasted")
                self.emit(kind, **ev)
        return None

    def turn_tools(self) -> list[dict[str, Any]]:
        """Tools offered this turn, with notices when turns run low."""
        left = self.max_turns - self.state.turns
        note = {1: LAST_NOTICE, 3: SOFT_NOTICE.format(n=left)}.get(left)
        if note and not any(
            m.get("content") == note for m in self.state.messages
        ):
            self.state.messages.append({"role": "user", "content": note})
            self.emit("finish_notice", replies_left=left)
        return self.finish_only if left == 1 else self.tools

    def request(self, turn_tools: list[dict[str, Any]], est: int) -> Any:
        """Return the model reply, or a CaseResult when the case must end."""
        cfg = self.cfg
        attempt = 0
        while True:
            remaining = cfg.wall_seconds - self.elapsed()
            if remaining <= 0:
                return self.end(
                    self.stop_outcome(), None, "transport_wall_limit"
                )
            try:
                reply = self.transport.chat(
                    self.state.messages,
                    turn_tools,
                    min(remaining, REQUEST_TIMEOUT_S),
                )
                if reply is not None:
                    return reply
            except TransportError as exc:
                if (
                    exc.code == 400
                    and "exceeds the available context size" in str(exc)
                ):
                    self.emit(
                        "context_cap",
                        estimated_tokens=est,
                        message=str(exc)[:200],
                    )
                    return self.end("CONTEXT_CAP", None, "context_cap")
                if not exc.retryable:
                    self.emit("fatal", code=exc.code, message=str(exc)[:200])
                    return self.end("FATAL", None, f"transport_{exc.code}")
                wait = BACKOFF[min(attempt, len(BACKOFF) - 1)]
                self.state.retries += 1
                self.emit(
                    "retry", code=exc.code, wait_s=wait, attempt=attempt + 1
                )
                attempt += 1
                if self.elapsed() + wait >= cfg.wall_seconds:
                    return self.end(
                        self.stop_outcome(), None, "transport_wall_limit"
                    )
                self.clk.sleep(wait)

    def record_reply(self, reply: Any, est: int) -> None:
        """Count the turn and log transport retries for this reply."""
        st = self.state
        st.turns += 1
        warm_t = self._transport_attr("last_warm_retry_temperature")
        if warm_t is not None:
            self.emit("warm_retry", temperature=warm_t)
        trunc_meta = self._transport_attr("last_multi_tool_truncate")
        if trunc_meta:
            self.emit("multi_tool_truncate", **dict(trunc_meta))
        self.emit(
            "reply",
            turn=st.turns,
            content=reply.content,
            tool_calls=reply.tool_calls,
            usage=reply.usage,
            cached=reply.cached,
            estimated_tokens=est,
        )

    def append_assistant(self, reply: Any) -> None:
        """Add the model's reply to the chat history."""
        asst: dict[str, Any] = {"role": "assistant", "content": reply.content}
        if reply.reasoning_content:
            asst["reasoning_content"] = reply.reasoning_content
        if reply.tool_calls:
            asst["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {
                        "name": c["name"],
                        "arguments": c["arguments"],
                    },
                }
                for c in reply.tool_calls
            ]
        self.state.messages.append(asst)

    def run(
        self,
        stop_file: Path | None,
        on_turn: Callable[[CaseState], None] | None,
        count_tokens: Callable[[list, list], int],
    ) -> CaseResult:
        """Ask the model and run its tools until the case ends."""
        cfg = self.cfg
        st = self.state
        while True:
            if stop_file is not None and Path(stop_file).exists():
                return self.end("PAUSED", None, "stop_file")
            if st.turns >= self.max_turns:
                return self.end(self.stop_outcome(), None, "turn_limit")
            if self.elapsed() >= cfg.wall_seconds:
                return self.end(self.stop_outcome(), None, "wall_limit")
            est = count_tokens(st.messages, self.tools)
            if est > cfg.context_cap_tokens:
                self.emit(
                    "context_cap",
                    estimated_tokens=est,
                    cap=cfg.context_cap_tokens,
                )
                return self.end("CONTEXT_CAP", None, "context_cap")
            turn_tools = self.turn_tools()
            reply = self.request(turn_tools, est)
            if isinstance(reply, CaseResult):
                return reply
            self.record_reply(reply, est)
            if self.elapsed() > cfg.wall_seconds:
                return self.end("NO_FINISH", None, "wall_limit")
            self.append_assistant(reply)
            done: list[str] | None = None
            if not reply.tool_calls:
                st.messages.append(
                    {
                        "role": "user",
                        "content": REPAIR_MSG.format(
                            names=_tool_names_text(turn_tools)
                        ),
                    }
                )
                self.emit("repair")
            else:
                if len(reply.tool_calls) > 1:
                    self.emit(
                        "multi_tool_truncated",
                        n=len(reply.tool_calls),
                        kept=reply.tool_calls[0]["name"],
                        dropped=[c["name"] for c in reply.tool_calls[1:6]],
                    )
                try:
                    done = self.handle_call(reply.tool_calls[0], turn_tools)
                except Exception as exc:
                    self.emit(
                        "fatal",
                        code="tool_exception",
                        message=f"{type(exc).__name__}: {str(exc)[:200]}",
                    )
                    return self.end("FATAL", None, "tool_exception")
            if self.elapsed() > cfg.wall_seconds:
                self.emit("deadline", after="tool_call")
                return self.end("NO_FINISH", None, "wall_limit")
            if on_turn is not None:
                st.elapsed = self.elapsed()
                self.t0 = self.clk.now()
                st.events = self.trace.events
                on_turn(st)
            if done:
                return self.end("FINISHED", done, "finish")


def run_case(
    ctx: ToolContext,
    transport: Any,
    cfg: Config,
    system_prompt: str,
    dossier: dict[str, Any],
    *,
    registry: dict[str, Callable] | None = None,
    clock: Any = None,
    stop_file: Path | None = None,
    state: CaseState | None = None,
    on_turn: Callable[[CaseState], None] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    count_tokens: Callable[[list, list], int] = conservative_token_count,
    header: dict[str, Any] | None = None,
) -> CaseResult:
    """Run one query through the agent loop and return its result."""
    case = _CaseRun(
        ctx,
        transport,
        cfg,
        system_prompt,
        dossier,
        registry=registry,
        clock=clock,
        state=state,
        on_event=on_event,
        header=header,
    )
    result = case.run(stop_file, on_turn, count_tokens)
    return result
