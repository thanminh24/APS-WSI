from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import json
from pathlib import Path
import shutil
import threading
import traceback
from typing import Any, Callable

import numpy as np

from aps.agent.card import opaque_id, start_card
from aps.agent.loop import CaseResult, CaseState, run_case
from aps.agent.prompt import system_prompt
from aps.agent.tools import ToolContext
from aps.agent.tools.experience import (
    load_memory_doc,
    maybe_grow,
    online_only_memory,
)
from aps.agent.tools.expert import UnavailableBackend
from aps.agent.tools.finish import start_list_ids
from aps.agent.trace import (
    ConfigMismatch,
    RunAbort,
    RunHalt,
    RunLocked,
    atomic_write_text,
    build_result,
    dumps,
    is_transport_failure,
    validate_result,
)
from aps.config import (
    ENCODERS,
    Config,
    config_hash,
    knowledge_dataset,
    paths,
    to_dict,
)
from aps.retrieval.bank import (
    Bank,
    eligible_bank,
    first_list,
    label_of,
    open_bank,
    row_meta,
)
from aps.retrieval.fusion import (
    choose_sharpening,
    compute_trust,
    pooled_weight_params,
    write_trust_json,
)
from aps.retrieval.knowledge import KnowledgeBase, load_criteria

try:
    import fcntl
except ImportError:
    fcntl = None

PERMANENT_TRANSPORT_ERRORS = frozenset(
    {"transport_400", "transport_401", "transport_403", "transport_404"}
)
MAX_REQUEUE = 3
MAX_CONSECUTIVE_TRANSPORT = 3
MAX_CENSORED_SHARE = 0.05
MAX_CONSECUTIVE_CRASHES = 3


@contextlib.contextmanager
def run_lock(run_dir: Path):
    """Acquire an exclusive file lock on run_dir/.lock."""
    target = Path(run_dir)
    target.mkdir(parents=True, exist_ok=True)
    lock_file = (target / ".lock").open("a+")
    try:
        if fcntl is not None:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        lock_file.close()
        raise RunLocked(f"{target} is in use by another run") from exc
    try:
        yield
    finally:
        if fcntl is not None:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
        lock_file.close()


def _load_resources(cfg: Config) -> dict[str, Any]:
    """Load criteria, calibration answers and memory for enabled tools."""
    out: dict[str, Any] = {
        "criteria": None,
        "contrast_answers": None,
        "experience": None,
    }
    disabled = set(cfg.disabled_tools or ())
    if "expert_opinion" not in disabled:
        table = load_criteria(cfg)
        view_block = table["views"].get(knowledge_dataset(cfg))
        out["criteria"] = {
            "version": table["version"],
            "status": table["status"],
            **(view_block or {"pairs": []}),
        }
        if cfg.contrast_answers:
            raw = json.loads(
                Path(cfg.contrast_answers).read_text(encoding="utf-8")
            )
            answers = raw.get("answers") or {}
            if not answers:
                raise ValueError("contrast_answers is empty")
            out["contrast_answers"] = answers
    if "experience" not in disabled and "rag" not in disabled:
        if cfg.experience_memory:
            out["experience"] = load_memory_doc(
                Path(cfg.experience_memory), cfg
            )
        else:
            out["experience"] = online_only_memory(cfg)
    return out


def build_context(
    cfg: Config,
    query_id: str,
    *,
    bank: Bank | None = None,
    knowledge_fn: Callable | None = None,
    morphology: Any = None,
    query_vectors: dict[str, np.ndarray] | None = None,
    query_latents: Any = None,
    resources: dict[str, Any] | None = None,
) -> ToolContext:
    """Build a ToolContext for one query from a preloaded Bank or catalog."""
    loaded = bank or open_bank(cfg)
    elig = eligible_bank(loaded, query_id)
    ids = [r["slide_id"] for r in elig]
    labels = {r["slide_id"]: label_of(cfg, r) for r in elig}
    meta = {r["slide_id"]: row_meta(r) for r in elig}
    q_row = loaded.slides.get(query_id, {"slide_id": query_id})
    vectors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sp in ENCODERS:
        mat = np.stack([loaded.vectors[sp][sid] for sid in ids])
        if query_vectors is not None and sp in query_vectors:
            q_vec = np.asarray(query_vectors[sp], dtype=np.float32).reshape(-1)
        else:
            q_vec = loaded.vectors[sp][query_id]
        vectors[sp] = (mat, q_vec)
    wanted = set(ids)
    docs = {
        sid: [d for d in items if not d["kind"].startswith("llava")]
        for sid, items in loaded.documents.items()
        if sid in wanted
    }
    docs = {sid: items for sid, items in docs.items() if items}
    res = resources if resources is not None else _load_resources(cfg)
    if knowledge_fn is None:
        kb = KnowledgeBase(paths(cfg).knowledge_dir)
        kb_ds = knowledge_dataset(cfg)

        def _kb_fn(text: str, _ds: str, limit: int) -> dict[str, Any]:
            return kb.retrieve_passages(text, kb_ds, k=limit)

        kfn: Callable | None = _kb_fn
    else:
        kb_ds = knowledge_dataset(cfg)

        def _kfn(text: str, _ds: str, limit: int) -> Any:
            return knowledge_fn(text, kb_ds, limit)

        kfn = _kfn
    if morphology is not None:
        bound_morph = morphology.bind(query_id, query_latents=query_latents)
    else:
        bound_morph = UnavailableBackend()
    ctx = ToolContext(
        cfg=cfg,
        query_id=query_id,
        opaque_id=opaque_id(cfg, query_id),
        ids=ids,
        labels=labels,
        vectors=vectors,
        documents=docs,
        knowledge_fn=kfn,
        morphology=bound_morph,
        n_classes=len(set(labels.values())),
        meta=meta,
        query_meta=row_meta(q_row),
        **res,
    )
    return ctx


def _bank_wide_context(cfg: Config, bank: Bank) -> ToolContext:
    """A ToolContext over the whole bank, used for trust and sharpening."""
    rows = [
        r
        for r in bank.bank_rows
        if r["dataset_id"] == cfg.dataset
        and int(
            r.get("eval_include") if r.get("eval_include") is not None else 1
        )
        == 1
    ]
    rows.sort(key=lambda r: r["slide_id"])
    ids = [r["slide_id"] for r in rows]
    labels = {r["slide_id"]: label_of(cfg, r) for r in rows}
    meta = {r["slide_id"]: row_meta(r) for r in rows}
    vectors = {}
    for sp in ENCODERS:
        mat = np.stack([bank.vectors[sp][sid] for sid in ids])
        vectors[sp] = (mat, mat[0])
    ctx = ToolContext(
        cfg=cfg,
        query_id="__bank__",
        opaque_id="__bank__",
        ids=ids,
        labels=labels,
        vectors=vectors,
        n_classes=len(set(labels.values())),
        meta=meta,
    )
    return ctx


def run_one(
    cfg: Config,
    query_id: str,
    transport: Any,
    *,
    bank: Bank | None = None,
    morphology: Any = None,
    knowledge_fn: Callable | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    query_vectors: dict[str, np.ndarray] | None = None,
    query_latents: Any = None,
) -> CaseResult:
    """Run a single query end-to-end with optional streaming event callback."""
    loaded = bank or open_bank(cfg)
    ctx = build_context(
        cfg,
        query_id,
        bank=loaded,
        knowledge_fn=knowledge_fn,
        morphology=morphology,
        query_vectors=query_vectors,
        query_latents=query_latents,
    )
    bctx = _bank_wide_context(cfg, loaded)
    run_trust = _run_trust(bctx)
    _seed_fusion(ctx, run_trust)
    dossier = start_card(ctx, bank=loaded)
    if on_event is not None:
        on_event({"kind": "start_card", "card": dossier})
    prompt = system_prompt(cfg)
    res = run_case(
        ctx,
        transport,
        cfg,
        prompt,
        dossier,
        on_event=on_event,
        header={"config_hash": config_hash(cfg), "arm": "full"},
    )
    return res


def _run_trust(bctx) -> dict:
    """Encoder trust, sharpening and fusion weights for the whole run."""
    trust = compute_trust(bctx)
    trust["sharpening"] = choose_sharpening(bctx)
    trust["fusion_weights"] = pooled_weight_params()
    return trust


def _seed_fusion(ctx, trust: dict) -> None:
    """Put the run-wide trust and fusion settings in a case's cache."""
    ctx.cache["trust"] = trust
    ctx.cache["fusion_sharpening"] = trust["sharpening"]
    ctx.cache["fusion_weight_params"] = trust["fusion_weights"]


def _check_identity(
    run_dir: Path,
    chash: str,
    label: str,
    scheduled: list[str],
) -> None:
    """Refuse to reuse run_dir for another config, arm or query set."""
    cfg_file = run_dir / "config.json"
    sched_file = run_dir / "scheduled_ids.json"
    if cfg_file.exists():
        old = json.loads(cfg_file.read_text(encoding="utf-8"))
        if old.get("config_hash") != chash or old.get("label") != label:
            raise ConfigMismatch(f"{run_dir.name}: config or arm mismatch")
    if sched_file.exists():
        old_ids = json.loads(sched_file.read_text(encoding="utf-8"))
        if old_ids != sorted(scheduled):
            raise ConfigMismatch(f"{run_dir.name}: scheduled ids differ")


def _crash_fingerprint(exc: BaseException) -> str:
    """Short hash of an exception's type, place and message."""
    tb = traceback.extract_tb(exc.__traceback__)
    last = tb[-1] if tb else None
    where = f"{last.filename}:{last.lineno}:{last.name}" if last else "no-tb"
    raw = f"{type(exc).__name__}|{where}|{str(exc)[:240]}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def run_view(
    cfg: Config,
    run_dir: Path,
    transport: Any,
    query_ids: list[str],
    *,
    label: str = "full",
    workers: int = 1,
    morphology: Any = None,
    knowledge_fn: Callable | None = None,
    stop_file: Path | None = None,
    base_only: bool = False,
    dry_run: bool = False,
    layout_only: bool = False,
) -> dict[str, Any]:
    """Run all scheduled query_ids for a view into run_dir."""
    target = Path(run_dir)
    with run_lock(target):
        return _run_view_locked(
            cfg,
            target,
            transport,
            query_ids,
            label=label,
            workers=workers,
            morphology=morphology,
            knowledge_fn=knowledge_fn,
            stop_file=stop_file,
            base_only=base_only,
            dry_run=dry_run,
            layout_only=layout_only,
        )


def _titan_rows(cfg: Config, bank: Bank, qid: str) -> list[dict[str, Any]]:
    """TITAN top-k rows for one query (the base list)."""
    return [
        {
            "rank": n.rank,
            "slide_id": n.slide_id,
            "reason": f"TITAN rank {n.rank} (sim={n.similarity:.4f})",
            "evidence": ["E0"],
        }
        for n in first_list(bank, qid, encoder="titan", k=cfg.start_k)
    ]


def _layout_rows(
    cfg: Config, bank: Bank, qid: str, trust: dict
) -> list[dict[str, Any]]:
    """The Layout Engine's arranged list for one query, with no agent."""
    ctx = build_context(cfg, qid, bank=bank)
    _seed_fusion(ctx, trust)
    ids = start_list_ids(ctx, cfg.start_k) or []
    reasons = ctx.cache.get("arranged_reasons") or {}
    return [
        {
            "rank": i,
            "slide_id": sid,
            "reason": str(reasons.get(sid) or "Layout Engine slot"),
            "evidence": ["E0"],
        }
        for i, sid in enumerate(ids, 1)
    ]


def _run_fixed(
    cfg: Config,
    run_dir: Path,
    query_ids: list[str],
    chash: str,
    label: str,
    rows_for: Callable[[str], list[dict[str, Any]]],
    mode: str,
) -> dict[str, Any]:
    """Write a list per query with no agent (mode base_only or layout_only)."""
    mapping = {opaque_id(cfg, q): q for q in query_ids}
    atomic_write_text(run_dir / "mapping.json", json.dumps(mapping))
    provider, model = (
        ("base", "titan") if mode == "base_only" else ("layout", "layout")
    )
    for qid in query_ids:
        oid = opaque_id(cfg, qid)
        result = {
            "schema": "agent-case-result/1",
            "run": run_dir.name,
            "arm": label,
            "config_hash": chash,
            "provider": provider,
            "model": model,
            "dataset": cfg.dataset,
            "view": cfg.view,
            "query": oid,
            "outcome": "FINISHED",
            "censored": False,
            "ranked": rows_for(qid),
            "stop_reason": mode,
            "failure": None,
            "usage": {
                "turns": 0,
                "retries": 0,
                "elapsed_s": 0.0,
                "completion_tokens": 0,
                "max_prompt_tokens": 0,
            },
            "cards": [],
            "trace": f"cases/{oid}.json",
        }
        atomic_write_text(run_dir / "results" / f"{oid}.json", dumps(result))
    return {"done": len(query_ids), "mode": mode}


def _run_view_locked(
    cfg: Config,
    run_dir: Path,
    transport: Any,
    query_ids: list[str],
    *,
    label: str,
    workers: int,
    morphology: Any,
    knowledge_fn: Callable | None,
    stop_file: Path | None,
    base_only: bool,
    dry_run: bool,
    layout_only: bool = False,
) -> dict[str, Any]:
    """Run a view while holding the run_dir lock."""
    for sub in ("cases", "state", "results"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    chash = config_hash(cfg)
    _check_identity(run_dir, chash, label, query_ids)
    cfg_payload = {**to_dict(cfg), "config_hash": chash, "label": label}
    atomic_write_text(run_dir / "config.json", json.dumps(cfg_payload))
    atomic_write_text(
        run_dir / "scheduled_ids.json", json.dumps(sorted(query_ids))
    )
    bank = open_bank(cfg)
    if base_only:
        return _run_fixed(
            cfg, run_dir, query_ids, chash, label,
            lambda q: _titan_rows(cfg, bank, q), "base_only",
        )
    bctx = _bank_wide_context(cfg, bank)
    run_trust = _run_trust(bctx)
    if layout_only:
        return _run_fixed(
            cfg, run_dir, query_ids, chash, label,
            lambda q: _layout_rows(cfg, bank, q, run_trust), "layout_only",
        )
    write_trust_json(run_dir / "trust.json", run_trust)
    if dry_run:
        return _dry_run(
            cfg, run_dir, bank, query_ids[0], run_trust, knowledge_fn
        )
    _write_mapping(cfg, run_dir, query_ids)
    view = _ViewRun(
        cfg,
        run_dir,
        transport,
        query_ids,
        bank=bank,
        trust=run_trust,
        chash=chash,
        label=label,
        morphology=morphology,
        knowledge_fn=knowledge_fn,
        stop_file=stop_file,
    )
    return view.run(workers)


def _dry_run(cfg, run_dir, bank, q0, trust, knowledge_fn) -> dict[str, Any]:
    """Build the first query's start card and prompt, without a model."""
    ctx0 = build_context(cfg, q0, bank=bank, knowledge_fn=knowledge_fn)
    _seed_fusion(ctx0, trust)
    card0 = start_card(ctx0, bank=bank)
    doc = {
        "query": q0,
        "start_card_hash": card0["hash"],
        "prompt_chars": len(system_prompt(cfg)),
        "expert_opinion_enabled": "expert_opinion" not in cfg.disabled_tools,
        "disabled_tools": list(cfg.disabled_tools),
    }
    atomic_write_text(run_dir / "dry_run.json", json.dumps(doc, indent=2))
    return {
        "done": 0,
        "dry_run": True,
        "start_card_hash": card0["hash"],
        "expert_opinion_enabled": doc["expert_opinion_enabled"],
        "disabled_tools": doc["disabled_tools"],
    }


def _write_mapping(cfg: Config, run_dir: Path, query_ids: list[str]) -> None:
    """Add opaque id to query id pairs to mapping.json."""
    map_file = run_dir / "mapping.json"
    mapping = (
        json.loads(map_file.read_text(encoding="utf-8"))
        if map_file.exists()
        else {}
    )
    for q in query_ids:
        mapping[opaque_id(cfg, q)] = q
    atomic_write_text(map_file, json.dumps(mapping))


class _ViewRun:
    """Runs every query of one view on a thread pool, with resume and halts."""

    def __init__(
        self,
        cfg: Config,
        run_dir: Path,
        transport: Any,
        query_ids: list[str],
        *,
        bank: Any,
        trust: dict,
        chash: str,
        label: str,
        morphology: Any,
        knowledge_fn: Callable | None,
        stop_file: Path | None,
    ) -> None:
        self.cfg = cfg
        self.run_dir = run_dir
        self.transport = transport
        self.query_ids = query_ids
        self.bank = bank
        self.trust = trust
        self.chash = chash
        self.label = label
        self.morphology = morphology
        self.knowledge_fn = knowledge_fn
        self.prompt = system_prompt(cfg)
        self.resources = _load_resources(cfg)
        self.stop = Path(stop_file) if stop_file else run_dir / "STOP"
        self.lock = threading.Lock()
        self.summary: dict[str, Any] = {
            "done": 0,
            "skipped": 0,
            "paused": 0,
            "recovered": 0,
            "outcomes": {},
        }
        self.halt: str | None = None
        self.abort: str | None = None
        self.failed: set[str] = set()
        self.censored = 0
        self.crash_fp: str | None = None
        self.crash_n = 0

    def run(self, workers: int) -> dict[str, Any]:
        """Run all queries, requeueing transport failures."""
        pending = list(self.query_ids)
        for _ in range(MAX_REQUEUE + 1):
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = [pool.submit(self.run_query, q) for q in pending]
                pending = [
                    q
                    for q, fut in zip(pending, futs)
                    if fut.result() == "requeue"
                ]
            if not pending or self.stopped():
                break
        if self.abort:
            raise RunAbort(self.abort)
        if self.halt:
            raise RunHalt(self.halt)
        return self.summary

    def stopped(self) -> bool:
        """True once a STOP file, halt or abort is set."""
        return bool(self.stop.exists() or self.halt or self.abort)

    def bump(self, key: str) -> None:
        """Add one to a summary counter."""
        with self.lock:
            self.summary[key] += 1

    def file_for(self, sub: str, oid: str) -> Path:
        """Path of a query's JSON file in a run sub-folder."""
        return self.run_dir / sub / f"{oid}.json"

    def write_result(self, trace_doc: dict, oid: str, censored: bool) -> None:
        """Validate and write a query's result file."""
        result = build_result(trace_doc, f"cases/{oid}.json", censored)
        bad = validate_result(result)
        if bad:
            raise RuntimeError(f"result contract violated for {oid}: {bad}")
        atomic_write_text(self.file_for("results", oid), dumps(result))

    def run_query(self, q: str) -> str | None:
        """Run one query unless it is done, recoverable or stopped."""
        oid = opaque_id(self.cfg, q)
        if self.file_for("results", oid).exists():
            self.bump("skipped")
            return None
        trace_file = self.file_for("cases", oid)
        if trace_file.exists():
            td = json.loads(trace_file.read_text(encoding="utf-8"))
            self.write_result(td, oid, is_transport_failure(td))
            self.file_for("state", oid).unlink(missing_ok=True)
            self.bump("recovered")
            return None
        if self.stopped():
            return None
        try:
            return self.execute(q, oid)
        except (RunAbort, RunHalt, RunLocked, ConfigMismatch):
            raise
        except Exception as exc:
            self.note_crash(exc)
            return "crash"

    def load_state(self, oid: str) -> CaseState | None:
        """Saved mid-case state for a query, or None."""
        state_file = self.file_for("state", oid)
        if not state_file.exists():
            return None
        sd = json.loads(state_file.read_text(encoding="utf-8"))
        if sd.pop("config_hash", None) != self.chash:
            raise ConfigMismatch(f"state mismatch for {oid}")
        return CaseState.from_dict(sd)

    def save_state(self, state: CaseState, oid: str) -> None:
        """Save mid-case state so the query can resume."""
        atomic_write_text(
            self.file_for("state", oid),
            json.dumps({**state.to_dict(), "config_hash": self.chash}),
        )

    def execute(self, q: str, oid: str) -> str | None:
        """Run the agent on one query and store its trace and result."""
        ctx = build_context(
            self.cfg,
            q,
            bank=self.bank,
            knowledge_fn=self.knowledge_fn,
            morphology=self.morphology,
            resources=self.resources,
        )
        _seed_fusion(ctx, self.trust)
        state = self.load_state(oid)
        dossier = start_card(ctx, bank=self.bank)
        res = run_case(
            ctx,
            self.transport,
            self.cfg,
            self.prompt,
            dossier,
            stop_file=self.stop,
            state=state,
            on_turn=lambda s: self.save_state(s, oid),
            header={
                "run": self.run_dir.name,
                "config_hash": self.chash,
                "prompt": "agent.md",
                "arm": self.label,
            },
        )
        if res.outcome == "PAUSED":
            self.save_state(res.state, oid)
            self.bump("paused")
            return None
        cause = str(res.trace.stop_cause or "")
        if res.outcome == "FATAL" and cause == "tool_exception":
            with self.lock:
                self.halt = f"tool_exception in {oid}"
            return "halt"
        if cause in PERMANENT_TRANSPORT_ERRORS:
            with self.lock:
                self.abort = f"{cause} in {oid}"
            return "abort"
        td = res.trace.to_dict()
        censored = False
        if is_transport_failure(td):
            verdict = self.note_transport_failure(oid, cause)
            if verdict != "censor":
                return verdict
            censored = True
        else:
            with self.lock:
                self.failed.clear()
                self.crash_fp = None
                self.crash_n = 0
        res.trace.write(self.file_for("cases", oid))
        self.write_result(td, oid, censored)
        self.file_for("state", oid).unlink(missing_ok=True)
        finished = res.outcome == "FINISHED" and cause == "finish"
        with self.lock:
            if not censored and finished:
                maybe_grow(self.cfg, self.run_dir, td, q, ctx)
            self.summary["done"] += 1
            key = "CENSORED" if censored else res.outcome
            outcomes = self.summary["outcomes"]
            outcomes[key] = outcomes.get(key, 0) + 1
        return "done"

    def note_transport_failure(self, oid: str, cause: str) -> str:
        """Count a transport failure; return halt, requeue or censor."""
        att_file = self.file_for("attempts", oid)
        att_file.parent.mkdir(exist_ok=True)
        prev = (
            json.loads(att_file.read_text(encoding="utf-8"))
            if att_file.exists()
            else []
        )
        attempts = prev + [cause]
        atomic_write_text(att_file, json.dumps(attempts))
        self.file_for("state", oid).unlink(missing_ok=True)
        with self.lock:
            self.failed.add(oid)
            if len(self.failed) >= MAX_CONSECUTIVE_TRANSPORT:
                self.halt = "consecutive transport failures"
                return "halt"
        if len(attempts) <= MAX_REQUEUE:
            return "requeue"
        with self.lock:
            self.censored += 1
            if self.censored > MAX_CENSORED_SHARE * len(self.query_ids):
                self.halt = "censored share exceeded"
        return "censor"

    def note_crash(self, exc: Exception) -> None:
        """Halt the run when the same crash repeats too often."""
        fp = _crash_fingerprint(exc)
        with self.lock:
            if self.crash_fp == fp:
                self.crash_n += 1
            else:
                self.crash_fp = fp
                self.crash_n = 1
            if self.crash_n >= MAX_CONSECUTIVE_CRASHES:
                self.halt = f"repeated crash {fp}: {exc}"


def merge_shards(shard_dirs: list[Path], out_dir: Path) -> dict[str, Any]:
    """Merge shard run directories into a single run directory."""
    out = Path(out_dir)
    for sub in ("cases", "results"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    merged_map: dict[str, str] = {}
    merged_cfg: dict[str, Any] | None = None
    for shard in shard_dirs:
        s_dir = Path(shard)
        cfg_file = s_dir / "config.json"
        if cfg_file.is_file() and merged_cfg is None:
            merged_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        map_file = s_dir / "mapping.json"
        if map_file.is_file():
            merged_map.update(json.loads(map_file.read_text(encoding="utf-8")))
        for sub in ("cases", "results"):
            src_sub = s_dir / sub
            if src_sub.is_dir():
                for item in src_sub.glob("*.json"):
                    shutil.copy2(item, out / sub / item.name)
    if merged_cfg is not None:
        atomic_write_text(out / "config.json", json.dumps(merged_cfg))
    atomic_write_text(out / "mapping.json", json.dumps(merged_map))
    return {"merged_queries": len(merged_map), "out_dir": str(out)}
