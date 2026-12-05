from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable
import uuid

from api.steps import (
    explanation_steps,
    layout_step,
    route_step,
    start_card_step,
    thinking_step,
    tool_step,
    trace_steps,
    verification_steps,
)
from aps.agent.runner import run_one
from aps.agent.tools.expert import (
    EXPERT_DISABLED_NOTICE,
    check_prism2_health,
    has_latents,
    make_morphology_service,
)
from aps.agent.trace import build_result
from aps.agent.transport import ChatClient
from aps.config import (
    DATASET_ORDER,
    DATASET_VIEWS,
    Config,
    knowledge_dataset,
    paths,
)
from aps.post.explain import build_bundle, explain, explain_prompt_hash
from aps.post.verify import (
    audit_case,
    check_claims,
    grade_claims,
    grade_prompt_hash,
)
from aps.retrieval.bank import (
    Bank,
    eligible_bank,
    label_of,
    load_family_map,
    open_bank,
)
from aps.retrieval.knowledge import calibration_path, load_kb

FAST_SAMPLE = 10
STAGES = (
    "Retrieval",
    "Agent",
    "Layout",
    "Explanation",
    "Verification",
)
CACHEABLE_STATUS = ("ok", "partial_fallback")
HEARTBEAT_SECONDS = 15.0
DISPLAY_NAMES: dict[str, str] = {
    "bracs": "BRACS",
    "ebr-coarse30": "EBRAINS",
    "ai4skin": "AI4SKIN",
    "ubc-ocean": "UBC-OCEAN",
}


@dataclass
class RunSettings:
    """Filesystem and backend configuration for the demo API."""

    data_root: Path
    knowledge_dir: Path
    runs_dir: Path
    history_dir: Path
    prism2_url: str = "http://127.0.0.1:8001"
    transport_factory: Callable[[Config, str], Any] | None = None
    replay_step_seconds: float = 0.0


@dataclass
class PendingJob:
    """Queued replay or live run awaiting SSE stream execution."""

    run_id: str
    dataset: str
    query_id: str
    mode: str
    upload: Any = None


class RunStore:
    """Manages recorded replay lookups, live execution, and JSON history."""

    def __init__(self, settings: RunSettings) -> None:
        self.settings = settings
        self.settings.history_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._pending: dict[str, PendingJob] = {}
        self._banks: dict[str, Bank] = {}
        self._demo_queries: dict[str, dict[str, list[str]]] = {}
        self._has_recorded: dict[str, bool] = {}

    def _cfg(self, dataset: str) -> Config:
        """NIM config with the frozen calibration and the final memory."""
        base = Config(
            datasets_root=self.settings.data_root,
            dataset=dataset,
            llm="nim",
            knowledge_dir=self.settings.knowledge_dir,
            morphology_url=self.settings.prism2_url,
        )
        calib = calibration_path(base)
        cfg = replace(
            base,
            contrast_answers=str(calib) if calib else "",
            experience_memory=self._memory_path(dataset),
        )
        return cfg

    def _memory_path(self, dataset: str) -> str:
        """Last batch-filled experience memory of the recorded run, if any."""
        mem_dir = self.settings.runs_dir / "main" / "views" / dataset / "mem"
        files = sorted(mem_dir.glob("after-b*.json"))
        path = str(files[-1]) if files else ""
        return path

    def _bank(self, dataset: str) -> Bank:
        """Bank of a dataset, opened once and kept."""
        with self._lock:
            if dataset not in self._banks:
                self._banks[dataset] = open_bank(self._cfg(dataset))
            return self._banks[dataset]

    def _transport(self, cfg: Config, role: str) -> Any:
        """Chat transport for a role, or the injected test one."""
        if self.settings.transport_factory is not None:
            return self.settings.transport_factory(cfg, role)
        return ChatClient(cfg)

    def prism2_available(self) -> bool:
        """True when the configured PRISM2 server answers its health check."""
        return check_prism2_health(self.settings.prism2_url, timeout=1.5)

    def has_recorded_runs(self, dataset: str) -> bool:
        """True when recorded Replay runs exist for dataset."""
        self.query_groups(dataset)
        return bool(self._has_recorded.get(dataset, False))

    def list_views(self) -> list[dict[str, Any]]:
        """The four views with names, query counts and capability flags."""
        prism2_ok = self.prism2_available()
        out: list[dict[str, Any]] = []
        for ds in DATASET_ORDER:
            queries = self.list_queries(ds)
            expert_ok = prism2_ok and has_latents(self.settings.data_root, ds)
            out.append(
                {
                    "id": ds,
                    "name": DISPLAY_NAMES.get(ds, ds),
                    "view": DATASET_VIEWS[ds],
                    "query_count": len(queries),
                    "has_recorded_runs": self.has_recorded_runs(ds),
                    "expert_opinion_available": expert_ok,
                }
            )
        return out

    def list_queries(self, dataset: str) -> list[str]:
        """Demo query ids of a view, tool-using cases first."""
        groups = self.query_groups(dataset)
        return groups["tool_using"] + groups["quick"]

    def query_groups(self, dataset: str) -> dict[str, list[str]]:
        """Recorded queries where the agent called a tool before finishing,
        and a few that finished straight from the start card.
        """
        if dataset not in DATASET_VIEWS:
            raise KeyError(f"unknown dataset: {dataset}")
        with self._lock:
            if dataset not in self._demo_queries:
                self._demo_queries[dataset] = self._pick_demo_queries(dataset)
            return self._demo_queries[dataset]

    def _pick_demo_queries(self, dataset: str) -> dict[str, list[str]]:
        """Split recorded queries into tool-using and quick ones."""
        deep: list[str] = []
        fast: list[str] = []
        ds_dir = self.settings.runs_dir / "main" / "views" / dataset
        for merged in sorted(ds_dir.glob(f"F-b*/{dataset}/merged")):
            map_path = merged / "mapping.json"
            if not map_path.is_file():
                continue
            mapping = json.loads(map_path.read_text(encoding="utf-8"))
            for oid, qid in mapping.items():
                trace_path = merged / "cases" / f"{oid}.json"
                if not trace_path.is_file():
                    continue
                trace = json.loads(trace_path.read_text(encoding="utf-8"))
                (deep if _used_tools(trace) else fast).append(qid)
        if not deep and not fast:
            self._has_recorded[dataset] = False
            bk = self._bank(dataset)
            fast = [
                sid
                for sid, row in bk.slides.items()
                if row.get("split") == "query"
            ]
            return {"tool_using": [], "quick": sorted(fast)}
        self._has_recorded[dataset] = True
        fast.sort()
        step = max(1, len(fast) // FAST_SAMPLE)
        return {"tool_using": sorted(deep), "quick": fast[::step][:FAST_SAMPLE]}

    def _find_recorded_case(
        self,
        dataset: str,
        query_id: str,
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        """Opaque id, trace and result of a recorded query."""
        ds_dir = self.settings.runs_dir / "main" / "views" / dataset
        for batch in sorted(ds_dir.glob("F-b*")):
            merged = batch / dataset / "merged"
            map_path = merged / "mapping.json"
            if not map_path.is_file():
                continue
            mapping = json.loads(map_path.read_text(encoding="utf-8"))
            rev = {qid: oid for oid, qid in mapping.items()}
            oid = rev.get(query_id)
            if oid:
                trace_path = merged / "cases" / f"{oid}.json"
                res_path = merged / "results" / f"{oid}.json"
                if trace_path.is_file() and res_path.is_file():
                    trace_doc = json.loads(
                        trace_path.read_text(encoding="utf-8")
                    )
                    res_doc = json.loads(res_path.read_text(encoding="utf-8"))
                    return oid, trace_doc, res_doc
        raise FileNotFoundError(
            f"recorded trace not found for {dataset}/{query_id}"
        )

    def create_job(
        self,
        *,
        dataset: str,
        query_id: str,
        mode: str,
        upload: Any = None,
    ) -> str:
        """Validate a run request and queue it as a job."""
        if dataset not in DATASET_VIEWS:
            raise ValueError(f"unknown dataset: {dataset}")
        if mode not in ("replay", "live"):
            raise ValueError(f"invalid mode: {mode}")
        if (
            upload is None
            and mode == "replay"
            and not self.has_recorded_runs(dataset)
        ):
            raise ValueError(
                f"No recorded runs available for {dataset}. "
                "Switch to Live mode."
            )
        if upload is None and query_id not in self.list_queries(dataset):
            raise ValueError(f"unknown query for {dataset}: {query_id}")
        run_id = uuid.uuid4().hex[:12]
        if upload is not None:
            query_id = f"upload-{run_id}"
            mode = "live"
        job = PendingJob(
            run_id=run_id,
            dataset=dataset,
            query_id=query_id,
            mode=mode,
            upload=upload,
        )
        with self._lock:
            self._pending[run_id] = job
        return run_id

    def take_pending(self, run_id: str) -> PendingJob | None:
        """Remove and return a queued job so it runs only once."""
        with self._lock:
            job = self._pending.pop(run_id, None)
        return job

    def save_run(self, payload: dict[str, Any]) -> None:
        """Save a finished run to History."""
        path = self.settings.history_dir / f"{payload['run_id']}.json"
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """A saved run, or None."""
        path = self.settings.history_dir / f"{run_id}.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def list_history(self) -> list[dict[str, Any]]:
        """Saved runs, newest first."""
        items: list[dict[str, Any]] = []
        for path in self.settings.history_dir.glob("*.json"):
            doc = json.loads(path.read_text(encoding="utf-8"))
            items.append(
                {
                    "run_id": doc["run_id"],
                    "created_at": doc["created_at"],
                    "dataset": DISPLAY_NAMES.get(
                        doc["dataset"], doc["dataset"]
                    ),
                    "dataset_id": doc["dataset"],
                    "query_id": doc["query_id"],
                    "lead": (doc.get("lead") or {}).get("label", ""),
                    "mode": doc["mode"].capitalize(),
                }
            )
        items.sort(key=lambda r: r["created_at"], reverse=True)
        return items

    def _build_cases_table(
        self,
        cfg: Config,
        bank: Bank,
        ranked: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """The five listed cases with labels and families."""
        fmap = load_family_map(cfg)["primary"]
        label_by_id = {r["slide_id"]: label_of(cfg, r) for r in bank.bank_rows}
        out: list[dict[str, Any]] = []
        for row in ranked[:5]:
            sid = row["slide_id"]
            lab = label_by_id.get(sid, "Unknown")
            fam = fmap.get(lab, lab)
            out.append(
                {
                    "id": sid,
                    "label": lab,
                    "family": fam,
                    "image": f"/api/thumbs/{cfg.dataset}/{sid}",
                }
            )
        return out

    def _verified_bullets(
        self,
        explanation: dict[str, Any],
        grade: dict[str, Any],
    ) -> list[str]:
        """Explanation statements the grader marked as supported."""
        claims = explanation.get("claims") or []
        grades = grade.get("claims") or []
        bullets: list[str] = []
        for idx, claim in enumerate(claims):
            verdict = (
                grades[idx].get("verdict")
                if idx < len(grades)
                else "not_graded"
            )
            if verdict in ("contradicted", "not_supported"):
                continue
            txt = str(claim.get("text") or "").strip()
            if txt:
                bullets.append(txt)
        return bullets

    def _post(
        self,
        cfg: Config,
        bank: Bank,
        case: tuple[str, str, dict[str, Any], dict[str, Any]],
        on_explained: Callable[[dict[str, Any]], None],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Explain a finished case, report it, then grade the statements."""
        oid, qid, trace_doc, res_doc = case
        audit = audit_case(cfg, bank, trace_doc, res_doc, qid, oid)
        bundle = build_bundle(
            trace_doc,
            res_doc,
            oid,
            audit,
            kb=load_kb(str(paths(cfg).knowledge_dir)),
            kb_dataset=knowledge_dataset(cfg),
        )
        bank_ids = {r["slide_id"] for r in eligible_bank(bank, qid)}
        explanation = explain(
            bundle,
            self._transport(cfg, "explain"),
            bank_ids,
            model=cfg.model,
            provider=cfg.llm,
        )
        on_explained(explanation)
        checks = check_claims(explanation["claims"], bundle, bank_ids)
        grade = grade_claims(
            explanation,
            bundle,
            checks["claims"],
            self._transport(cfg, "grade"),
            model=cfg.model,
            provider=cfg.llm,
        )
        return explanation, grade

    def _post_cached(
        self,
        cfg: Config,
        bank: Bank,
        case: tuple[str, str, dict[str, Any], dict[str, Any]],
        on_explained: Callable[[dict[str, Any]], None],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reuse a cached replay explanation or make and cache a new one."""
        cache_file = (
            self.settings.history_dir
            / "cache"
            / (explain_prompt_hash()[:8] + grade_prompt_hash()[:8])
            / cfg.dataset
        )
        cache_file = cache_file / f"{case[0]}.json"
        if cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            on_explained(cached["explanation"])
            return cached["explanation"], cached["grade"]
        explanation, grade = self._post(cfg, bank, case, on_explained)
        if explanation.get("status") in CACHEABLE_STATUS:
            doc = {"explanation": explanation, "grade": grade}
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps(doc, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        return explanation, grade

    def _replay_case(
        self,
        job: PendingJob,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        """Load a recorded case and play back its steps."""
        oid, trace_doc, res_doc = self._find_recorded_case(
            job.dataset, job.query_id
        )
        steps = trace_steps(trace_doc)
        for st in steps:
            if st["stage"] == "Retrieval":
                emit("step", st)
        emit("stage", _done_stage(0))
        for st in steps:
            if st["stage"] != "Retrieval":
                time.sleep(self.settings.replay_step_seconds)
                emit("step", st)
        return oid, trace_doc, res_doc

    def _live_case(
        self,
        job: PendingJob,
        cfg: Config,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> tuple[str, dict[str, Any], dict[str, Any], bool]:
        """Run the agent live on an uploaded or recorded query."""
        upload = job.upload
        qvecs = upload.vectors if upload is not None else None
        qlat = upload.latents if upload is not None else None
        lat_ok = qlat is not None or has_latents(cfg.datasets_root, cfg.dataset)
        expert_ok = self.prism2_available() and lat_ok
        if expert_ok:
            morph = make_morphology_service(
                cfg.datasets_root,
                cfg.dataset,
                self.settings.history_dir / "morph_cache",
                morphology_url=self.settings.prism2_url,
            )
        else:
            morph = None
            disabled = tuple(
                sorted(set(cfg.disabled_tools or ()) | {"expert_opinion"})
            )
            cfg = replace(cfg, disabled_tools=disabled)
            emit(
                "step",
                {
                    "stage": "Agent",
                    "title": "Expert Opinion disabled",
                    "lines": [EXPERT_DISABLED_NOTICE],
                    "status": "warn",
                },
            )
        res = run_one(
            cfg,
            job.query_id,
            _ThinkingTransport(self._transport(cfg, "agent"), emit),
            bank=self._bank(job.dataset),
            morphology=morph,
            on_event=_StepRelay(emit),
            query_vectors=qvecs,
            query_latents=qlat,
        )
        trace_doc = res.trace.to_dict()
        res_doc = build_result(trace_doc, "", False)
        oid = res_doc.get("query") or job.query_id
        return oid, trace_doc, res_doc, expert_ok

    def execute(
        self,
        job: PendingJob,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> dict[str, Any]:
        """Run one job, emit its progress and save it to History."""
        steps: list[dict[str, Any]] = []

        def send(event: str, data: dict[str, Any]) -> None:
            if event == "step":
                steps.append(data)
            emit(event, data)

        def explained(exp_doc: dict[str, Any]) -> None:
            for st in explanation_steps(exp_doc):
                send("step", st)
            send("stage", _done_stage(3))

        cfg = self._cfg(job.dataset)
        bank = self._bank(job.dataset)
        expert_on = True
        if job.mode == "replay":
            oid, trace_doc, res_doc = self._replay_case(job, send)
        else:
            oid, trace_doc, res_doc, expert_on = self._live_case(job, cfg, send)
        send("stage", _done_stage(1))
        ranked = res_doc.get("ranked") or []
        cases = self._build_cases_table(cfg, bank, ranked)
        send("step", layout_step(res_doc, {c["id"]: c["label"] for c in cases}))
        send("stage", _done_stage(2))
        case = (oid, job.query_id, trace_doc, res_doc)
        if job.mode == "replay":
            exp_doc, grd_doc = self._post_cached(cfg, bank, case, explained)
        else:
            exp_doc, grd_doc = self._post(cfg, bank, case, explained)
        for st in verification_steps(exp_doc, grd_doc):
            send("step", st)
        send("stage", _done_stage(4))
        unknown = {"label": "Unknown", "family": "Unknown"}
        lead = unknown
        if cases:
            lead = {"label": cases[0]["label"], "family": cases[0]["family"]}
        now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
        payload = {
            "run_id": job.run_id,
            "created_at": now_str,
            "dataset": job.dataset,
            "dataset_name": DISPLAY_NAMES.get(job.dataset, job.dataset),
            "query_id": job.query_id,
            "image": f"/api/thumbs/{job.dataset}/{job.query_id}",
            "mode": job.mode,
            "expert_opinion_enabled": expert_on,
            "lead": lead,
            "cases": cases,
            "explanation": self._verified_bullets(exp_doc, grd_doc),
            "steps": steps,
        }
        self.save_run(payload)
        return payload

    def stream_job(self, job: PendingJob):
        """Yield SSE (event, data) tuples while a worker runs the job."""
        events: queue.Queue = queue.Queue()

        def emit(event: str, data: dict[str, Any]) -> None:
            events.put((event, data))

        def work() -> None:
            try:
                payload = self.execute(job, emit)
                emit("result", payload)
                emit("done", {"run_id": job.run_id})
            except Exception as exc:
                emit("error", {"message": str(exc)})
            events.put(None)

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        while True:
            try:
                item = events.get(timeout=HEARTBEAT_SECONDS)
            except queue.Empty:
                yield ("ping", {})
                continue
            if item is None:
                break
            yield item


class _StepRelay:
    """Turn live agent events into trace steps as they happen."""

    def __init__(self, emit: Callable[[str, dict[str, Any]], None]) -> None:
        self.emit = emit

    def __call__(self, ev: dict[str, Any]) -> None:
        kind = ev.get("kind")
        if kind == "start_card":
            self.emit("step", start_card_step(ev["card"]))
            self.emit("stage", _done_stage(0))
        elif kind == "route":
            turns = int(ev.get("turns_max", 0))
            self.emit("step", route_step(ev.get("reason", ""), turns))
        elif kind == "reply" and (ev.get("content") or "").strip():
            self.emit("step", thinking_step(ev["content"]))
        elif kind == "tool_card":
            self.emit("step", tool_step(ev["card"]))


class _ThinkingTransport:
    """Chat transport that also streams the model's reasoning text."""

    def __init__(
        self,
        inner: Any,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> None:
        self.inner = inner
        self.emit = emit

    def chat(self, messages: Any, tools: Any, timeout: float) -> Any:
        """Send the request and stream any reasoning in the reply."""
        reply = self.inner.chat(messages, tools, timeout)
        thought = getattr(reply, "reasoning_content", None) or ""
        if thought.strip():
            self.emit("step", thinking_step(thought))
        return reply


def _done_stage(index: int) -> dict[str, Any]:
    """Event payload for a finished stage."""
    out = {"stage": STAGES[index], "index": index, "status": "done"}
    return out


def _used_tools(trace: dict[str, Any]) -> bool:
    """True when the agent called any tool other than finish."""
    for ev in trace.get("events") or []:
        if ev.get("kind") != "reply":
            continue
        for call in ev.get("tool_calls") or []:
            if call.get("name") != "finish":
                return True
    return False
