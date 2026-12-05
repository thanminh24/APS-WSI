from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from aps.agent.prism2_server import serve as serve_prism2
from aps.agent.runner import merge_shards, run_view
from aps.agent.tools.experience import finalize_memory
from aps.agent.tools.expert import (
    EXPERT_DISABLED_NOTICE,
    HttpPrism2Decoder,
    Prism2Service,
    calibrate,
    expert_opinion_available,
)
from aps.agent.tools.specs import TOOL_SPECS
from aps.agent.transport import ChatClient
from aps.config import (
    DATASET_ORDER,
    DATASET_VIEWS,
    ENCODERS,
    PROMPTS_DIR,
    Config,
    resolve_data_root,
    resolve_knowledge_dir,
)
from aps.post.explain import EXPLAIN_PROMPT_PATH, run_post
from aps.post.verify import GRADE_PROMPT_PATH
from aps.retrieval.bank import open_bank
from aps.scoring.gate import survey as gate_survey
from aps.scoring.report import (
    format_cross_view_table,
    format_view_summary,
    write_score_outputs,
)
from aps.scoring.score import (
    METRICS_DOC_SHA256,
    load_query_labels,
    score_all_views,
    score_dataset,
)


def _make_cfg(args: argparse.Namespace) -> Config:
    """Build a Config from the command line arguments."""
    root = (
        Path(args.root) if getattr(args, "root", None) else resolve_data_root()
    )
    k_dir = (
        Path(args.knowledge_dir)
        if getattr(args, "knowledge_dir", None)
        else resolve_knowledge_dir(root)
    )
    dataset = getattr(args, "dataset", "bracs")
    view = getattr(args, "view", "") or DATASET_VIEWS.get(dataset, "main")
    llm = getattr(args, "llm", "local")
    base_url = getattr(args, "base_url", "") or ""
    model = getattr(args, "model", "") or ""
    api_key_env = getattr(args, "api_key_env", "") or ""
    morph_url = getattr(args, "morphology_url", "") or ""
    exp_mem = getattr(args, "experience_memory", "") or ""
    ca_file = getattr(args, "contrast_answers", "") or ""
    disabled = _disabled_tools(getattr(args, "disable_tools", "") or "")
    cfg = Config(
        datasets_root=root,
        dataset=dataset,
        view=view,
        llm=llm,
        base_url=base_url,
        model=model,
        api_key_env=api_key_env,
        morphology_url=morph_url,
        experience_memory=exp_mem,
        contrast_answers=ca_file,
        knowledge_dir=k_dir,
        disabled_tools=disabled,
        layout_engine=not getattr(args, "no_layout", False),
        retrievers=_retrievers(getattr(args, "retrievers", "") or ""),
        card_strip_computed=getattr(args, "card_strip_computed", False),
        card_bare=getattr(args, "card_bare", False),
        card_bank_fields=getattr(args, "card_bank_fields", False),
    )
    return cfg


def _resolve_expert_opinion(cfg: Config) -> Config:
    """Disable expert_opinion with one notice when PRISM2 is unavailable."""
    if "expert_opinion" in (cfg.disabled_tools or ()):
        return cfg
    if expert_opinion_available(
        cfg.morphology_url, cfg.datasets_root, cfg.dataset
    ):
        return cfg
    print(EXPERT_DISABLED_NOTICE, file=sys.stderr, flush=True)
    disabled = tuple(sorted(set(cfg.disabled_tools or ()) | {"expert_opinion"}))
    return replace(cfg, disabled_tools=disabled)


def _disabled_tools(text: str) -> tuple[str, ...]:
    """Parse --disable-tools into a sorted tuple of tool names."""
    names = sorted({t.strip() for t in text.split(",") if t.strip()})
    allowed = set(TOOL_SPECS) - {"finish"}
    unknown = [n for n in names if n not in allowed]
    if unknown:
        raise SystemExit(
            f"unknown tools {unknown}; choose from {sorted(allowed)}"
        )
    return tuple(names)


def _read_query_ids(bank: Any, path: Path) -> list[str]:
    """Query ids listed one per line in path, checked against the bank."""
    wanted = sorted(
        {ln.strip() for ln in path.read_text().splitlines() if ln.strip()}
    )
    unknown = [
        q for q in wanted
        if (bank.slides.get(q) or {}).get("split") != "query"
    ]
    if unknown:
        raise SystemExit(f"not query slides of this view: {unknown[:5]}")
    return wanted


def _query_ids_for(
    bank: Any,
    limit: int | None,
    offset: int = 0,
    ids_file: Path | None = None,
) -> list[str]:
    """Sorted query ids (all, or those in ids_file), after offset and limit."""
    if ids_file is not None:
        qids = _read_query_ids(bank, Path(ids_file))
    else:
        qids = sorted(
            sid
            for sid, row in bank.slides.items()
            if row.get("split") == "query"
        )
    if offset > 0:
        qids = qids[offset:]
    if limit is not None and limit > 0:
        qids = qids[:limit]
    return qids


def _cmd_check(args: argparse.Namespace) -> int:
    """Check data, knowledge and prompts; print a summary."""
    root = Path(args.root) if args.root else resolve_data_root()
    k_dir = (
        Path(args.knowledge_dir)
        if args.knowledge_dir
        else resolve_knowledge_dir(root)
    )
    agent_prompt = PROMPTS_DIR / "agent.md"
    prompts_ok = all(
        p.is_file()
        for p in (agent_prompt, EXPLAIN_PROMPT_PATH, GRADE_PROMPT_PATH)
    )
    views_info: dict[str, Any] = {}
    for ds in DATASET_ORDER:
        if not (root / ds / "runtime" / "catalog.sqlite").is_file():
            views_info[ds] = "not downloaded"
            continue
        cfg = Config(
            datasets_root=root,
            dataset=ds,
            view=DATASET_VIEWS[ds],
            knowledge_dir=k_dir,
        )
        bk = open_bank(cfg)
        n_q = sum(1 for r in bk.slides.values() if r.get("split") == "query")
        views_info[ds] = {"bank": len(bk.bank_rows), "queries": n_q}
    if all(v == "not downloaded" for v in views_info.values()):
        raise SystemExit(f"no view found under {root}; check APS_DATA_ROOT")
    out = {
        "status": "ok",
        "data_root": str(root),
        "knowledge_dir": str(k_dir),
        "metrics_sha256": METRICS_DOC_SHA256,
        "prompts_ok": prompts_ok,
        "views": views_info,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    """Print the Filter Gate survey for one view."""
    cfg = _make_cfg(args)
    bk = open_bank(cfg)
    res = gate_survey(bk, args.k, space=args.space, rule=args.rule)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    """Run the agent on a view's queries."""
    cfg = _make_cfg(args)
    fixed = args.base_only or getattr(args, "layout_only", False)
    if not fixed:
        cfg = _resolve_expert_opinion(cfg)
    bk = open_bank(cfg)
    qids = _query_ids_for(
        bk, args.limit, args.offset, getattr(args, "query_ids", None)
    )
    if not qids:
        raise SystemExit(f"no queries selected for {cfg.dataset}")
    transport = None if (args.dry_run or fixed) else ChatClient(cfg)
    morph = None
    expert_on = "expert_opinion" not in cfg.disabled_tools
    if (
        expert_on
        and cfg.morphology_url
        and not args.dry_run
        and not fixed
    ):
        decoder = HttpPrism2Decoder(cfg.morphology_url)
        cdir = Path(args.run_dir) / "morph_cache"
        morph = Prism2Service(
            cfg.datasets_root,
            cfg.dataset,
            cdir,
            decoder=decoder,
        )
    summary = run_view(
        cfg,
        args.run_dir,
        transport,
        qids,
        label=args.arm,
        workers=args.workers,
        morphology=morph,
        base_only=args.base_only,
        dry_run=args.dry_run,
        layout_only=getattr(args, "layout_only", False),
    )
    summary["expert_opinion_enabled"] = expert_on
    summary["disabled_tools"] = list(cfg.disabled_tools)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_merge(args: argparse.Namespace) -> int:
    """Merge shard run folders into one."""
    res = merge_shards(args.shards, args.out)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


def _cmd_memory(args: argparse.Namespace) -> int:
    """Build the next experience memory from a finished run."""
    cfg = _make_cfg(args)
    run_dir = Path(args.run_dir)
    mapping = json.loads((run_dir / "mapping.json").read_text(encoding="utf-8"))
    res = finalize_memory(
        step=args.step,
        run_dir=run_dir,
        root=cfg.datasets_root,
        batch_ids=sorted(mapping.values()),
        truth=load_query_labels(cfg),
        memory_in=args.memory_in,
        memory_out=args.out,
        dataset=cfg.dataset,
        view=cfg.view,
        knowledge_dir=cfg.knowledge_dir,
    )
    summary = {
        "n_records": res.get("n_records"),
        "sha256": res.get("sha256"),
        "out": str(args.out),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    """Explain and verify each case of a run."""
    cfg = _make_cfg(args)
    bk = open_bank(cfg)
    run_dir = Path(args.run_dir)
    mapping = json.loads((run_dir / "mapping.json").read_text(encoding="utf-8"))
    oids = [args.oid] if args.oid else sorted(mapping.keys())
    transport = None if args.template_only else ChatClient(cfg)
    done = 0
    for oid in oids:
        run_post(
            cfg,
            bk,
            run_dir,
            oid,
            explain_transport=transport,
            grade_transport=transport,
            model=cfg.model or cfg.llm,
            provider=cfg.llm,
            out_dir=args.out_dir,
        )
        done += 1
    print(json.dumps({"explained": done, "run_dir": str(run_dir)}, indent=2))
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    """Score one run or all four views."""
    root = Path(args.root) if args.root else resolve_data_root()
    k_dir = (
        Path(args.knowledge_dir)
        if args.knowledge_dir
        else resolve_knowledge_dir(root)
    )
    if args.aggregate:
        doc = score_all_views(
            root=root,
            runs_views_dir=args.aggregate,
            arm=args.arm,
            knowledge_dir=k_dir,
        )
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "cross_view.json").write_text(
                json.dumps(doc, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        gaps = doc["cross_view_mean_gap_pp"]
        print(json.dumps(gaps, indent=2, sort_keys=True))
        return 0
    if not args.run_dir:
        raise SystemExit("--run-dir is required unless --aggregate is set")
    view = args.view or DATASET_VIEWS.get(args.dataset, "main")
    rep = score_dataset(
        root=root,
        dataset=args.dataset,
        view=view,
        run_dir=args.run_dir,
        arm=args.arm,
        knowledge_dir=k_dir,
    )
    if args.out:
        write_score_outputs(rep, args.out)
    brief = {
        "dataset": rep["dataset"],
        "arm": rep["arm"],
        "n": rep["n"],
        "Acc@1_agent": rep["means_primary"]["agent"]["Acc@1"],
        "Acc@1_TITAN": rep["means_primary"]["TITAN raw"]["Acc@1"],
    }
    print(json.dumps(brief, indent=2, sort_keys=True))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    """Print a markdown report of scored results."""
    if args.summary:
        rep = json.loads(Path(args.summary).read_text(encoding="utf-8"))
        text = format_view_summary(rep)
    elif args.aggregate:
        root = Path(args.root) if args.root else resolve_data_root()
        k_dir = (
            Path(args.knowledge_dir)
            if args.knowledge_dir
            else resolve_knowledge_dir(root)
        )
        doc = score_all_views(
            root=root,
            runs_views_dir=args.aggregate,
            arm=args.arm,
            knowledge_dir=k_dir,
        )
        text = format_cross_view_table(doc["reports"])
    else:
        raise SystemExit("pass --summary or --aggregate")
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    """Precompute bank answers to the criteria questions."""
    cfg = _make_cfg(args)
    bk = open_bank(cfg)
    res = calibrate(cfg, bk, out_path=args.out)
    print(json.dumps({"pairs": len(res), "out": str(args.out)}, indent=2))
    return 0


def _cmd_serve_prism2(args: argparse.Namespace) -> int:
    """Start the PRISM2 server."""
    serve_prism2(host=args.host, port=args.port, model_dir=args.model_dir)
    return 0


def _cmd_pipeline(args: argparse.Namespace) -> int:
    """Run a view, then score it."""
    run_code = _cmd_run(args)
    if run_code != 0:
        return run_code
    if not args.dry_run:
        score_args = argparse.Namespace(
            root=args.root,
            knowledge_dir=args.knowledge_dir,
            dataset=args.dataset,
            view=args.view,
            run_dir=args.run_dir,
            arm=args.arm,
            out=Path(args.run_dir) / "score",
            aggregate=None,
        )
        return _cmd_score(score_args)
    return 0


def _add_common(subp: argparse.ArgumentParser) -> None:
    """Add the data, knowledge, dataset and view options."""
    subp.add_argument("--root", type=Path, default=None)
    subp.add_argument("--knowledge-dir", type=Path, default=None)
    subp.add_argument("--dataset", default="bracs")
    subp.add_argument("--view", default="")


def _add_llm_args(subp: argparse.ArgumentParser, default_llm: str) -> None:
    """Add LLM preset and endpoint override options."""
    subp.add_argument("--llm", default=default_llm)
    subp.add_argument("--base-url", default="")
    subp.add_argument("--model", default="")
    subp.add_argument("--api-key-env", default="")


def _add_ablation_args(subp: argparse.ArgumentParser) -> None:
    """Add the BRACS ablation switches (see the README's Running Options)."""
    subp.add_argument(
        "--disable-tools",
        default="",
        help="comma-separated tools to switch off (ablation arms)",
    )
    subp.add_argument(
        "--no-layout",
        action="store_true",
        help="Layout Engine off: TITAN start list, finish takes five ids",
    )
    subp.add_argument(
        "--retrievers",
        default="",
        help="comma-separated encoders to keep, e.g. titan (default all)",
    )
    subp.add_argument(
        "--card-strip-computed",
        action="store_true",
        help="drop computed fields (fusion, trust, inspect) from the start card",
    )
    subp.add_argument(
        "--card-bare",
        action="store_true",
        help="start card keeps only the raw TITAN rows",
    )
    subp.add_argument(
        "--card-bank-fields",
        action="store_true",
        help="add the raw catalog fields of each listed case to the start card",
    )
    subp.add_argument(
        "--layout-only",
        action="store_true",
        help="no agent: write the Layout Engine's arranged list per query",
    )


def _retrievers(text: str) -> tuple[str, ...]:
    """Parse --retrievers; TITAN must stay (it is the start list)."""
    names = tuple(t.strip() for t in text.split(",") if t.strip())
    unknown = [n for n in names if n not in ENCODERS]
    if unknown:
        raise SystemExit(f"unknown encoders {unknown}; choose from {ENCODERS}")
    if names and "titan" not in names:
        raise SystemExit("--retrievers must include titan")
    return names


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level APS CLI parser."""
    parser = argparse.ArgumentParser(prog="aps")
    sub = parser.add_subparsers(dest="command", required=True)

    chk = sub.add_parser("check")
    chk.add_argument("--root", type=Path, default=None)
    chk.add_argument("--knowledge-dir", type=Path, default=None)
    chk.set_defaults(func=_cmd_check)

    gat = sub.add_parser("gate")
    _add_common(gat)
    gat.add_argument("--k", type=int, default=7)
    gat.add_argument("--space", default="titan")
    gat.add_argument("--rule", default="distance")
    gat.set_defaults(func=_cmd_gate)

    runp = sub.add_parser("run")
    _add_common(runp)
    runp.add_argument("--run-dir", type=Path, required=True)
    runp.add_argument("--arm", default="exp")
    _add_llm_args(runp, "local")
    runp.add_argument("--workers", type=int, default=1)
    runp.add_argument("--limit", type=int, default=None)
    runp.add_argument("--offset", type=int, default=0)
    runp.add_argument("--query-ids", type=Path, default=None)
    runp.add_argument("--dry-run", action="store_true")
    runp.add_argument("--base-only", action="store_true")
    runp.add_argument("--morphology-url", default="")
    runp.add_argument("--experience-memory", default="")
    runp.add_argument("--contrast-answers", default="")
    _add_ablation_args(runp)
    runp.set_defaults(func=_cmd_run)

    mrg = sub.add_parser("merge")
    mrg.add_argument("--shards", type=Path, nargs="+", required=True)
    mrg.add_argument("--out", type=Path, required=True)
    mrg.set_defaults(func=_cmd_merge)

    mem = sub.add_parser("memory")
    _add_common(mem)
    mem.add_argument("--run-dir", type=Path, required=True)
    mem.add_argument("--out", type=Path, required=True)
    mem.add_argument("--step", type=int, required=True)
    mem.add_argument("--memory-in", type=Path, default=None)
    mem.set_defaults(func=_cmd_memory)

    expl = sub.add_parser("explain")
    _add_common(expl)
    expl.add_argument("--run-dir", type=Path, required=True)
    expl.add_argument("--out-dir", type=Path, default=None)
    expl.add_argument("--oid", default="")
    _add_llm_args(expl, "nim")
    expl.add_argument("--template-only", action="store_true")
    expl.set_defaults(func=_cmd_explain)

    scr = sub.add_parser("score")
    _add_common(scr)
    scr.add_argument("--run-dir", type=Path, default=None)
    scr.add_argument("--aggregate", type=Path, default=None)
    scr.add_argument("--arm", default="exp")
    scr.add_argument("--out", type=Path, default=None)
    scr.set_defaults(func=_cmd_score)

    rpt = sub.add_parser("report")
    rpt.add_argument("--root", type=Path, default=None)
    rpt.add_argument("--knowledge-dir", type=Path, default=None)
    rpt.add_argument("--summary", type=Path, default=None)
    rpt.add_argument("--aggregate", type=Path, default=None)
    rpt.add_argument("--arm", default="exp")
    rpt.add_argument("--out", type=Path, default=None)
    rpt.set_defaults(func=_cmd_report)

    cal = sub.add_parser("calibrate")
    _add_common(cal)
    cal.add_argument("--out", type=Path, required=True)
    cal.set_defaults(func=_cmd_calibrate)

    srv = sub.add_parser("serve-prism2")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8001)
    srv.add_argument("--model-dir", type=Path, default=None)
    srv.set_defaults(func=_cmd_serve_prism2)

    pip = sub.add_parser("pipeline")
    _add_common(pip)
    pip.add_argument("--run-dir", type=Path, required=True)
    pip.add_argument("--arm", default="exp")
    _add_llm_args(pip, "local")
    pip.add_argument("--workers", type=int, default=1)
    pip.add_argument("--limit", type=int, default=None)
    pip.add_argument("--offset", type=int, default=0)
    pip.add_argument("--query-ids", type=Path, default=None)
    pip.add_argument("--dry-run", action="store_true")
    pip.add_argument("--base-only", action="store_true")
    pip.add_argument("--morphology-url", default="")
    _add_ablation_args(pip)
    pip.add_argument("--experience-memory", default="")
    pip.add_argument("--contrast-answers", default="")
    pip.set_defaults(func=_cmd_pipeline)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    code = int(args.func(args))
    return code
