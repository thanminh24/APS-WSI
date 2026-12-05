from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from aps.scoring.score import (
    ALL_METRICS,
    METHODS,
    PAPER_METRICS,
    cross_view_gaps,
)


def _md_table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    """Rows as a markdown table."""
    if not rows:
        return "_empty_\n"
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for row in rows:
        cells = []
        for col in cols:
            val = row.get(col, "")
            if isinstance(val, (dict, list)):
                val = json.dumps(val, sort_keys=True)
            cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    out = "\n".join(lines) + "\n"
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows to a CSV file, with columns in first-seen order."""
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            flat = {
                k: (
                    json.dumps(v, sort_keys=True)
                    if isinstance(v, (dict, list))
                    else v
                )
                for k, v in row.items()
            }
            writer.writerow(flat)


def format_view_summary(rep: dict[str, Any]) -> str:
    """Format a per-view markdown report with primary means, signs, and wins."""
    lines = [
        f"# Score Report: {rep['dataset']}/{rep['arm']} (n={rep['n']})",
        "",
        f"Primary partition: `{rep['primary_partition']}`",
        "",
        "## Primary Means",
        "",
    ]
    mean_rows = []
    for method in METHODS:
        row: dict[str, Any] = {"method": method}
        for met in ALL_METRICS:
            row[met] = f"{rep['means_primary'][method][met]:.4f}"
        mean_rows.append(row)
    lines.append(_md_table(mean_rows, ["method", *ALL_METRICS]))
    lines.extend(["## Sign Tests (agent vs TITAN raw)", ""])
    lines.append(
        _md_table(
            rep.get("sign_tests") or [],
            [
                "metric",
                "partition",
                "rescued",
                "broken",
                "net",
                "sign_test_p_two_sided",
            ],
        )
    )
    lines.extend(["## Win Table (agent vs best baseline)", ""])
    lines.append(
        _md_table(
            rep.get("win_table") or [],
            [
                "metric",
                "partition",
                "partition_role",
                "agent",
                "best_baseline",
                "best_baseline_name",
                "gain",
                "tag",
            ],
        )
    )
    out = "\n".join(lines)
    return out


def format_cross_view_table(reports: list[dict[str, Any]]) -> str:
    """Format cross-view headline table and mean percentage-point gaps."""
    gaps = cross_view_gaps(reports)
    rows = []
    for rep in reports:
        row: dict[str, Any] = {"dataset": rep["dataset"], "n": rep["n"]}
        for met in PAPER_METRICS:
            row[met] = f"{rep['means_primary']['agent'][met]:.4f}"
        rows.append(row)
    gap_row: dict[str, Any] = {"dataset": "mean_gap_pp", "n": "-"}
    for met in PAPER_METRICS:
        gap_row[met] = f"{gaps[met]:+.4f}"
    rows.append(gap_row)
    out = "\n".join(
        [
            "# Cross-View Summary",
            "",
            _md_table(rows, ["dataset", "n", *PAPER_METRICS]),
        ]
    )
    return out


def write_score_outputs(rep: dict[str, Any], out_dir: Path) -> None:
    """Write summary.json, summary.md, and CSV tables to out_dir."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "summary.json").write_text(
        json.dumps(rep, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (dest / "summary.md").write_text(
        format_view_summary(rep),
        encoding="utf-8",
    )
    _write_csv(dest / "results.csv", rep.get("results") or [])
    _write_csv(dest / "sign_tests.csv", rep.get("sign_tests") or [])
    _write_csv(dest / "win_table.csv", rep.get("win_table") or [])
