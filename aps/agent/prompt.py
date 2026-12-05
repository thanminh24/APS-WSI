from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from aps.config import PROMPTS_DIR, Config, knowledge_dataset, paths
from aps.retrieval.bank import load_family_map

_TEMPLATE_BLOCK = re.compile(r"<!--(\w+)-->(.*?)<!--/\1-->\n?", re.DOTALL)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_NOTE_MAX_CHARS = 320


def _groups_from_family_map(cfg: Config) -> str | None:
    """Text listing each family with its labels."""
    fmap = load_family_map(cfg)
    buckets: dict[str, tuple[str, list[str]]] = {}
    for lab, slug in fmap["primary"].items():
        disp = fmap["primary_display"].get(lab) or slug
        if slug not in buckets:
            buckets[slug] = (disp, [])
        buckets[slug][1].append(lab)
    parts: list[str] = []
    ordered = sorted(buckets.items(), key=lambda kv: kv[1][0].lower())
    for _slug, (disp, labs) in ordered:
        labs_sorted = sorted(labs)
        parts.append(f"{disp} ({', '.join(labs_sorted)})")
    joined = ", ".join(parts) if parts else None
    return joined


def label_groups(cfg: Config) -> str | None:
    """Return family-to-label hierarchy text for the system prompt."""
    groups = _groups_from_family_map(cfg)
    return groups


def _load_passages(corpus_dir: Path) -> list[dict[str, Any]] | None:
    """Load all corpus passages, or None when there are none."""
    if not corpus_dir.is_dir():
        return None
    files = sorted(corpus_dir.glob("*.json"))
    if not files:
        return None
    out: list[dict[str, Any]] = []
    for path in files:
        out.extend(json.loads(path.read_text(encoding="utf-8"))["passages"])
    return out


def _clip_note(text: str, cap: int = _NOTE_MAX_CHARS) -> str:
    """First one or two sentences of a note, within cap characters."""
    cleaned = text.strip()
    parts = _SENTENCE_SPLIT.split(cleaned) if cleaned else []
    body = " ".join(parts[:2]).strip() if parts else cleaned
    if len(body) <= cap:
        return body
    one = parts[0].strip() if parts else body
    if len(one) <= cap:
        return one
    window = body[:cap]
    for idx in range(len(window) - 1, -1, -1):
        at_end = idx + 1 == len(window)
        if window[idx] in ".!?" and (at_end or window[idx + 1].isspace()):
            return window[: idx + 1].strip()
    sp = window.rfind(" ")
    if sp > 0:
        return window[:sp].rstrip()
    return window


def _passage_for(
    entity: str,
    dataset: str,
    passages: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Best definition passage for a label, preferring H&E features."""
    defs = [
        p
        for p in passages
        if p.get("topic") == "definition"
        and entity in p.get("entities", [])
        and dataset in p.get("datasets", [])
    ]
    preferred = [p for p in defs if p.get("he_observable")]
    if preferred:
        return preferred[0]
    if defs:
        return defs[0]
    for p in passages:
        if entity in p.get("entities", []):
            return p
    return None


def label_notes(cfg: Config) -> str | None:
    """Build compact approved definition notes per label from corpus."""
    res_paths = paths(cfg)
    passages = _load_passages(res_paths.corpus_dir)
    if passages is None:
        return None
    spaces_file = res_paths.knowledge_dir / "label_spaces.json"
    if not spaces_file.is_file():
        return None
    kb_ds = knowledge_dataset(cfg)
    spaces = json.loads(spaces_file.read_text(encoding="utf-8"))["datasets"]
    space = spaces.get(kb_ds, {})
    labels = space.get("labels") or {}
    named = [
        (name, info["entity"])
        for name, info in labels.items()
        if "entity" in info
    ]
    if not named:
        return None
    lines: list[str] = []
    for label, entity in named:
        passage = _passage_for(entity, kb_ds, passages)
        if passage is None:
            lines.append(f"- {label}: no approved note")
            continue
        body = _clip_note(passage["text"])
        lines.append(f"- {label}: {body} [{passage['id']}]")
    return "\n".join(lines)


def render(
    text: str,
    cfg: Config,
    groups: str | None = None,
    notes: str | None = None,
) -> str:
    """Strip disabled tag blocks and substitute GROUPS and LABEL_NOTES."""
    off = set(cfg.disabled_tools or ())
    if "rag" in off:
        off.add("experience")
    if not groups:
        off.add("hierarchy")
    if not notes:
        off.add("notes")
    off.update(
        {
            "min_labels",
            "distinct_fill",
            "challenge_consensus",
            "search_rows_only",
            "search_stats_only",
            "probe",
        }
    )
    while True:
        text, n_sub = _TEMPLATE_BLOCK.subn(
            lambda m: "" if m.group(1) in off else m.group(2),
            text,
        )
        if n_sub == 0:
            break
    if groups:
        text = text.replace("{GROUPS}", groups)
    if notes:
        text = text.replace("{LABEL_NOTES}", notes)
    return text


def system_prompt(cfg: Config) -> str:
    """Render the coordinator system prompt for cfg."""
    template = (PROMPTS_DIR / "agent.md").read_text(encoding="utf-8")
    rendered = render(template, cfg, label_groups(cfg), label_notes(cfg))
    return rendered
