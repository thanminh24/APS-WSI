from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

import numpy as np

from aps.config import (
    ENCODERS,
    Config,
    paths,
    resolve_data_root,
    resolve_knowledge_dir,
)

NORM_EPSILON = 1e-12
TITAN_DIM = 768
PRISM_DIM = 1280
PRISM2_DIM = 2560
VECTOR_DIMS: dict[str, int] = {
    "titan": TITAN_DIM,
    "prism": PRISM_DIM,
    "prism2": PRISM2_DIM,
}
VIEW_KEY: dict[str, str] = {
    "bracs": "bracs-fine",
    "ai4skin": "ai4skin",
    "ubc-ocean": "ubc-ocean",
    "ebr-coarse30": "ebr-coarse30",
}
_TRAILING_BRACKET = re.compile(r"\s*\[[^\]]*\]\s*$")


class FamilyMapError(RuntimeError):
    """Raised when the release family table is missing or empty."""


@dataclass(frozen=True)
class Neighbour:
    """Single ranked bank neighbour for a query."""

    slide_id: str
    rank: int
    similarity: float
    distance: float
    label: str


@dataclass
class Bank:
    """Preloaded catalog vectors, slide metadata, documents, and families."""

    cfg: Config
    slides: dict[str, dict[str, Any]]
    bank_rows: list[dict[str, Any]]
    vectors: dict[str, dict[str, np.ndarray]]
    documents: dict[str, list[dict[str, Any]]]
    family_map: dict[str, Any]


def unpack_vector(raw: bytes, dim: int) -> np.ndarray:
    """Unpack a little-endian float32 blob into a 1D vector."""
    arr = np.frombuffer(raw, dtype="<f4")
    if arr.shape != (dim,):
        raise ValueError(f"bad blob shape={arr.shape}, expected=({dim},)")
    vec = np.array(arr, dtype=np.float32, copy=True)
    return vec


def l2_normalize(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """L2-normalize an array along the given axis."""
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    out = x / np.maximum(norm, NORM_EPSILON)
    return out


def titan_normalized(
    bank: np.ndarray,
    q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Center bank and query on bank mean, then L2-normalize both."""
    x = np.asarray(bank, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    qv = np.asarray(q, dtype=np.float32).reshape(-1)
    mu = x.mean(axis=0, keepdims=True)
    xn = l2_normalize(x - mu)
    qn = l2_normalize((qv - mu.reshape(-1))[None, :])[0]
    return xn, qn


def rank_vectors(
    ids: list[str],
    bank: np.ndarray,
    q: np.ndarray,
    rule: str = "distance",
) -> list[tuple[str, float, float]]:
    """Rank bank vectors against a query using the specified tie rule."""
    if not ids:
        return []
    xn, qn = titan_normalized(bank, q)
    sims = xn @ qn
    dists = np.linalg.norm(xn - qn[None, :], axis=1)
    items = [
        (sid, float(sim), float(dist))
        for sid, sim, dist in zip(ids, sims, dists)
    ]
    if rule == "distance":
        items.sort(key=lambda item: (item[2], item[0]))
    elif rule == "similarity":
        items.sort(key=lambda item: (-round(item[1], 9), item[0]))
    else:
        raise ValueError(f"unknown tie rule {rule!r}")
    return items


def label_of(cfg_or_view: Config | str, row: dict[str, Any]) -> str:
    """Return the active label column for a slide row."""
    view = (
        cfg_or_view
        if isinstance(cfg_or_view, str)
        else getattr(cfg_or_view, "view", "main")
    )
    if view == "fine":
        return str(row.get("label_fine") or row["subtype"])
    return str(row["subtype"])


def open_bank(cfg: Config) -> Bank:
    """Load catalog vectors, slides, documents, and family map once."""
    res_paths = paths(cfg)
    db_file = res_paths.catalog_db
    uri = f"file:{db_file}?immutable=1&mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    try:
        slides = {
            r["slide_id"]: dict(r) for r in con.execute("SELECT * FROM slide")
        }
        bank_rows = [
            dict(r)
            for r in con.execute("SELECT * FROM slide WHERE split = 'bank'")
        ]
        vectors: dict[str, dict[str, np.ndarray]] = {}
        for space in ENCODERS:
            dim = VECTOR_DIMS[space]
            rows = con.execute(f"SELECT slide_id, {space} FROM vectors")
            vectors[space] = {
                sid: unpack_vector(blob, dim)
                for sid, blob in rows
                if blob is not None
            }
        flags: dict[tuple[str, str], dict[str, Any]] = {}
        for sid, kind, flag, scope in con.execute(
            "SELECT slide_id, kind, flag, scope FROM answer_flag"
        ):
            flags[(sid, kind)] = {"answer_flag": flag, "scope": scope}
        docs: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for sid, kind, text in con.execute(
            "SELECT slide_id, kind, text FROM document ORDER BY slide_id, kind"
        ):
            docs[sid].append(
                {
                    "kind": kind,
                    "text": text,
                    "flags": flags.get((sid, kind), {}),
                }
            )
    finally:
        con.close()
    fmap = load_family_map(cfg)
    loaded = Bank(
        cfg=cfg,
        slides=slides,
        bank_rows=bank_rows,
        vectors=vectors,
        documents=dict(docs),
        family_map=fmap,
    )
    return loaded


def eligible_bank(bank: Bank, query_id: str) -> list[dict[str, Any]]:
    """Return bank slide rows eligible for retrieval by query_id."""
    q_row = bank.slides.get(query_id)
    if q_row is not None:
        q_ds = q_row["dataset_id"]
        q_pat = q_row.get("patient_id")
        is_real_pat = bool(q_pat and q_pat != query_id)
    else:
        q_ds = bank.cfg.dataset
        q_pat = None
        is_real_pat = False
    eligible: list[dict[str, Any]] = []
    for row in bank.bank_rows:
        if row["dataset_id"] != q_ds:
            continue
        if row["slide_id"] == query_id:
            continue
        eval_inc = row.get("eval_include")
        if int(eval_inc if eval_inc is not None else 1) != 1:
            continue
        if is_real_pat and row.get("patient_id") == q_pat:
            continue
        eligible.append(row)
    return eligible


def first_list(
    bank: Bank,
    query_id: str,
    encoder: str = "titan",
    k: int | None = None,
    rule: str = "distance",
    query_vector: np.ndarray | None = None,
) -> list[Neighbour]:
    """Rank eligible bank cases for a query in one encoder space."""
    if encoder not in ENCODERS:
        raise KeyError(f"unknown encoder {encoder!r}")
    rows = eligible_bank(bank, query_id)
    if not rows:
        return []
    ids = [r["slide_id"] for r in rows]
    sp_vecs = bank.vectors[encoder]
    if query_vector is not None:
        q_vec = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    elif query_id in sp_vecs:
        q_vec = sp_vecs[query_id]
    else:
        raise KeyError(f"vector missing for {query_id} in {encoder}")
    matrix = np.stack([sp_vecs[sid] for sid in ids])
    ranked = rank_vectors(ids, matrix, q_vec, rule=rule)
    if k is not None:
        ranked = ranked[:k]
    labels = {r["slide_id"]: label_of(bank.cfg, r) for r in rows}
    out = [
        Neighbour(
            slide_id=sid,
            rank=idx,
            similarity=sim,
            distance=dist,
            label=labels[sid],
        )
        for idx, (sid, sim, dist) in enumerate(ranked, start=1)
    ]
    return out


def _table_cols(con: sqlite3.Connection, table: str) -> set[str]:
    """Column names of a SQLite table."""
    rows = con.execute(f"PRAGMA table_info({table})")
    cols = {r[1] for r in rows}
    return cols


@lru_cache(maxsize=32)
def _load_family_cached(db_path: str, mtime_ns: int) -> dict[str, Any]:
    """Read the family tables of bank.sqlite (cached per file version)."""
    del mtime_ns
    con = sqlite3.connect(f"file:{db_path}?immutable=1&mode=ro", uri=True)
    try:
        tables = {
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "label_family" not in tables:
            raise FamilyMapError(f"{db_path} has no label_family table")
        cols = _table_cols(con, "label_family")
        has_display = "family_display" in cols
        query = (
            "SELECT partition, label, family, kind, source, is_primary"
            + (", family_display" if has_display else "")
            + " FROM label_family"
        )
        rows = list(con.execute(query))
    finally:
        con.close()
    if not rows:
        raise FamilyMapError(f"label_family in {db_path} is empty")
    primary_name: str | None = None
    secondary_name: str | None = None
    primary: dict[str, str] = {}
    secondary: dict[str, str] = {}
    primary_display: dict[str, str] = {}
    secondary_display: dict[str, str] = {}
    kind_by_partition: dict[str, str] = {}
    for row in rows:
        if has_display:
            part, label, fam, kind, _src, is_prim, fam_disp = row
        else:
            part, label, fam, kind, _src, is_prim = row
            fam_disp = None
        kind_by_partition[part] = kind or ""
        disp = (fam_disp or "").strip() or fam
        if int(is_prim or 0) == 1:
            primary_name = part
            primary[label] = fam
            primary_display[label] = disp
        else:
            secondary_name = part
            secondary[label] = fam
            secondary_display[label] = disp
    if not primary:
        raise FamilyMapError(f"{db_path} has no primary family rows")
    out = {
        "primary_partition": primary_name,
        "secondary_partition": secondary_name,
        "primary": primary,
        "secondary": secondary,
        "primary_display": primary_display,
        "secondary_display": secondary_display,
        "kind_by_partition": kind_by_partition,
    }
    return out


def load_family_map(cfg: Config) -> dict[str, Any]:
    """Load the primary/secondary label family map from bank.sqlite."""
    db_path = paths(cfg).bank_db
    if not db_path.is_file():
        raise FamilyMapError(f"bank.sqlite missing at {db_path}")
    stat = db_path.stat()
    fmap = _load_family_cached(str(db_path.resolve()), int(stat.st_mtime_ns))
    return fmap


def display_name(
    fmap: dict[str, Any],
    label: str,
    *,
    secondary: bool = False,
) -> str | None:
    """Return display family name for a label."""
    key = "secondary_display" if secondary else "primary_display"
    slug_key = "secondary" if secondary else "primary"
    if label in fmap.get(key, {}):
        return fmap[key][label]
    return fmap.get(slug_key, {}).get(label)


def bare_label(text: str) -> str:
    """Strip trailing [family] suffix from a formatted label."""
    if not text:
        return text
    cleaned = _TRAILING_BRACKET.sub("", text).strip()
    return cleaned


def format_label(label: str, family: str | None) -> str:
    """Format label with optional [family] suffix."""
    if family:
        return f"{label} [{family}]"
    return label


def partitions_from_release(root: Path, dataset: str) -> list[dict] | None:
    """Load all partitions from release bank.sqlite label_family table."""
    db = Path(root) / dataset / "bank.sqlite"
    if not db.is_file():
        return None
    con = sqlite3.connect(f"file:{db}?immutable=1&mode=ro", uri=True)
    try:
        tables = {
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "label_family" not in tables:
            return None
        rows = list(
            con.execute(
                "SELECT partition, label, family, kind, source, is_primary "
                "FROM label_family ORDER BY partition, label"
            )
        )
    finally:
        con.close()
    if not rows:
        return None
    by_pid: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for pid, label, family, kind, source, is_primary in rows:
        if pid not in by_pid:
            role = "primary" if int(is_primary) == 1 else "secondary"
            by_pid[pid] = {
                "id": pid,
                "role": role,
                "mapping": {},
                "kind": kind,
                "source": source,
                "is_primary": int(is_primary),
            }
            order.append(pid)
        by_pid[pid]["mapping"][label] = family
    if not any(by_pid[p]["is_primary"] == 1 for p in order):
        by_pid[order[0]]["role"] = "primary"
        by_pid[order[0]]["is_primary"] = 1
    parts = [by_pid[p] for p in order]
    return parts


def partitions_from_knowledge(
    dataset: str,
    knowledge_dir: Path,
) -> list[dict[str, Any]]:
    """Load score partitions from <knowledge>/families-final.json."""
    if dataset not in VIEW_KEY:
        raise KeyError(f"unknown dataset for family maps: {dataset}")
    fam_file = Path(knowledge_dir) / "families-final.json"
    doc = json.loads(fam_file.read_text(encoding="utf-8"))
    parts = list(doc["views"][VIEW_KEY[dataset]]["partitions"])
    parts.sort(key=lambda p: (0 if p.get("primary") else 1, p["id"]))
    out: list[dict[str, Any]] = []
    for p in parts:
        role = "primary" if p.get("primary") else "secondary"
        out.append(
            {
                "id": p["id"],
                "role": role,
                "mapping": dict(p["label_to_group"]),
                "source": str(fam_file),
                "kind": p["kind"],
                "is_primary": 1 if role == "primary" else 0,
            }
        )
    if not out or out[0]["role"] != "primary":
        raise ValueError(f"{dataset}: missing primary partition")
    return out


def partition_maps_for(
    dataset: str,
    root: Path | None = None,
    knowledge_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Return primary and secondary score partitions for a dataset."""
    if root is not None:
        rel_parts = partitions_from_release(Path(root), dataset)
        if rel_parts:
            return rel_parts
    resolved_root = resolve_data_root(root)
    k_dir = resolve_knowledge_dir(resolved_root, knowledge_dir)
    parts = partitions_from_knowledge(dataset, k_dir)
    return parts


def row_meta(row: dict[str, Any]) -> dict[str, Any]:
    """Patient and site of a slide row, with self-ids treated as unknown."""
    pid = row.get("patient_id")
    real_pid = pid if pid and pid != row["slide_id"] else None
    site = row.get("tss_code") or None
    meta = {"patient_id": real_pid, "site": site}
    return meta
