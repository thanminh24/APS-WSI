from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from typing import Any

from aps.config import Config, contrast_answers_for, paths

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from in is it its of on or that the their "
    "this to was were with which what how when not no than then these those "
    "there has have had can also into more most such".split()
)


def _tokens(text: str) -> list[str]:
    """Lowercase word tokens of text without stopwords."""
    words = _WORD.findall(text.lower())
    filtered = [w for w in words if w not in _STOPWORDS]
    return filtered


def _normalize_text(text: str) -> str:
    """Lowercase text with non-alphanumerics turned into spaces."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _load_json(path: Path) -> Any:
    """Read a JSON file."""
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    return data


class KnowledgeBase:
    """BM25 knowledge store and fact graph loaded from knowledge_dir."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory).resolve()
        self.sources: dict[str, dict] = _load_json(
            self.directory / "sources.json"
        )["sources"]
        self.label_spaces: dict[str, dict] = _load_json(
            self.directory / "label_spaces.json"
        )["datasets"]
        self.passages: list[dict] = []
        for path in sorted((self.directory / "corpus").glob("*.json")):
            self.passages.extend(_load_json(path)["passages"])
        self._by_id = {p["id"]: p for p in self.passages}
        self._build_index()
        self._build_graph()

    def _build_index(self, k1: float = 1.5, b: float = 0.75) -> None:
        """Build the BM25 term counts and inverse document frequencies."""
        self._k1 = k1
        self._b = b
        self._doc_tf: list[Counter] = []
        self._doc_len: list[int] = []
        df: Counter = Counter()
        for passage in self.passages:
            toks = _tokens(passage["text"])
            tf = Counter(toks)
            self._doc_tf.append(tf)
            self._doc_len.append(len(toks))
            df.update(tf.keys())
        n = len(self.passages)
        self._avgdl = (sum(self._doc_len) / n) if n else 0.0
        self._idf = {
            tok: math.log(1 + (n - cnt + 0.5) / (cnt + 0.5))
            for tok, cnt in df.items()
        }

    def _score(self, query_tokens: list[str], idx: int) -> float:
        """BM25 score of one passage for the query tokens."""
        tf = self._doc_tf[idx]
        dl = self._doc_len[idx]
        score = 0.0
        for tok in set(query_tokens):
            freq = tf.get(tok, 0)
            if freq:
                num = self._idf[tok] * freq * (self._k1 + 1)
                den = freq + self._k1 * (
                    1 - self._b + self._b * dl / self._avgdl
                )
                score += num / den
        return score

    def _build_graph(self) -> None:
        """Collect the facts of every passage as graph edges."""
        self.edges: list[dict] = []
        for passage in self.passages:
            for fact in passage.get("facts", []):
                edge = dict(fact)
                edge["passage_id"] = passage["id"]
                self.edges.append(edge)

    def _dataset(self, dataset: str) -> dict:
        """Label space of a dataset; error if unknown."""
        if dataset not in self.label_spaces:
            known = sorted(self.label_spaces)
            raise ValueError(f"unknown dataset {dataset!r}; known={known}")
        return self.label_spaces[dataset]

    def _format(self, passage: dict, score: float) -> dict[str, Any]:
        """Passage with its source details and score."""
        src = self.sources[passage["source_id"]]
        out = {
            "text": passage["text"],
            "source_id": passage["source_id"],
            "passage_id": passage["id"],
            "locator": passage["locator"],
            "license": src["license"],
            "topic": passage["topic"],
            "he_observable": passage["he_observable"],
            "score": round(score, 4),
        }
        return out

    def retrieve_passages(
        self,
        query: str,
        dataset: str,
        k: int = 3,
    ) -> dict[str, Any]:
        """Return top-k BM25 passages for a query within a dataset."""
        self._dataset(dataset)
        q_toks = _tokens(query)
        scored: list[tuple[float, int]] = []
        for idx, passage in enumerate(self.passages):
            if dataset in passage["datasets"]:
                val = self._score(q_toks, idx)
                if val > 0:
                    scored.append((val, idx))
        scored.sort(key=lambda item: (-item[0], item[1]))
        passages = [
            self._format(self.passages[idx], val) for val, idx in scored[:k]
        ]
        out = {"query": query, "dataset": dataset, "passages": passages}
        return out

    def entity_of(self, dataset: str, label: str) -> str | None:
        """Map a view label to its knowledge entity (name, initials, text)."""
        labels = self._dataset(dataset)["labels"]
        fine = {k: v["entity"] for k, v in labels.items() if "members" not in v}
        want = _normalize_text(label)
        initials = "".join(word[0] for word in want.split())
        for target in (want, initials):
            for key, ent in fine.items():
                if _normalize_text(key) == target:
                    return ent
        votes = {
            ent: sum(
                _normalize_text(p["text"]).count(want)
                for p in self.passages
                if dataset in p["datasets"] and p["entities"] == [ent]
            )
            for ent in fine.values()
        }
        best = max(votes, key=votes.get, default=None)
        found = best if best is not None and votes[best] > 0 else None
        return found

    def pair_passages(
        self,
        dataset: str,
        label_a: str,
        label_b: str,
        k: int = 2,
        joint_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Passages on how two labels relate: shared ones first, then each."""
        ent_a = self.entity_of(dataset, label_a)
        ent_b = self.entity_of(dataset, label_b)
        q_toks = _tokens(f"{label_a} {label_b}")
        pool = [
            i for i, p in enumerate(self.passages) if dataset in p["datasets"]
        ]

        def ranked(want: set[str | None]) -> list[int]:
            hits = [
                i for i in pool if want <= set(self.passages[i]["entities"])
            ]
            return sorted(hits, key=lambda i: (-self._score(q_toks, i), i))

        order: list[int] = []
        wants = (
            [{ent_a, ent_b}]
            if joint_only
            else [
                {ent_a, ent_b},
                {ent_b},
                {ent_a},
            ]
        )
        for want in wants:
            if None in want:
                continue
            order += [i for i in ranked(want) if i not in order]
        out = [
            self._format(self.passages[i], self._score(q_toks, i))
            for i in order[:k]
        ]
        return out

    def coverage(self, dataset: str) -> dict[str, Any]:
        """Return passage coverage counts per label for a dataset."""
        labels = self._dataset(dataset)["labels"]
        counts = Counter(v["coverage"] for v in labels.values())
        uncovered = sorted(
            k for k, v in labels.items() if v["coverage"] == "uncovered"
        )
        partial = sorted(
            k for k, v in labels.items() if v["coverage"] == "partial"
        )
        out = {
            "dataset": dataset,
            "counts": dict(counts),
            "uncovered": uncovered,
            "partial": partial,
        }
        return out


def criteria_path(cfg: Config) -> Path:
    """Resolve the criteria JSON path inside the knowledge directory."""
    res_paths = paths(cfg)
    target = res_paths.criteria_dir / cfg.criteria_file
    if not target.is_file():
        raise FileNotFoundError(f"criteria file missing: {target}")
    return target


def calibration_path(cfg: Config) -> Path | None:
    """Resolve the frozen contrast calibration file if configured."""
    if cfg.contrast_answers:
        p = Path(cfg.contrast_answers)
        if p.is_file():
            return p
        res_paths = paths(cfg)
        cand = res_paths.calibration_dir / p.name
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"contrast answers missing: {p}")
    name = contrast_answers_for(cfg.dataset)
    cand = paths(cfg).calibration_dir / name
    if cand.is_file():
        return cand
    return None


def load_criteria(cfg: Config) -> dict[str, Any]:
    """Load criteria definitions for the configured dataset."""
    data = _load_json(criteria_path(cfg))
    return data


@lru_cache(maxsize=4)
def load_kb(directory: str) -> KnowledgeBase:
    """Load one knowledge base per folder and keep it for reuse."""
    kb = KnowledgeBase(Path(directory))
    return kb
