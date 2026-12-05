from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import os
from pathlib import Path
from typing import Any

DATASET_VIEWS: dict[str, str] = {
    "bracs": "fine",
    "ai4skin": "main",
    "ubc-ocean": "main",
    "ebr-coarse30": "main",
}

DATASET_ORDER: tuple[str, ...] = (
    "bracs",
    "ai4skin",
    "ubc-ocean",
    "ebr-coarse30",
)

APS_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = APS_ROOT / "aps" / "prompts"

ENCODERS: tuple[str, ...] = ("titan", "prism", "prism2")
ABLATION_FIELDS: frozenset[str] = frozenset(
    {"retrievers", "card_strip_computed", "card_bare", "card_bank_fields"}
)


def active_encoders(cfg: Any = None) -> tuple[str, ...]:
    """Encoders in play: all three unless cfg.retrievers names a subset."""
    raw = getattr(cfg, "retrievers", None) if cfg is not None else None
    if not raw:
        return ENCODERS
    wanted = set(raw)
    return tuple(s for s in ENCODERS if s in wanted)

CONTRAST_ANSWERS_BY_DATASET: dict[str, str] = {
    "bracs": "bracs-fine-criteria-v1.json",
    "ai4skin": "ai4skin-main-criteria-new-views.json",
    "ubc-ocean": "ubc-ocean-main-criteria-new-views.json",
    "ebr-coarse30": "ebr-coarse30-main-criteria-v1.json",
}

LLM_PRESETS: dict[str, dict[str, Any]] = {
    "local": {
        "cache_label": "local",
        "base_url": "http://127.0.0.1:8000/v1",
        "model": "Qwen/Qwen3.8-27B",
        "api_key_env": "",
        "extra_body": {"enable_thinking": True},
        "tool_parse": "qwen",
        "max_tokens": 3000,
    },
    "nim": {
        "cache_label": "nim",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "model": "nvidia/nemotron-3-ultra-550b-a55b",
        "api_key_env": "NVIDIA_API_KEY",
        "extra_body": {},
        "tool_parse": "native",
        "max_tokens": 16384,
    },
}


@dataclass(frozen=True)
class Config:
    """Run settings; the defaults are the ones the recorded runs used."""

    datasets_root: Path
    dataset: str
    view: str = ""
    llm: str = "local"
    base_url: str = ""
    model: str = ""
    api_key_env: str = ""
    tool_parse: str = ""
    cache_label: str = ""
    temperature: float = 0.0
    seed: int = 20261001
    start_k: int = 5
    near_pool_k: int = 30
    contrast_max_vlm_asks: int = 56
    max_turns: int = 8
    verify_turns: int = 4
    wall_seconds: int = 1800
    context_cap_tokens: int = 60000
    payload_cap_chars: int = 12000
    max_tokens: int = 0
    reasoning: str = "low"
    tool_choice: str = "auto"
    disabled_tools: tuple[str, ...] = ()
    layout_engine: bool = True
    retrievers: tuple[str, ...] = ()
    card_strip_computed: bool = False
    card_bare: bool = False
    card_bank_fields: bool = False
    criteria_file: str = ""
    contrast_answers: str = ""
    experience_memory: str = ""
    morphology_url: str = ""
    knowledge_dir: Path | None = None

    def __post_init__(self) -> None:
        preset = LLM_PRESETS.get(self.llm, LLM_PRESETS["local"])
        if not self.view:
            view = DATASET_VIEWS.get(self.dataset, "main")
            object.__setattr__(self, "view", view)
        if not self.base_url:
            object.__setattr__(self, "base_url", preset["base_url"])
        if not self.model:
            object.__setattr__(self, "model", preset["model"])
        if not self.api_key_env and self.llm in LLM_PRESETS:
            object.__setattr__(self, "api_key_env", preset["api_key_env"])
        if not self.tool_parse:
            object.__setattr__(self, "tool_parse", preset["tool_parse"])
        if not self.max_tokens:
            object.__setattr__(self, "max_tokens", preset["max_tokens"])
        if not self.cache_label:
            object.__setattr__(self, "cache_label", preset["cache_label"])
        if not self.criteria_file:
            crit = criteria_file_for(self.dataset)
            object.__setattr__(self, "criteria_file", crit)


@dataclass(frozen=True)
class ResolvedPaths:
    """Resolved filesystem locations for data and knowledge."""

    data_root: Path
    catalog_db: Path
    bank_db: Path
    knowledge_dir: Path
    criteria_dir: Path
    calibration_dir: Path
    corpus_dir: Path


def criteria_file_for(dataset: str) -> str:
    """Return the criteria filename for a dataset."""
    if dataset in ("ai4skin", "ubc-ocean"):
        return "criteria-new-views.json"
    return "criteria-v1.json"


def contrast_answers_for(dataset: str) -> str:
    """Return the calibration filename for a dataset."""
    if dataset not in CONTRAST_ANSWERS_BY_DATASET:
        raise KeyError(f"no contrast answers for dataset {dataset!r}")
    return CONTRAST_ANSWERS_BY_DATASET[dataset]


def knowledge_dataset(cfg: Config) -> str:
    """Return the knowledge-base dataset key for a config."""
    if cfg.dataset == "bracs":
        return f"bracs-{cfg.view}"
    return cfg.dataset


def resolve_data_root(root: Path | str | None = None) -> Path:
    """Resolve data root from explicit argument or APS_DATA_ROOT."""
    if root is not None and str(root).strip():
        return Path(root).resolve()
    env_val = os.environ.get("APS_DATA_ROOT", "").strip()
    if env_val:
        return Path(env_val).resolve()
    raise ValueError("data root not provided and APS_DATA_ROOT is unset")


def resolve_knowledge_dir(
    data_root: Path,
    override: Path | str | None = None,
) -> Path:
    """Resolve knowledge directory from override, env, or data root."""
    if override is not None and str(override).strip():
        return Path(override).resolve()
    env_val = os.environ.get("APS_KNOWLEDGE_DIR", "").strip()
    if env_val:
        return Path(env_val).resolve()
    return (Path(data_root) / "knowledge").resolve()


def paths(cfg: Config) -> ResolvedPaths:
    """Resolve the data and knowledge paths for a Config."""
    root = resolve_data_root(cfg.datasets_root)
    ds_dir = root / cfg.dataset
    rt_dir = ds_dir / "runtime"
    k_dir = resolve_knowledge_dir(root, cfg.knowledge_dir)
    out = ResolvedPaths(
        data_root=root,
        catalog_db=rt_dir / "catalog.sqlite",
        bank_db=ds_dir / "bank.sqlite",
        knowledge_dir=k_dir,
        criteria_dir=k_dir / "criteria",
        calibration_dir=k_dir / "calibration",
        corpus_dir=k_dir / "corpus",
    )
    return out


def _file_sha(path_str: str) -> str:
    """ "sha256:<digest>" of a file, or "missing:<name>"."""
    p = Path(path_str)
    if not p.is_file():
        return f"missing:{p.name}"
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    return f"sha256:{digest}"


def config_hash(cfg: Config) -> str:
    """Compute canonical sha256 over configuration fields."""
    ignored = {
        "datasets_root",
        "knowledge_dir",
        "morphology_url",
    }
    file_fields = {"contrast_answers", "experience_memory"}
    payload: dict[str, Any] = {}
    for f in fields(cfg):
        if f.name in ignored:
            continue
        if f.name in ABLATION_FIELDS and getattr(cfg, f.name) == f.default:
            continue
        val = getattr(cfg, f.name)
        if f.name in file_fields and val:
            val = _file_sha(str(val))
        elif isinstance(val, Path):
            val = str(val)
        payload[f.name] = val
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return digest


def to_dict(cfg: Config) -> dict[str, Any]:
    """Serialize a Config to a JSON-safe dictionary."""
    raw = asdict(cfg)
    out: dict[str, Any] = {}
    for key, val in raw.items():
        if isinstance(val, Path):
            out[key] = str(val)
        elif isinstance(val, tuple):
            out[key] = list(val)
        else:
            out[key] = val
    return out
