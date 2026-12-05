from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


class ToolError(Exception):
    """Typed refusal returned to the model as an error card."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass
class ToolContext:
    """Execution context passed to every tool."""

    cfg: Any
    query_id: str
    opaque_id: str
    ids: list[str]
    labels: dict[str, str]
    vectors: dict[str, tuple[np.ndarray, np.ndarray]]
    documents: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    knowledge_fn: Callable | None = None
    morphology: Any | None = None
    n_classes: int = 0
    cache: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    query_meta: dict[str, Any] = field(default_factory=dict)
    criteria: dict[str, Any] | None = None
    contrast_answers: dict[str, Any] | None = None
    experience: dict[str, Any] | None = None


def registry(cfg: Any = None) -> dict[str, Callable[[ToolContext, dict], dict]]:
    """Return the active tool dispatch table for cfg."""
    from aps.agent.tools import experience, expert, finish, rag, search
    from aps.agent.tools.specs import enabled_tools

    dispatch = {
        "search": search.run,
        "vet": search.run_vet,
        "rag": rag.run,
        "expert_opinion": expert.run,
        "experience": experience.run,
        "finish": finish.run,
    }
    enabled = set(enabled_tools(cfg))
    active = {name: fn for name, fn in dispatch.items() if name in enabled}
    return active
