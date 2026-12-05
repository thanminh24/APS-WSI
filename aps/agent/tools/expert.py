from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

import numpy as np
import requests

from aps.agent.tools import ToolContext, ToolError
from aps.retrieval.bank import (
    bare_label,
    display_name,
    format_label,
    load_family_map,
)
from aps.retrieval.neighbourhood import profile, query_view, round4

PRISM2_REVISION = "450352d0ddc6b42b21ce20794ce0fbefe6b5a47a"
DECODER_CONFIG: dict[str, Any] = {
    "max_new_tokens": 160,
    "sampling": "greedy",
    "dtype": "bfloat16",
}
DEFAULT_MAX_NEW_TOKENS = 160
MAX_QUESTION_CHARS = 600
PROVENANCE = "generated"
HTTP_TIMEOUT_S = float(os.environ.get("MORPHOLOGY_HTTP_TIMEOUT_S", "600"))
HEALTH_TIMEOUT_S = 2.0
EXPERT_DISABLED_NOTICE = (
    "Expert Opinion disabled: PRISM2 server not available; "
    "continuing without it."
)

MIN_BANK_RATE_GAP = 0.30
MIN_BANK_N = 10
MIN_LIVE_N = 3
MIN_LIVE_RATE_GAP = 2 / 3
MIN_QUESTION_LR = 2.0
POOLED_YES_MIN = 0.15
POOLED_YES_MAX = 0.85
PER_QUESTION_LOG_LR_CAP = math.log(4)
TOTAL_LOG_CAP = math.log(16)
FAVOURS_LOG_LR = math.log(2)
UNLOCK_LOG_LR = math.log(4)
QUESTION_TEMPLATE = "{question} Answer with one word: yes, no, or unclear."
_ANSWER_WORD = re.compile(
    r"^[^a-z]*(yes|no|unclear|uncertain|cannot|unable|"
    r"indeterminate|not assessable)\b"
)
_MENU_NOTE = (
    "Closed, sourced criteria. Call with pair (and optional target, "
    "questions, m, space) to ask. Answers are model-generated and can be "
    "generic or wrong; the combined likelihood ratio is a capped sum and "
    "an upper bound."
)


class MorphologyUnavailable(RuntimeError):
    """Raised when the PRISM2 morphology backend fails or is unreachable."""


class UnavailableBackend:
    """Stub morphology backend when PRISM2 is not configured."""

    def ask(self, _target: str, _question: str) -> dict[str, Any]:
        """Report that no morphology backend is available."""
        return {
            "status": "UNAVAILABLE",
            "answer": None,
            "provenance": PROVENANCE,
        }


class HttpPrism2Decoder:
    """PRISM2 decode over HTTP POST /v1/morphology."""

    def __init__(self, base_url: str, timeout: float | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        env_to = os.environ.get(
            "MORPHOLOGY_HTTP_TIMEOUT_S", str(HTTP_TIMEOUT_S)
        )
        self.timeout = float(timeout if timeout is not None else env_to)

    def answer(self, latents: Any, prompt: str, max_new_tokens: int) -> str:
        """Send slide latents and question to the PRISM2 server."""
        import torch

        buf = io.BytesIO()
        tensor = (
            latents.detach().cpu() if hasattr(latents, "detach") else latents
        )
        torch.save({"latents": tensor}, buf)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        payload = {
            "question": prompt,
            "max_new_tokens": int(max_new_tokens),
            "latents_b64": b64,
        }
        to = (60.0, float(self.timeout))
        last_err: Exception | None = None
        resp = None
        for attempt in range(2):
            try:
                resp = requests.post(
                    f"{self.base_url}/v1/morphology",
                    json=payload,
                    timeout=to,
                )
                last_err = None
                break
            except requests.RequestException as exc:
                last_err = exc
                if attempt == 0:
                    time.sleep(2.0)
        if last_err is not None or resp is None:
            raise MorphologyUnavailable(
                f"morphology HTTP transport: {last_err}"
            )
        if resp.status_code != 200:
            raise MorphologyUnavailable(
                f"morphology HTTP {resp.status_code}: {resp.text[:200]}"
            )
        data = resp.json()
        if data.get("status") not in (None, "OK") and "answer" not in data:
            raise MorphologyUnavailable(f"morphology bad body: {data!r}"[:240])
        return str(data["answer"])


class Prism2Service:
    """Cached per-slide PRISM2 morphology question-answering service."""

    def __init__(
        self,
        datasets_root: Path | str,
        dataset: str,
        cache_dir: Path | str,
        decoder: Any = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        decoder_identity: str | None = None,
    ) -> None:
        self.root = Path(datasets_root)
        self.dataset = dataset
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._decoder = decoder
        self.max_new_tokens = max_new_tokens
        default_id = (
            f"prism2@{PRISM2_REVISION}:"
            f"{json.dumps(DECODER_CONFIG, sort_keys=True)}"
        )
        self.decoder_identity = decoder_identity or default_id
        self._gpu = threading.Lock()
        self.stats: dict[str, Any] = {
            "asked": 0,
            "cached": 0,
            "seconds": 0.0,
            "errors": 0,
            "case_had_error": False,
        }

    def _get_decoder(self) -> Any:
        """Load the in-process PRISM2 decoder on first use."""
        if self._decoder is None:
            from aps.agent.prism2_server import Decoder

            self._decoder = Decoder()
        return self._decoder

    def _latents(self, slide_id: str) -> Any:
        """Stored PRISM2 latents of a slide."""
        import torch

        path = self.root / self.dataset / "latents" / f"{slide_id}.pt"
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        return loaded["latents"]

    def _key(self, slide_id: str, question: str) -> Path:
        """Cache file for one slide and question."""
        raw = json.dumps(
            [
                self.dataset,
                slide_id,
                question,
                self.max_new_tokens,
                self.decoder_identity,
            ]
        ).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def answer(self, slide_id: str, question: str) -> dict[str, Any]:
        """Answer a morphology question for slide_id, using disk cache."""
        cache_file = self._key(slide_id, question)
        if cache_file.exists():
            self.stats["cached"] += 1
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            return {**cached, "cached": True}
        with self._gpu:
            if cache_file.exists():
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                return {**cached, "cached": True}
            t0 = time.time()
            text = self._get_decoder().answer(
                self._latents(slide_id),
                question,
                self.max_new_tokens,
            )
            took = round(time.time() - t0, 1)
        out = {
            "status": "OK",
            "answer": text,
            "seconds": took,
            "provenance": PROVENANCE,
            "max_new_tokens": self.max_new_tokens,
        }
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(out), encoding="utf-8")
        os.replace(tmp, cache_file)
        self.stats["asked"] += 1
        self.stats["seconds"] += took
        return out

    def bind(
        self,
        query_id: str,
        query_latents: Any = None,
    ) -> BoundMorphology:
        """Bind service to a specific query slide."""
        self.stats["case_had_error"] = False
        return BoundMorphology(self, query_id, query_latents=query_latents)


class BoundMorphology:
    """Per-case morphology handle with circuit breaker."""

    def __init__(
        self,
        service: Prism2Service,
        query_id: str,
        *,
        query_latents: Any = None,
    ) -> None:
        self.service = service
        self.query_id = query_id
        self.query_latents = query_latents
        self._circuit_open = False

    def ask(self, target: str, question: str) -> dict[str, Any]:
        """Ask a question about 'query' or a bank slide_id."""
        cleaned = question.strip()
        if not cleaned or len(cleaned) > MAX_QUESTION_CHARS:
            return {
                "status": "REJECTED",
                "reason": f"question must be 1 to {MAX_QUESTION_CHARS} chars",
            }
        if self._circuit_open:
            return {
                "status": "ERROR",
                "target": target,
                "question": cleaned,
                "answer": None,
                "note": "morphology circuit open after prior ERROR",
                "provenance": PROVENANCE,
            }
        slide = self.query_id if target == "query" else target
        try:
            if target == "query" and self.query_latents is not None:
                text = self.service._get_decoder().answer(
                    self.query_latents,
                    cleaned,
                    self.service.max_new_tokens,
                )
                res = {"status": "OK", "answer": text}
            else:
                res = self.service.answer(slide, cleaned)
        except MorphologyUnavailable as exc:
            self._circuit_open = True
            self.service.stats["errors"] += 1
            self.service.stats["case_had_error"] = True
            return {
                "status": "ERROR",
                "target": target,
                "question": cleaned,
                "answer": None,
                "note": str(exc)[:200],
                "provenance": PROVENANCE,
            }
        return {
            "status": res["status"],
            "target": target,
            "question": cleaned,
            "answer": res["answer"],
            "provenance": PROVENANCE,
        }


def check_prism2_health(url: str, timeout: float = HEALTH_TIMEOUT_S) -> bool:
    """Return True if the PRISM2 server answers GET /health with 200."""
    base = (url or "").strip().rstrip("/")
    if not base:
        return False
    try:
        resp = requests.get(f"{base}/health", timeout=timeout)
    except requests.RequestException:
        return False
    return resp.status_code == 200


def has_latents(datasets_root: Path | str, dataset: str) -> bool:
    """Return True if the dataset has at least one stored PRISM2 latent."""
    lat_dir = Path(datasets_root) / dataset / "latents"
    if not lat_dir.is_dir():
        return False
    return any(lat_dir.glob("*.pt"))


def expert_opinion_available(
    url: str,
    datasets_root: Path | str,
    dataset: str,
    *,
    timeout: float = HEALTH_TIMEOUT_S,
) -> bool:
    """Return True when PRISM2 is reachable and the view has slide latents."""
    if not (url or "").strip():
        return False
    if not has_latents(datasets_root, dataset):
        return False
    return check_prism2_health(url, timeout=timeout)


def make_morphology_service(
    datasets_root: Path | str,
    dataset: str,
    cache_dir: Path | str,
    decoder: Any = None,
    morphology_url: str = "",
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    decoder_identity: str | None = None,
) -> Prism2Service:
    """Create Prism2Service using HTTP decoder when morphology_url is set."""
    if morphology_url and decoder is None:
        decoder = HttpPrism2Decoder(morphology_url)
        if decoder_identity is None:
            decoder_identity = f"prism2-http@{morphology_url.rstrip('/')}"
    svc = Prism2Service(
        datasets_root,
        dataset,
        cache_dir,
        decoder=decoder,
        max_new_tokens=max_new_tokens,
        decoder_identity=decoder_identity,
    )
    return svc


def parse_answer(text: str | None) -> str:
    """Map PRISM2 text reply to 'yes', 'no', or 'unclear'."""
    if not text:
        return "unclear"
    match = _ANSWER_WORD.match(text.strip().lower())
    if not match:
        return "unclear"
    tok = match.group(1)
    return tok if tok in ("yes", "no") else "unclear"


def combine_phrasings(a1: str, a2: str) -> str:
    """Combine two question phrasings; disagreements become 'unstable'."""
    return a1 if a1 == a2 else "unstable"


def find_pair(
    criteria: dict[str, Any] | None,
    x: str,
    y: str,
) -> dict[str, Any] | None:
    """Find approved criteria entry for unordered label pair (x, y)."""
    for pair in (criteria or {}).get("pairs", []):
        if set(pair["labels"]) == {x, y}:
            return pair
    return None


def _asks_used(ctx: ToolContext) -> int:
    """Morphology questions asked so far in this case."""
    return int((ctx.cache or {}).get("contrast_vlm_asks") or 0)


def _bump_ask(ctx: ToolContext) -> None:
    """Count one more morphology question for this case."""
    ctx.cache["contrast_vlm_asks"] = _asks_used(ctx) + 1


def asks_per_question(m: int) -> int:
    """Total VLM asks for one question (query + 2*m references, 2 phrasings)."""
    return 2 + 4 * int(m)


def ask_question(
    ctx: ToolContext,
    target: str,
    question: dict[str, Any],
) -> dict[str, Any]:
    """Ask both phrasings of one criterion question."""
    backend = ctx.morphology
    if backend is None:
        return {
            "a1": None,
            "a2": None,
            "final": "unavailable",
            "status": "UNAVAILABLE",
        }
    out: list[str] = []
    for text in (question["text"], question["paraphrase"]):
        _bump_ask(ctx)
        res = backend.ask(target, QUESTION_TEMPLATE.format(question=text))
        if res.get("status") != "OK":
            return {
                "a1": None,
                "a2": None,
                "final": "unavailable",
                "status": res.get("status", "UNAVAILABLE"),
            }
        out.append(parse_answer(res.get("answer")))
    return {
        "a1": out[0],
        "a2": out[1],
        "final": combine_phrasings(out[0], out[1]),
        "status": "OK",
    }


def _rates_from_counts(
    n: dict[str, int],
    yes: dict[str, int],
    x: str,
    y: str,
    *,
    min_n: int,
    delta: float,
) -> dict[str, Any]:
    """Yes-rates and likelihood ratios for labels x and y."""
    if min(n.values()) < min_n:
        return {
            "n": n,
            "yes": yes,
            "informative": False,
            "reason": f"fewer than {min_n} answered bank cases",
        }
    rate = {c: yes[c] / n[c] for c in n}
    smooth = {c: (yes[c] + 1) / (n[c] + 2) for c in n}
    diff = abs(rate[x] - rate[y])
    return {
        "n": n,
        "yes": yes,
        "yes_rate": {c: round4(v) for c, v in rate.items()},
        "d": round4(diff),
        "informative": diff >= delta,
        "lr_yes": round4(smooth[x] / smooth[y]),
        "lr_no": round4((1 - smooth[x]) / (1 - smooth[y])),
        "lr_direction": f"> 1 favours {x}",
    }


def bank_rates(
    ctx: ToolContext,
    qid: str,
    x: str,
    y: str,
) -> dict[str, Any] | None:
    """Compute discriminability from frozen bank answers."""
    answers = ctx.contrast_answers or {}
    if not answers:
        return None
    eligible = set(ctx.ids)
    n = {x: 0, y: 0}
    yes = {x: 0, y: 0}
    for sid, per_q in answers.items():
        lab = ctx.labels.get(sid)
        if sid not in eligible or lab not in n or qid not in per_q:
            continue
        ans = per_q[qid]
        ans = ans.get("final") if isinstance(ans, dict) else ans
        if ans in ("yes", "no", "unclear", "unstable"):
            n[lab] += 1
            yes[lab] += int(ans == "yes")
    rates = _rates_from_counts(
        n, yes, x, y, min_n=MIN_BANK_N, delta=MIN_BANK_RATE_GAP
    )
    return rates


def live_rates(
    finals_by_label: dict[str, list[str]],
    x: str,
    y: str,
) -> dict[str, Any] | None:
    """Compute discriminability from live reference answers."""
    n = {x: 0, y: 0}
    yes = {x: 0, y: 0}
    for lab in (x, y):
        for ans in finals_by_label.get(lab, []):
            if ans in ("yes", "no", "unclear", "unstable"):
                n[lab] += 1
                yes[lab] += int(ans == "yes")
    if n[x] == 0 and n[y] == 0:
        return None
    out = _rates_from_counts(
        n, yes, x, y, min_n=MIN_LIVE_N, delta=MIN_LIVE_RATE_GAP
    )
    if out.get("informative"):
        out["weak"] = True
    return out


def question_log_lr(answer: str, rates: dict[str, Any] | None) -> float | None:
    """Return ln(LR) when answer and rates pass LR and pooled-rate gates."""
    if rates is None or answer not in ("yes", "no"):
        return None
    if "lr_yes" not in rates or "lr_no" not in rates:
        return None
    n = rates.get("n") or {}
    yes = rates.get("yes") or {}
    n_tot = sum(int(v) for v in n.values())
    if n_tot <= 0:
        return None
    pooled = sum(float(v) for v in yes.values()) / n_tot
    if not (POOLED_YES_MIN <= pooled <= POOLED_YES_MAX):
        return None
    lr = rates["lr_yes"] if answer == "yes" else rates["lr_no"]
    if lr is None or lr <= 0:
        return None
    if not (lr >= MIN_QUESTION_LR or lr <= 1.0 / MIN_QUESTION_LR):
        return None
    return math.log(float(lr))


def combine_log_lr(values: list[float]) -> dict[str, Any]:
    """Capped sum of per-question log-LRs."""
    capped = [
        max(-PER_QUESTION_LOG_LR_CAP, min(PER_QUESTION_LOG_LR_CAP, float(v)))
        for v in values
    ]
    total = sum(capped) if capped else 0.0
    total = max(-TOTAL_LOG_CAP, min(TOTAL_LOG_CAP, total))
    favours: str | None = None
    if abs(total) >= FAVOURS_LOG_LR:
        favours = "x" if total > 0 else "y"
    out = {
        "log_lr": total,
        "lr": math.exp(total),
        "favours": favours,
        "n_counted": len(capped),
    }
    return out


def _references(
    ctx: ToolContext,
    space: str,
    labels: list[str],
    m: int,
) -> dict[str, list[str]]:
    """The query's m nearest bank cases of each label."""
    prof = profile(ctx, space)
    qv = query_view(ctx, prof, "query")
    out: dict[str, list[str]] = {}
    for lab in labels:
        cls_idx = prof.classes.index(lab)
        out[lab] = [
            prof.ids[int(i)]
            for i in qv.order
            if prof.y[i] == cls_idx and np.isfinite(qv.sims[i])
        ][:m]
    return out


def _pick_rates(
    frozen: dict[str, Any] | None,
    live: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, str]:
    """Choose frozen bank rates or live rates, with the reason."""
    if frozen is not None and frozen.get("informative"):
        return frozen, "bank-computed (frozen bank answers)"
    if frozen is not None and (
        min(frozen.get("n", {}).values() or [0]) >= MIN_BANK_N
    ):
        return frozen, "bank-computed (frozen; uninformative on this question)"
    if live is not None and live.get("informative"):
        return live, (
            "live-refs (nearest bank cases of each label; weak small-n)"
        )
    if frozen is not None:
        return frozen, "bank-computed (frozen; under-powered or uninformative)"
    if live is not None:
        return live, "live-refs (uninformative on this question)"
    return None, "unavailable: no frozen answers and no live reference answers"


def _select_questions(
    pair: dict[str, Any],
    question_ids: list[str] | None,
) -> list[dict[str, Any]]:
    """Questions of a pair, limited to question_ids if given."""
    qs = list(pair["questions"])
    if question_ids is None:
        return qs
    by_id = {q["id"]: q for q in qs}
    for qid in question_ids:
        if qid not in by_id:
            raise ToolError(
                "bad_arguments",
                f"unknown question id {qid!r} for this pair",
            )
    return [by_id[qid] for qid in question_ids]


def evaluate_pair(
    ctx: ToolContext,
    x: str,
    y: str,
    m: int,
    space: str,
    pair: dict[str, Any],
    *,
    ask_target: str = "query",
    question_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate criteria for label pair (x, y) and compute combined LR."""
    questions = _select_questions(pair, question_ids)
    refs = _references(ctx, space, [x, y], m)
    frozen = ctx.contrast_answers or {}
    rows: list[dict[str, Any]] = []
    tally: dict[str, int] = {x: 0, y: 0, "none": 0}
    unstable = 0
    disc_notes: list[str] = []
    counted_llrs: list[float] = []
    counted_weak: list[bool] = []
    max_asks = int(getattr(ctx.cfg, "contrast_max_vlm_asks", 56))
    for q in questions:
        frozen_rates = bank_rates(ctx, q["id"], x, y)
        skip_live = (
            frozen_rates is not None
            and min(frozen_rates.get("n", {}).values() or [0]) >= MIN_BANK_N
        )
        need = 2 if skip_live else asks_per_question(m)
        if max_asks > 0 and (_asks_used(ctx) + need) > max_asks:
            note = "skipped: contrast ask budget"
            disc_notes.append(note)
            tally["none"] += 1
            rows.append(
                {
                    "question_id": q["id"],
                    "criterion": q["text"],
                    "source": q.get("source", ""),
                    "query": None,
                    "query_phrasings": [None, None],
                    "references_yes": {x: "0/0", y: "0/0"},
                    "bank": None,
                    "points_to": None,
                    "discriminability_source": note,
                }
            )
            continue
        qa = ask_question(ctx, ask_target, q)
        unstable += int(qa["final"] == "unstable")
        ref_yes: dict[str, str] = {}
        finals_by_label: dict[str, list[str]] = {x: [], y: []}
        for lab in (x, y):
            finals: list[str] = []
            for sid in refs[lab]:
                stored = frozen.get(sid, {}).get(q["id"]) if frozen else None
                final = (
                    stored.get("final") if isinstance(stored, dict) else stored
                )
                if final is None and not skip_live:
                    final = ask_question(ctx, sid, q)["final"]
                elif final is None and skip_live:
                    final = "unavailable"
                finals.append(str(final))
            finals_by_label[lab] = finals
            answered = [a for a in finals if a not in ("", "unavailable")]
            yes_cnt = sum(1 for a in answered if a == "yes")
            ref_yes[lab] = f"{yes_cnt}/{len(answered)}"
        live = None if skip_live else live_rates(finals_by_label, x, y)
        rates, note = _pick_rates(frozen_rates, live)
        disc_notes.append(note)
        llr = question_log_lr(qa["final"], rates)
        pt: str | None = None
        if llr is not None:
            pt = x if llr > 0 else (y if llr < 0 else None)
            counted_llrs.append(llr)
            is_weak = bool(isinstance(rates, dict) and rates.get("weak"))
            counted_weak.append(is_weak)
            tally[pt if pt else "none"] += 1
        else:
            tally["none"] += 1
        rows.append(
            {
                "question_id": q["id"],
                "criterion": q["text"],
                "source": q.get("source", ""),
                "query": qa["final"],
                "query_phrasings": [qa["a1"], qa["a2"]],
                "references_yes": ref_yes,
                "bank": rates,
                "points_to": pt,
                "discriminability_source": note,
            }
        )
    if any("live-refs" in n and "uninformative" not in n for n in disc_notes):
        disc = (
            "live-refs (nearest bank cases of each label); "
            "frozen used when informative"
        )
    elif frozen:
        disc = "bank-computed (frozen bank answers)"
    elif any("live-refs" in n for n in disc_notes):
        disc = "live-refs (nearest bank cases of each label)"
    else:
        disc = (
            "unavailable: no frozen answers and no live reference answers; "
            "treat answers as uncalibrated"
        )
    combined_raw = combine_log_lr(counted_llrs)
    fav_raw = combined_raw["favours"]
    fav_label = x if fav_raw == "x" else (y if fav_raw == "y" else None)
    combined: dict[str, Any] = {
        "log_lr": round4(combined_raw["log_lr"]),
        "lr": round4(combined_raw["lr"]),
        "favours": fav_label,
        "n_counted": combined_raw["n_counted"],
        "note": (
            "capped sum of per-question log likelihood ratios; "
            "questions are correlated, treat as an upper bound"
        ),
    }
    show_refs: dict[str, list[str]] = refs
    show_pair: list[str] = [x, y]
    fmap = load_family_map(ctx.cfg)

    def fmt(lab: str) -> str:
        return format_label(lab, display_name(fmap, lab))

    show_pair = [fmt(x), fmt(y)]
    show_refs = {fmt(lab): ids for lab, ids in refs.items()}
    if combined.get("favours"):
        combined["favours"] = fmt(str(combined["favours"]))
    tally = {(fmt(k) if k in (x, y) else k): v for k, v in tally.items()}
    n_counted = combined_raw["n_counted"]
    strong = (
        n_counted > 0
        and abs(combined_raw["log_lr"]) >= UNLOCK_LOG_LR
        and any(not w for w in counted_weak)
    )
    out = {
        "pair": show_pair,
        "space": space,
        "m": m,
        "criteria_version": (ctx.criteria or {}).get("version"),
        "criteria_status": (ctx.criteria or {}).get("status"),
        "references": show_refs,
        "rows": rows,
        "tally": {
            **tally,
            "note": (
                "count of counted questions (LR gate + pooled yes-rate band) "
                "pointing each way; not a probability — see combined for the "
                "capped log-LR sum"
            ),
        },
        "combined": combined,
        "unstable_answers": unstable,
        "asks_used": _asks_used(ctx),
        "asks_budget": max_asks,
        "provenance": {
            "answers": "generated (PRISM2)",
            "discriminability": disc,
        },
        "strong_points_to": bool(strong),
        "questions_asked": [q["id"] for q in questions],
    }
    return out


def menu(ctx: ToolContext) -> dict[str, Any]:
    """Return available criteria pairs and questions."""
    pairs = [
        {
            "labels": list(p["labels"]),
            "questions": [
                {
                    "id": q["id"],
                    "text": q["text"],
                    "source": q.get("source", ""),
                }
                for q in p.get("questions", [])
            ],
        }
        for p in (ctx.criteria or {}).get("pairs", []) or []
    ]
    return {"menu": pairs, "note": _MENU_NOTE}


def run(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Run expert_opinion criteria evaluation or return the menu."""
    pair_arg = args.get("pair")
    if not pair_arg:
        return menu(ctx)
    x = bare_label(pair_arg[0])
    y = bare_label(pair_arg[1])
    m = int(args.get("m", 3))
    space = args.get("space", "titan")
    target = args.get("target", "query")
    question_ids = args.get("questions")
    bank_labels = set(ctx.labels.values())
    for lab in (x, y):
        if lab not in bank_labels:
            raise ToolError(
                "bad_arguments", f"label {lab!r} is not a bank label"
            )
    if target != "query":
        bad = target in (ctx.query_id, getattr(ctx, "opaque_id", None))
        if bad or target not in ctx.ids:
            raise ToolError(
                "not_a_bank_case",
                f"target {target!r} is not an eligible bank slide id",
            )
    pair = find_pair(ctx.criteria, x, y)
    if pair is None:
        avail = [
            "/".join(p["labels"])
            for p in (ctx.criteria or {}).get("pairs", []) or []
        ]
        return {
            "pair": [x, y],
            "criteria": "none approved",
            "available": avail,
        }
    pk = tuple(sorted((x, y)))
    q_key = tuple(question_ids) if question_ids is not None else None
    key = ("expert_opinion", pk[0], pk[1], q_key, target, m, space)
    if key in ctx.cache:
        return ctx.cache[key]
    result = evaluate_pair(
        ctx,
        x,
        y,
        m,
        space,
        pair,
        ask_target=target,
        question_ids=question_ids,
    )
    result["target"] = target
    ctx.cache[key] = result
    return result


def calibrate(
    datasets_root: Path | str,
    dataset: str,
    view: str,
    out_path: Path | str,
    morphology_url: str = "",
) -> dict[str, Any]:
    """Offline calibration of bank criteria answers into a frozen JSON file."""
    from aps.config import Config, knowledge_dataset
    from aps.retrieval.bank import open_bank
    from aps.retrieval.knowledge import load_criteria

    cfg = Config(
        datasets_root=Path(datasets_root),
        dataset=dataset,
        view=view,
        morphology_url=morphology_url,
    )
    bank = open_bank(cfg)
    criteria = load_criteria(cfg)
    kb_ds = knowledge_dataset(cfg)
    crit_view = criteria["views"].get(kb_ds, {"pairs": []})
    svc = make_morphology_service(
        datasets_root,
        dataset,
        Path(out_path).parent / "morph_cache",
        morphology_url=morphology_url,
    )
    questions = [
        q for p in crit_view.get("pairs", []) for q in p.get("questions", [])
    ]
    answers: dict[str, dict[str, Any]] = {}
    for row in bank.bank_rows:
        if row["dataset_id"] != dataset:
            continue
        sid = row["slide_id"]
        per_q: dict[str, Any] = {}
        for q in questions:
            r1 = svc.answer(sid, QUESTION_TEMPLATE.format(question=q["text"]))
            r2 = svc.answer(
                sid, QUESTION_TEMPLATE.format(question=q["paraphrase"])
            )
            a1 = parse_answer(r1.get("answer"))
            a2 = parse_answer(r2.get("answer"))
            per_q[q["id"]] = {
                "a1": a1,
                "a2": a2,
                "final": combine_phrasings(a1, a2),
            }
        answers[sid] = per_q
    payload = {
        "criteria_version": criteria.get("version"),
        "dataset": dataset,
        "view": view,
        "answers": answers,
    }
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
