from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import requests

from aps.config import APS_ROOT, LLM_PRESETS, Config

_TOOL_BLOCK = re.compile(
    r"<tool_call>\s*(.*?)\s*</tool_call>",
    re.DOTALL | re.IGNORECASE,
)
_TOOL_OPEN = re.compile(
    r"<tool_call>\s*(.*)\Z",
    re.DOTALL | re.IGNORECASE,
)
_FUNCTION_XML = re.compile(
    r"<function\s*=\s*([A-Za-z0-9_.-]+)\s*>(.*?)</function>",
    re.DOTALL | re.IGNORECASE,
)
_FUNCTION_OPEN = re.compile(
    r"<function\s*=\s*([A-Za-z0-9_.-]+)\s*>(.*)\Z",
    re.DOTALL | re.IGNORECASE,
)
_XML_PARAMETER = re.compile(
    r"<parameter\s*=\s*([A-Za-z0-9_.-]+)\s*>(.*?)</parameter>",
    re.DOTALL | re.IGNORECASE,
)
_THINK_BLOCK = re.compile(
    r"<think(?:ing)?>.*?</think(?:ing)?>",
    re.DOTALL | re.IGNORECASE,
)
_QWEN25_FUNCTION_CALL = re.compile(
    r"✿FUNCTION✿\s*([A-Za-z0-9_.-]+)\s*✿ARGS✿\s*(\{.*?\})\s*(?:✿|$)",
    re.DOTALL,
)


def _coerce_param_value(raw: str) -> Any:
    """Turn an XML parameter's text into a JSON value when possible."""
    s = raw.strip()
    if not s:
        return ""
    is_num = bool(re.fullmatch(r"-?\d+(\.\d+)?", s))
    if s[0] in "{[\"'" or s in ("true", "false", "null") or is_num:
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
    return s


def _args_to_str(args: Any) -> str:
    """Tool arguments as a JSON string."""
    if isinstance(args, str):
        try:
            json.loads(args)
            return args
        except json.JSONDecodeError:
            return args
    payload = args if args is not None else {}
    return json.dumps(payload, ensure_ascii=False)


def _openai_call(idx: int, name: str | None, args: Any) -> dict | None:
    """Build an OpenAI-style tool call, or None without a name."""
    if not name:
        return None
    out = {
        "id": f"call_{idx}",
        "type": "function",
        "function": {"name": str(name), "arguments": _args_to_str(args)},
    }
    return out


def _parse_json_body(raw: str) -> tuple[str | None, Any] | None:
    """Parse a JSON tool call body into (name, arguments)."""
    s = raw.strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        start = s.find("{")
        end = s.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            obj = json.loads(s[start : end + 1])
        except json.JSONDecodeError:
            return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or (obj.get("function") or {}).get("name")
    args = obj.get("arguments", obj.get("parameters", obj.get("args", {})))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    return (name, args) if name else None


def _parse_xml_function(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse XML function calls into (name, arguments) pairs."""
    found: list[tuple[str, dict[str, Any]]] = []
    for m in _FUNCTION_XML.finditer(body):
        params = {
            p.group(1): _coerce_param_value(p.group(2))
            for p in _XML_PARAMETER.finditer(m.group(2))
        }
        found.append((m.group(1), params))
    if found:
        return found
    m = _FUNCTION_OPEN.search(body.strip())
    if m:
        params = {
            p.group(1): _coerce_param_value(p.group(2))
            for p in _XML_PARAMETER.finditer(m.group(2))
        }
        found.append((m.group(1), params))
    return found


def _bodies_from_text(text: str) -> list[str]:
    """Tool-call bodies found inside a reply's text."""
    bodies = [m.group(1) for m in _TOOL_BLOCK.finditer(text)]
    if bodies:
        return bodies
    m = _TOOL_OPEN.search(text)
    if m:
        head = m.group(1).lstrip()
        if "<function" in m.group(1) or head.startswith("{"):
            return [m.group(1)]
    if "<function" in text or "✿FUNCTION✿" in text:
        return [text]
    return []


def parse_qwen_tool_calls(text: str) -> tuple[str | None, list[dict]]:
    """Parse Qwen XML or JSON tool calls from assistant text."""
    if not text:
        return None, []
    calls: list[dict] = []
    for body in _bodies_from_text(text):
        parsed = _parse_json_body(body)
        if parsed:
            call = _openai_call(len(calls), parsed[0], parsed[1])
            if call:
                calls.append(call)
            continue
        for name, params in _parse_xml_function(body):
            call = _openai_call(len(calls), name, params)
            if call:
                calls.append(call)
        if not calls:
            for m in _QWEN25_FUNCTION_CALL.finditer(body):
                try:
                    args = json.loads(m.group(2))
                except json.JSONDecodeError:
                    args = {"raw": m.group(2)}
                call = _openai_call(len(calls), m.group(1), args)
                if call:
                    calls.append(call)
    content = _TOOL_BLOCK.sub("", text)
    content = _TOOL_OPEN.sub("", content)
    content = _FUNCTION_XML.sub("", content)
    content = _THINK_BLOCK.sub("", content)
    cleaned = content.strip() or None
    if cleaned and not calls and "<function" in text:
        for name, params in _parse_xml_function(text):
            call = _openai_call(len(calls), name, params)
            if call:
                calls.append(call)
        if calls:
            stripped = _THINK_BLOCK.sub("", _FUNCTION_XML.sub("", text)).strip()
            cleaned = stripped or None
    return cleaned, calls


def take_first_tool_call(openai_calls: list[dict]) -> list[dict]:
    """Keep at most the first tool call."""
    if not openai_calls:
        return []
    return openai_calls[:1]


def flatten_tool_calls(openai_calls: list[dict]) -> list[dict]:
    """Convert OpenAI tool_calls to Reply {id, name, arguments} dicts."""
    out: list[dict] = []
    for idx, call in enumerate(openai_calls or []):
        fn = call.get("function") or {}
        name = fn.get("name") or call.get("name")
        if not name:
            continue
        args = fn.get("arguments", call.get("arguments", "")) or ""
        out.append(
            {
                "id": call.get("id", f"call{idx}"),
                "name": name,
                "arguments": args,
            }
        )
    return out


RETRYABLE = frozenset(
    {429, 500, 502, 503, 504, "timeout", "connection", "malformed"}
)
PARSE_RETRY_TEMPERATURES = (0.3, 0.6)
PARSE_REPAIR_CONTENT = (
    "The local serve rejected the previous tool call: its arguments were cut "
    "mid-string and were not valid JSON. Call exactly one tool again; "
    "prefer fewer or shorter arguments."
)


class TransportError(Exception):
    """Typed HTTP or transport failure from an LLM backend."""

    def __init__(self, code: Any, message: str = "") -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.retryable = code in RETRYABLE


@dataclass
class Reply:
    """Normalized LLM completion reply."""

    content: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    cached: bool = False
    reasoning_content: str | None = None


class ScriptedTransport:
    """Deterministic transport playing back Reply or TransportError items."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout: float,
    ) -> Reply:
        """Return next scripted reply or raise scripted exception."""
        self.requests.append(
            {
                "messages": json.loads(json.dumps(messages)),
                "tools": tools,
                "timeout": timeout,
            }
        )
        if not self.script:
            raise AssertionError("scripted transport exhausted")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class RealClock:
    """Wall-clock timer using monotonic time."""

    def now(self) -> float:
        """Monotonic time in seconds."""
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        """Sleep for seconds."""
        time.sleep(seconds)


def load_env_key(name: str = "NVIDIA_API_KEY") -> str:
    """Read an API key from environment or .env without logging."""
    env_val = os.environ.get(name, "").strip()
    if env_val:
        return env_val
    env_file = APS_ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{name}="):
                raw = line.split("=", 1)[1].strip()
                return raw.strip('"').strip("'")
    return ""


def load_env_keys(name: str = "NVIDIA_API_KEY") -> list[str]:
    """Load primary and numbered rotation keys (KEY, KEY_2, KEY_3, ...)."""
    if not name:
        return []
    keys = [load_env_key(name)]
    idx = 2
    while True:
        nxt = load_env_key(f"{name}_{idx}")
        if not nxt:
            break
        keys.append(nxt)
        idx += 1
    out = [k for k in keys if k]
    return list(dict.fromkeys(out))


def request_key(
    provider: str,
    model: str,
    messages: Any,
    tools: Any,
    temperature: float,
    max_tokens: int,
    extra: dict[str, Any] | None = None,
) -> str:
    """Compute canonical sha256 replay-cache key for a chat request."""
    payload: dict[str, Any] = {
        "p": provider,
        "m": model,
        "msgs": messages,
        "tools": tools,
        "t": temperature,
        "mt": max_tokens,
    }
    if extra:
        payload["x"] = extra
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return digest


def _atomic_write_json(path: Path, obj: Any) -> None:
    """Write JSON to path through a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    text = json.dumps(obj)
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _extra_body_for(cfg: Config) -> dict[str, Any]:
    """Provider-specific request fields, such as the thinking switch."""
    preset = LLM_PRESETS.get(cfg.llm, {})
    extra = dict(preset.get("extra_body") or {})
    if cfg.tool_parse == "qwen":
        thinking = {
            "off": False,
            "default": False,
            "low": True,
            "high": True,
        }.get(cfg.reasoning, False)
        extra["enable_thinking"] = thinking
    if "nemotron-3" in cfg.model:
        kwargs = {
            "off": {"enable_thinking": False},
            "low": {"enable_thinking": True, "low_effort": True},
            "high": {"enable_thinking": True},
        }.get(cfg.reasoning)
        if kwargs is not None:
            extra["chat_template_kwargs"] = kwargs
    return extra


class ChatClient:
    """Unified OpenAI-compatible chat transport for local and NIM presets."""

    def __init__(
        self,
        cfg: Config,
        *,
        cache_dir: Path | None = None,
        api_keys: list[str] | None = None,
    ) -> None:
        self.cfg = cfg
        self.base_url = cfg.base_url.rstrip("/")
        self.model = cfg.model
        self.temperature = float(cfg.temperature)
        self.max_tokens = int(cfg.max_tokens)
        self.tool_choice = cfg.tool_choice
        self.tool_parse = cfg.tool_parse
        self.cache_label = cfg.cache_label or cfg.llm
        self.extra = _extra_body_for(cfg)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        if api_keys is not None:
            keys = [k.strip() for k in api_keys if k and k.strip()]
        elif cfg.api_key_env:
            keys = load_env_keys(cfg.api_key_env)
        else:
            keys = ["EMPTY"]
        self.api_keys = keys
        self._key_turn = 0
        self.last_warm_retry_temperature: float | None = None
        self.last_multi_tool_truncate: dict[str, Any] | None = None

    def _single_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout: float,
        temperature: float,
    ) -> Reply:
        """Send one request, reading and filling the replay cache."""
        key = request_key(
            self.cache_label,
            self.model,
            messages,
            tools,
            temperature,
            self.max_tokens,
            self.extra,
        )
        if self.cache_dir:
            cache_file = self.cache_dir / f"{key}.json"
            if cache_file.exists():
                try:
                    doc = json.loads(cache_file.read_text(encoding="utf-8"))
                    return Reply(
                        doc["content"],
                        doc["tool_calls"],
                        doc["usage"],
                        cached=True,
                        reasoning_content=doc.get("reasoning_content"),
                    )
                except (ValueError, KeyError):
                    pass
        if not self.api_keys:
            raise TransportError(401, f"{self.cfg.api_key_env} is empty")
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
            **self.extra,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = self.tool_choice
        n_keys = len(self.api_keys)
        first = self._key_turn % n_keys
        self._key_turn += 1
        resp = None
        try:
            for attempt in range(n_keys):
                key_now = self.api_keys[(first + attempt) % n_keys]
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    json=body,
                    timeout=max(timeout, 1.0),
                    headers={"Authorization": f"Bearer {key_now}"},
                )
                if resp.status_code != 429:
                    break
        except requests.Timeout as exc:
            raise TransportError("timeout", str(exc)) from exc
        except requests.RequestException as exc:
            raise TransportError("connection", str(exc)) from exc
        assert resp is not None
        if resp.status_code != 200:
            raise TransportError(resp.status_code, resp.text[:200])
        try:
            payload = resp.json()
            msg = payload["choices"][0]["message"]
            calls = [
                {
                    "id": c.get("id", f"call{i}"),
                    "name": c["function"]["name"],
                    "arguments": c["function"].get("arguments", ""),
                }
                for i, c in enumerate(msg.get("tool_calls") or [])
            ]
            reply = Reply(
                msg.get("content"),
                calls,
                payload.get("usage", {}),
                reasoning_content=msg.get("reasoning_content"),
            )
        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
        ) as exc:
            raise TransportError(
                "malformed", f"{type(exc).__name__}: {str(exc)[:120]}"
            ) from exc
        if self.cache_dir:
            _atomic_write_json(
                self.cache_dir / f"{key}.json",
                {
                    "content": reply.content,
                    "tool_calls": calls,
                    "usage": reply.usage,
                    "reasoning_content": reply.reasoning_content,
                },
            )
        return reply

    @staticmethod
    def _is_tool_parse_error(exc: TransportError) -> bool:
        """True when the server failed to parse the model's tool call."""
        return exc.code == 500 and "Failed to parse tool call" in str(exc)

    @staticmethod
    def _soft_repair(exc: TransportError) -> Reply:
        """Message asking the model to resend a well-formed tool call."""
        detail = str(exc)
        snippet = detail[:300]
        content = PARSE_REPAIR_CONTENT
        low = detail.lower()
        if "last read" in low or "missing closing quote" in low:
            content = f"{content} Server detail: {snippet}"
        return Reply(content=content, tool_calls=[], usage={})

    def _chat_with_parse_retry(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout: float,
    ) -> Reply:
        """Send a request, retrying tool-call parse errors."""
        self.last_warm_retry_temperature = None
        try:
            return self._single_chat(messages, tools, timeout, self.temperature)
        except TransportError as exc:
            if not self._is_tool_parse_error(exc):
                raise
            last = exc
        for temp in PARSE_RETRY_TEMPERATURES:
            self.last_warm_retry_temperature = temp
            try:
                return self._single_chat(messages, tools, timeout, temp)
            except TransportError as exc:
                if not self._is_tool_parse_error(exc):
                    raise
                last = exc
        return self._soft_repair(last)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout: float,
    ) -> Reply:
        """Send chat completion and normalize tool calls."""
        self.last_multi_tool_truncate = None
        if self.tool_parse != "qwen":
            return self._single_chat(messages, tools, timeout, self.temperature)
        reply = self._chat_with_parse_retry(messages, tools, timeout)
        if reply.tool_calls:
            if len(reply.tool_calls) > 1:
                self.last_multi_tool_truncate = {
                    "n": len(reply.tool_calls),
                    "kept": reply.tool_calls[0]["name"],
                    "dropped": [c["name"] for c in reply.tool_calls[1:6]],
                }
                return Reply(
                    reply.content,
                    reply.tool_calls[:1],
                    reply.usage,
                    cached=reply.cached,
                    reasoning_content=reply.reasoning_content,
                )
            return reply
        blob = reply.content or ""
        markers = ("<tool_call>", "<function", "✿FUNCTION✿")
        if not any(m in blob for m in markers):
            return reply
        content, openai_calls = parse_qwen_tool_calls(blob)
        flat = flatten_tool_calls(take_first_tool_call(openai_calls))
        if not flat:
            return reply
        return Reply(
            content,
            flat,
            reply.usage,
            cached=reply.cached,
            reasoning_content=reply.reasoning_content,
        )
