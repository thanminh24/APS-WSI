from __future__ import annotations

import argparse
import base64
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.machinery
import importlib.metadata
import io
import json
import os
from pathlib import Path
import sys
from threading import Lock
import time
import types
from typing import Any

MODEL_REPO = "paige-ai/Prism2"
MODEL_ID = MODEL_REPO


def _stub_flash_attn() -> None:
    """Install a stub flash_attn so PRISM2 loads without it."""
    if (
        "flash_attn" not in sys.modules
        or getattr(sys.modules["flash_attn"], "__spec__", None) is None
    ):

        def flash_attn_varlen_func(*_a: Any, **_k: Any) -> None:
            raise RuntimeError("flash_attn stub: use stored latents")

        mod = types.ModuleType("flash_attn")
        mod.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)
        mod.__version__ = "0.0.0"
        mod.flash_attn_varlen_func = flash_attn_varlen_func
        sys.modules["flash_attn"] = mod

    orig_version = importlib.metadata.version

    def _version(name: str) -> str:
        if name == "flash_attn":
            return "0.0.0"
        return orig_version(name)

    importlib.metadata.version = _version


def _patch_phi3_mask() -> None:
    """Add the Phi-3 attention mask helper newer transformers removed."""
    import torch
    import transformers.models.phi3.modeling_phi3 as phi3_mod

    helper_name = "_prepare_4d_causal_attention_mask_with_cache_position"
    if hasattr(phi3_mod.Phi3Model, helper_name):
        return

    @staticmethod
    def _prep(
        attention_mask: Any,
        sequence_length: int,
        target_length: int,
        dtype: Any,
        cache_position: Any,
        batch_size: int,
        **_kwargs: Any,
    ) -> Any:
        if attention_mask is not None and attention_mask.dim() == 4:
            return attention_mask
        min_val = torch.finfo(dtype).min
        mask = torch.full(
            (sequence_length, target_length),
            fill_value=min_val,
            dtype=dtype,
            device=cache_position.device,
        )
        if sequence_length != 1:
            mask = torch.triu(mask, diagonal=1)
        mask *= torch.arange(
            target_length, device=cache_position.device
        ) > cache_position.reshape(-1, 1)
        mask = mask[None, None, :, :].expand(batch_size, 1, -1, -1)
        if attention_mask is not None:
            mask = mask.clone()
            mask_len = attention_mask.shape[-1]
            pad = mask[:, :, :, :mask_len] + attention_mask[:, None, None, :]
            mask[:, :, :, :mask_len] = mask[:, :, :, :mask_len].masked_fill(
                pad == 0, min_val
            )
        return mask

    setattr(phi3_mod.Phi3Model, helper_name, _prep)


def _model_dir(model_dir: Path | str | None) -> str:
    """Local PRISM2 snapshot dir, downloaded from the Hub when not given."""
    raw_dir = model_dir or os.environ.get("PRISM2_MODEL_DIR", "").strip()
    if raw_dir:
        return str(raw_dir)
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(MODEL_REPO)
    except Exception as exc:
        msg = (
            f"Could not download {MODEL_REPO} from Hugging Face ({exc}). "
            f"Request access at https://huggingface.co/{MODEL_REPO} and run "
            "`hf auth login`, or set PRISM2_MODEL_DIR to a local copy."
        )
        raise SystemExit(msg) from exc
    return str(snapshot)


class Decoder:
    """PRISM2 Phi-3 text decoder loaded with GPU memory cap and CPU offload."""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        from accelerate import (
            dispatch_model,
            infer_auto_device_map,
            init_empty_weights,
        )
        from safetensors.torch import load_file
        import torch
        from transformers import AutoConfig, AutoModel, AutoProcessor

        _stub_flash_attn()
        local_dir = _model_dir(model_dir)
        config = AutoConfig.from_pretrained(local_dir, trust_remote_code=True)
        processor = AutoProcessor.from_pretrained(
            local_dir, trust_remote_code=True
        )
        with init_empty_weights():
            model = AutoModel.from_config(
                config,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
            )
        files = sorted(Path(local_dir).glob("*.safetensors"))
        state: dict[str, Any] = {}
        for sf in files:
            state.update(load_file(str(sf), device="cpu"))
        model.load_state_dict(state, assign=True, strict=False)
        del state
        cap = os.environ.get("PRISM2_GPU_MEM", "6500MiB").strip() or "6500MiB"
        cpu_mem = os.environ.get("PRISM2_CPU_MEM", "48GiB").strip() or "48GiB"
        zero_caps = {"0", "0mib", "0mb", "0gib", "0gb", "none", "cpu"}
        if cap.lower().replace(" ", "") in zero_caps:
            model.to(device="cpu", dtype=torch.bfloat16)
        else:
            max_mem = {0: cap, "cpu": cpu_mem}
            dev_map = infer_auto_device_map(
                model,
                max_memory=max_mem,
                no_split_module_classes=["Phi3DecoderLayer"],
            )
            model = dispatch_model(model, device_map=dev_map)
        model.eval()
        _patch_phi3_mask()
        self.model = model
        self.processor = processor
        self.config = config

    def _primary_device(self) -> Any:
        """Device of the model's first parameter."""
        import torch

        for param in self.model.parameters():
            return param.device
        return torch.device("cpu")

    def answer(
        self,
        latents: Any,
        question: str,
        max_new_tokens: int = 160,
    ) -> str:
        """Decode a text answer from stored PRISM2 slide latents."""
        import torch

        dev = self._primary_device()
        lat = latents
        if lat.dim() == 2:
            lat = lat.unsqueeze(0)
        lat = lat.to(device=dev, dtype=torch.bfloat16)
        stop_id = self.model._token_id("<|end|>")
        tok = type(self.processor)(
            tokenizer=self.model.tokenizer,
            num_img_tokens=self.config.num_img_tokens,
        )
        batch = tok.tokenize(
            [[{"role": "user", "content": f"<|image_1|>{question}"}]],
            generation=True,
        )
        input_ids = batch["input_ids"].to(dev)
        if dev.type == "cuda":
            amp: Any = torch.autocast("cuda", dtype=torch.bfloat16)
        elif hasattr(torch, "autocast"):
            amp = torch.autocast("cpu", dtype=torch.bfloat16)
        else:
            amp = nullcontext()
        with torch.inference_mode(), amp:
            emb = self.model._project(lat)
            gen = self.model.text_decoder.generate(
                input_ids,
                emb,
                eos_token_id=stop_id,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
            )
        decoded = self.model.tokenizer.batch_decode(
            gen, skip_special_tokens=True
        )[0]
        return decoded.strip()


def _decode_latents_b64(b64: str) -> Any:
    """Decode base64 .pt bytes into a batched latents tensor."""
    import torch

    raw = base64.b64decode(b64)
    obj = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    lat = obj["latents"] if isinstance(obj, dict) and "latents" in obj else obj
    if lat.dim() == 2:
        lat = lat.unsqueeze(0)
    return lat


def make_handler(decoder: Any, gen_lock: Lock | None = None) -> type:
    """Create an HTTP request handler bound to decoder."""
    lock = gen_lock or Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self) -> None:
            if self.path in ("/health", "/v1/health"):
                self._send(200, {"status": "ok", "model": MODEL_ID})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/morphology":
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except ValueError as exc:
                self._send(400, {"error": f"invalid json: {exc}"})
                return
            question = str(req.get("question") or "").strip()
            if not question:
                self._send(400, {"error": "question is required"})
                return
            b64 = str(req.get("latents_b64") or "")
            if not b64:
                self._send(400, {"error": "latents_b64 is required"})
                return
            max_tok = int(req.get("max_new_tokens") or 160)
            try:
                latents = _decode_latents_b64(b64)
                with lock:
                    t0 = time.time()
                    text = decoder.answer(latents, question, max_tok)
                    took = round(time.time() - t0, 2)
                self._send(
                    200,
                    {"status": "OK", "answer": text, "seconds": took},
                )
            except Exception as exc:
                self._send(500, {"status": "ERROR", "error": str(exc)})

    return Handler


def serve(
    host: str = "127.0.0.1",
    port: int = 8001,
    model_dir: Path | str | None = None,
) -> None:
    """Start the PRISM2 morphology HTTP server."""
    decoder = Decoder(model_dir=model_dir)
    handler = make_handler(decoder)
    server = ThreadingHTTPServer((host, port), handler)
    print(f"PRISM2 serving on http://{host}:{port}", flush=True)
    server.serve_forever()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for serve-prism2."""
    parser = argparse.ArgumentParser(prog="aps serve-prism2")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--model-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    serve(host=args.host, port=args.port, model_dir=args.model_dir)
    return 0
