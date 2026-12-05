from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from api.runs import RunSettings, RunStore
from api.upload import UploadError, parse_pt_upload
from aps.config import (
    DATASET_VIEWS,
    resolve_data_root,
    resolve_knowledge_dir,
)

APS_ROOT = Path(__file__).resolve().parents[1]
REPLAY_STEP_SECONDS = 0.4
MAX_UPLOAD_BYTES = 4 * 1024 * 1024
PLACEHOLDER_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="240" '
    'viewBox="0 0 320 240">'
    '<rect width="320" height="240" fill="#e4e7ec"/>'
    '<text x="50%" y="50%" dominant-baseline="middle" text-anchor="middle" '
    'fill="#667085" font-family="sans-serif" font-size="14">No preview</text>'
    "</svg>"
)


def _default_settings() -> RunSettings:
    """Demo settings from the environment and repository layout."""
    data_root = resolve_data_root()
    k_dir = resolve_knowledge_dir(data_root)
    runs_env = os.environ.get("APS_RUNS_DIR", "").strip()
    runs_dir = Path(runs_env).resolve() if runs_env else (APS_ROOT / "runs")
    hist_env = os.environ.get("APS_HISTORY_DIR", "").strip()
    hist_dir = (
        Path(hist_env).resolve() if hist_env else (APS_ROOT / "demo_history")
    )
    prism2_url = (
        os.environ.get("APS_PRISM2_URL", "http://127.0.0.1:8001").strip()
        or "http://127.0.0.1:8001"
    )
    return RunSettings(
        data_root=data_root,
        knowledge_dir=k_dir,
        runs_dir=runs_dir,
        history_dir=hist_dir,
        prism2_url=prism2_url,
        replay_step_seconds=REPLAY_STEP_SECONDS,
    )


def _sse_line(event: str, data: dict[str, Any]) -> str:
    """Format one server-sent event."""
    if event == "ping":
        return ": ping\n\n"
    payload = json.dumps(data, sort_keys=True)
    line = f"event: {event}\ndata: {payload}\n\n"
    return line


def create_app(settings: RunSettings | None = None) -> FastAPI:
    """Create the FastAPI application for the APS-WSI demo."""
    app = FastAPI(title="APS-WSI Demo API")
    cfg = settings or _default_settings()
    store = RunStore(cfg)
    app.state.store = store

    @app.get("/api/views")
    def get_views() -> dict[str, Any]:
        return {
            "views": store.list_views(),
            "expert_opinion_available": store.prism2_available(),
        }

    @app.get("/api/views/{dataset}/queries")
    def get_queries(dataset: str) -> dict[str, Any]:
        try:
            groups = store.query_groups(dataset)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "dataset": dataset,
            "queries": groups["tool_using"] + groups["quick"],
            "groups": groups,
        }

    @app.post("/api/runs")
    async def start_run(request: Request) -> dict[str, str]:
        ctype = request.headers.get("content-type", "")
        if "multipart/form-data" in ctype:
            form = await request.form()
            dataset = str(form.get("dataset") or "bracs")
            file_obj = form.get("file")
            if file_obj is None or not hasattr(file_obj, "read"):
                raise HTTPException(
                    status_code=400, detail="embedding .pt file is required"
                )
            raw = await file_obj.read(MAX_UPLOAD_BYTES + 1)
            if len(raw) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413, detail="embedding file is too large"
                )
            fname = getattr(file_obj, "filename", "") or "upload.pt"
            try:
                uploaded = parse_pt_upload(raw, fname)
            except UploadError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            try:
                run_id = store.create_job(
                    dataset=dataset,
                    query_id="",
                    mode="live",
                    upload=uploaded,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {"run_id": run_id}
        body = await request.json()
        dataset = str(body.get("dataset") or "bracs")
        query_id = str(body.get("query_id") or "").strip()
        mode = str(body.get("mode") or "replay")
        if not query_id:
            raise HTTPException(status_code=400, detail="query_id is required")
        try:
            run_id = store.create_job(
                dataset=dataset,
                query_id=query_id,
                mode=mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"run_id": run_id}

    @app.get("/api/runs/{run_id}/events")
    def stream_run(run_id: str) -> StreamingResponse:
        job = store.take_pending(run_id)
        if job is None:
            saved = store.get_run(run_id)
            if saved is None:
                raise HTTPException(status_code=404, detail="run not found")

            def _replay_saved():
                yield _sse_line("result", saved)
                yield _sse_line("done", {"run_id": run_id})

            return StreamingResponse(
                _replay_saved(), media_type="text/event-stream"
            )

        def _generate():
            for ev, data in store.stream_job(job):
                yield _sse_line(ev, data)

        return StreamingResponse(_generate(), media_type="text/event-stream")

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        doc = store.get_run(run_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="run not found")
        return doc

    @app.get("/api/history")
    def get_history() -> dict[str, Any]:
        return {"runs": store.list_history()}

    @app.get("/api/thumbs/{dataset}/{slide_id}")
    def get_thumb(dataset: str, slide_id: str) -> Response:
        if dataset not in DATASET_VIEWS:
            raise HTTPException(status_code=404, detail="unknown dataset")
        safe_id = Path(slide_id).name
        thumb = cfg.data_root / dataset / "thumbs" / f"{safe_id}.png"
        if thumb.is_file():
            return FileResponse(thumb, media_type="image/png")
        return Response(
            content=PLACEHOLDER_SVG,
            media_type="image/svg+xml",
        )

    dist_dir = APS_ROOT / "web" / "dist"
    if dist_dir.is_dir():
        app.mount(
            "/",
            _FreshPage(directory=str(dist_dir), html=True),
            name="web",
        )
    return app


class _FreshPage(StaticFiles):
    """Static web build whose page is revalidated on every load, so a new
    build shows without a hard refresh.
    """

    async def get_response(self, path: str, scope: Any) -> Response:
        """Serve a file; mark everything but hashed assets as no-cache."""
        resp = await super().get_response(path, scope)
        if not path.startswith("assets/"):
            resp.headers["Cache-Control"] = "no-cache"
        return resp


app = create_app() if os.environ.get("APS_DATA_ROOT") else None
