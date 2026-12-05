# APS-WSI Demo API

FastAPI backend for the APS-WSI demo. It serves Live runs through the configured
LLM endpoint and optional local PRISM2 server, optional Replay runs from
recorded results, a server-sent event stream of pipeline progress, a JSON run
history, and slide thumbnails. When `web/dist` exists, it also serves the web
app on `/`.

## Environment

| Variable | Meaning |
|---|---|
| `APS_DATA_ROOT` | Data release root (required; the app is created only when set) |
| `APS_KNOWLEDGE_DIR` | Knowledge folder, default `<data-root>/knowledge` |
| `APS_RUNS_DIR` | Recorded results directory for Replay mode (optional; default `runs/`) |
| `APS_HISTORY_DIR` | One JSON file per saved run plus explanation cache, default `demo_history/` |
| `APS_PRISM2_URL` | Local PRISM2 server URL, default `http://127.0.0.1:8001` |
| `NVIDIA_API_KEY` | NVIDIA NIM API key, read from the environment or `.env` |

## Endpoints

| Method and path | Purpose |
|---|---|
| `GET /api/views` | Benchmark views with query counts, recorded-run status, and Expert Opinion availability |
| `GET /api/views/{dataset}/queries` | Query slide ids (`groups.tool_using` and `groups.quick`) |
| `POST /api/runs` | Start a run from JSON `{dataset, query_id, mode}` or a multipart `.pt` upload; returns `run_id` |
| `GET /api/runs/{run_id}/events` | Server-sent event stream (`stage`, `step`, `result`, `done`, or `error`) |
| `GET /api/runs/{run_id}` | Retrieve one saved run |
| `GET /api/history` | List saved runs, newest first |
| `GET /api/thumbs/{dataset}/{slide_id}` | `<data-root>/<dataset>/thumbs/<slide>.png` or a neutral SVG placeholder |

A run starts when its event stream is first opened and executes once; later
opens return the saved result. Keep-alive comment lines prevent timeouts during
long agent turns.

- **Live** runs the agent, explanation, and verification through the configured
  LLM endpoint. When the PRISM2 server is not reachable or the view has no
  stored latents, `expert_opinion` is disabled automatically and the run
  continues without it.
- **Replay** plays back a recorded ranked list and tool trace when recorded runs
  are present in `APS_RUNS_DIR`. Without recorded runs, Replay reports that no
  recorded runs are available and Live mode remains usable.
- **Upload** accepts a `.pt` dictionary of at most 4 MB containing `titan`
  (768), `prism` (1280), and `prism2` (2560) float32 vectors, `latents`
  (`1 x 256 x 2560`, bfloat16), `n_tiles`, and `max_tiles`. Uploads always run
  in Live mode as `upload-<run_id>` outside the bank.

## Run

```bash
python -m aps serve-prism2 --port 8001 &   # optional, requires GPU and paige-ai/Prism2 access
APS_DATA_ROOT=/path/to/data-release/v4.4 uvicorn api.app:app --port 8000
```

Open `http://127.0.0.1:8000/` after running `npm install && npm run build` in
`web/`. This software is a research prototype and is not for clinical use.
