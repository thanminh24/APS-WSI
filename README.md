# Retrieved Patients as Evidence: An Agentic Framework for Case-Based Differential Support in Whole-Slide Pathology

![APS-WSI overview](assets/overview.png)

APS-WSI is the evaluation code and demo for retrieving a five-case differential for a query whole slide image, with frozen encoders and language models (no training code).

## Repository layout

```text
aps-wsi/
├── .env.example        template for NVIDIA_API_KEY
├── pyproject.toml      package metadata and optional extras (api, prism2)
├── requirements.txt   libraries for the pipeline and the demo backend
├── requirements-prism2.txt  libraries to load PRISM2 (Expert Opinion)
├── aps/
│   ├── cli.py          CLI entry points (check, run, pipeline, score, explain, ...)
│   ├── config.py       dataset views, LLM presets, Config dataclass and hashing
│   ├── retrieval/      bank loader, knowledge base, neighbourhood stats, fusion
│   ├── agent/          start card, prompt renderer, agent loop, transport,
│   │   ├── tools/      search, vet, expert_opinion, rag, experience, finish
│   │   ├── layout.py   deterministic five-case Layout Engine
│   │   ├── runner.py   single-case and multi-worker view execution
│   │   └── prism2_server.py  local PRISM2 HTTP decoder server
│   ├── post/           clinical explanation and statement verification
│   ├── scoring/        metrics, paired tests, markdown reports, Filter Gate
│   └── prompts/        agent, explanation, and grader prompt templates
├── api/                FastAPI demo backend (SSE streaming, uploads, history)
└── web/                React + Vite + TypeScript demo frontend
```

## Requirements

- Linux or macOS, Python 3.11 or newer.
- An OpenAI-compatible LLM endpoint: NVIDIA NIM, or a local Qwen model served
  by llama.cpp or vLLM (see [Configs](#configs)).
- Optional, for the `expert_opinion` tool: an NVIDIA GPU with about 8 GB of
  VRAM and access to the gated [`paige-ai/Prism2`](https://huggingface.co/paige-ai/Prism2) weights.
- Optional, for the demo: Node.js 18 or newer with `npm`.

## Installation

With conda:

```bash
# download this repository and unpack it as APS-WSI, then:
cd APS-WSI
conda create -n aps python=3.11 -y
conda activate aps
pip install -r requirements.txt            # pipeline and demo backend
pip install -r requirements-prism2.txt     # optional: load PRISM2
```

With uv:

```bash
# download this repository and unpack it as APS-WSI, then:
cd APS-WSI
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -r requirements-prism2.txt  # optional
```

Run the commands below from the repository folder. Copy `.env.example` to
`.env` and set `NVIDIA_API_KEY` if you use NVIDIA NIM.

## Dataset

The data is on the Hugging Face Hub at
[`johnseenun/aps-wsi-data`](https://huggingface.co/datasets/johnseenun/aps-wsi-data)
(folder `v4.4/`): the four benchmark views `bracs`, `ebr-coarse30`, `ai4skin`
and `ubc-ocean`, each with precomputed TITAN, PRISM and PRISM2 slide embeddings
and PRISM2 slide latents, plus the knowledge base in `v4.4/knowledge/`. No WSI
has to be downloaded or encoded. Slide thumbnails for the demo are in
[`johnseenun/thesis-thumbs`](https://huggingface.co/datasets/johnseenun/thesis-thumbs);
the demo loads them from the Hub by itself.

Download everything (5.1 GiB):

```bash
pip install -U "huggingface_hub[cli]"
hf download johnseenun/aps-wsi-data --repo-type dataset \
  --include "v4.4/*" --local-dir data-release
export APS_DATA_ROOT="$PWD/data-release/v4.4"
```

Download the knowledge base and one view only (for example BRACS):

```bash
hf download johnseenun/aps-wsi-data --repo-type dataset \
  --include "v4.4/knowledge/*" "v4.4/bracs/*" --local-dir data-release
```

Without PRISM2 you can skip the latents with `--exclude "v4.4/*/latents/*"`
(166.5 MiB for all four views). Checksums are in `v4.4/SHA256.json`.

## Get Started

### Configs

**Data.** Every command reads `APS_DATA_ROOT` (or `--root`); the knowledge base
is `$APS_DATA_ROOT/knowledge` unless `APS_KNOWLEDGE_DIR` or `--knowledge-dir`
says otherwise. Check the installation with:

```bash
python -m aps check
```

**Language model.** The agent, the explanation writer and the claim grader use
the same model. Choose a preset with `--llm`, or point at any
OpenAI-compatible endpoint with `--base-url`, `--model` and `--api-key-env`.

| Preset | Endpoint | Model | Key |
|---|---|---|---|
| `--llm nim` | `https://integrate.api.nvidia.com/v1` | `nvidia/nemotron-3-ultra-550b-a55b` | `NVIDIA_API_KEY` |
| `--llm local` | `http://127.0.0.1:8000/v1` | `Qwen/Qwen3.8-27B` | none |

The reported runs used Qwen3.8-27B (Q8_0 GGUF) on llama.cpp with tool calling
through the Jinja template, reasoning off and 8 slots of 16,384 tokens:

```bash
llama-server -m /path/to/Qwen3.8-27B-Q8_0.gguf \
  --host 127.0.0.1 --port 8000 -ngl 99 -c 131072 --parallel 8 -fa on \
  --jinja --reasoning off --reasoning-budget 0
```

A vLLM server works the same way: pass its address with `--base-url` and its
model name with `--model`. Set `--workers` to the number of server slots.

**PRISM2 (Expert Opinion).** We do not redistribute the PRISM2 weights.
Request access to [`paige-ai/Prism2`](https://huggingface.co/paige-ai/Prism2),
log in with `hf auth login`, then start the local server:

```bash
python -m aps serve-prism2 --port 8001     # or --model-dir /path/to/Prism2
```

The server keeps at most `PRISM2_GPU_MEM` (default `6500MiB`) on the GPU and
offloads the rest to CPU memory. Pass `--morphology-url http://127.0.0.1:8001`
to `run` or `pipeline`. If the server is not given, does not answer, or the
view has no latents, the run prints

```text
Expert Opinion disabled: PRISM2 server not available; continuing without it.
```

and goes on with `expert_opinion` switched off; the run summary records this.

### Running

A quick test on one query with NVIDIA NIM, and a dry run with no LLM call:

```bash
python -m aps run --dataset bracs --run-dir out/smoke --llm nim --limit 1
python -m aps run --dataset bracs --run-dir out/dry --dry-run --limit 1
```

`aps score` counts every query of the view, so score only complete runs.

**Reproducing the main table.** Each view was run in five batches. The batch
lists are in `$APS_DATA_ROOT/<view>/batches/b1.txt` to `b5.txt`. Batch 1
starts with an empty Experience memory; after each batch its cases are
confirmed against the query labels and added to the memory that the next batch
reads. The script below runs one view end to end with a local Qwen server and
PRISM2:

```bash
VIEW=bracs          # bracs | ebr-coarse30 | ai4skin | ubc-ocean
OUT=out/$VIEW
LLM="--llm local --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3.8-27B"
MORPH="--morphology-url http://127.0.0.1:8001"
B=$APS_DATA_ROOT/$VIEW/batches

python -m aps run --dataset $VIEW --run-dir $OUT/b1 --query-ids $B/b1.txt \
  $LLM $MORPH --workers 8
python -m aps memory --dataset $VIEW --run-dir $OUT/b1 --step 1 \
  --out $OUT/mem/after-b1.json
for i in 2 3 4 5; do
  p=$((i-1))
  python -m aps run --dataset $VIEW --run-dir $OUT/b$i --query-ids $B/b$i.txt \
    $LLM $MORPH --workers 8 --experience-memory $OUT/mem/after-b$p.json
  python -m aps memory --dataset $VIEW --run-dir $OUT/b$i --step $i \
    --memory-in $OUT/mem/after-b$p.json --out $OUT/mem/after-b$i.json
done

python -m aps merge --shards $OUT/b1 $OUT/b2 $OUT/b3 $OUT/b4 $OUT/b5 \
  --out $OUT/merged
python -m aps score --dataset $VIEW --run-dir $OUT/merged --out $OUT/score
python -m aps explain --dataset $VIEW --run-dir $OUT/merged $LLM
```

`aps score` writes the agent's metrics next to the four baselines (TITAN,
PRISM, PRISM2 and Reciprocal Rank Fusion), with sign tests against the TITAN
start list and bootstrap confidence intervals. The baselines need no LLM and
reproduce the table exactly; agent reruns can differ slightly because LLM
generation is not fully deterministic. A run folder can be resumed: rerun the
same command and finished queries are skipped.

**Ablations (BRACS).** Each arm uses the same batch protocol with its own
Experience memory: add the arm's flags from Running Options to every
`aps run` call of the script. `--layout-only` needs no LLM, no batches and no
memory:

```bash
python -m aps run --dataset bracs --run-dir out/no-agent --layout-only
python -m aps score --dataset bracs --run-dir out/no-agent --out out/no-agent/score
```

### Running Options

| Option | Meaning |
|---|---|
| `--dataset` | `bracs`, `ebr-coarse30`, `ai4skin` or `ubc-ocean` |
| `--run-dir` | output folder (results, traces, resumable state) |
| `--llm`, `--base-url`, `--model`, `--api-key-env` | language model endpoint |
| `--morphology-url` | PRISM2 server for `expert_opinion` |
| `--query-ids FILE` | run only the query ids in FILE (one per line) |
| `--limit N`, `--offset M` | run a slice of the queries |
| `--workers N` | parallel queries |
| `--experience-memory FILE` | Experience memory from earlier batches |
| `--dry-run` | build the first start card and prompt, no LLM call |
| `--base-only` | write the TITAN top-5 list, no agent |
| `--layout-only` | write the Layout Engine list, no agent |
| `--disable-tools a,b` | switch tools off (`search`, `vet`, `expert_opinion`, `rag`, `experience`) |
| `--no-layout` | Layout Engine off: TITAN start list, `finish` takes five case ids |
| `--retrievers titan` | keep only the listed encoders (TITAN must stay) |
| `--card-strip-computed` | start card without computed fields (fusion, trust, neighbourhood statistics) |
| `--card-bare` | start card with the raw TITAN rows only |
| `--card-bank-fields` | add each listed case's raw catalog fields to the start card |

## Demo

Build the React frontend and start the FastAPI server:

```bash
cd web && npm install && npm run build && cd ..
export APS_DATA_ROOT="$PWD/data-release/v4.4"
uvicorn api.app:app --port 8000
```

Open `http://127.0.0.1:8000/` in a browser. See [`api/README.md`](api/README.md)
and [`web/README.md`](web/README.md) for backend endpoints and frontend
development options.

- **Live mode** requires an LLM endpoint (`NVIDIA_API_KEY` in `.env` or the
  environment) and optionally a running PRISM2 server (`python -m aps
  serve-prism2 --port 8001`). When PRISM2 is unavailable, the demo displays a
  notice in Live mode and continues with Expert Opinion disabled. Uploading a
  `.pt` embedding file always runs in Live mode.
- **Replay mode** is optional and requires recorded runs in `APS_RUNS_DIR`
  (organized as `main/views/<dataset>/F-b*/<dataset>/merged/`). Without
  recorded runs, Replay shows a notice that no recorded runs are available, and
  Live mode remains available.

*Disclaimer: APS-WSI is a research prototype for decision-support exploration.
It does not provide a clinical diagnosis and has not been validated for
clinical use.*

## Acknowledgement

- [TITAN](https://huggingface.co/MahmoodLab/TITAN), [PRISM](https://huggingface.co/paige-ai/Prism)
  and [PRISM2](https://huggingface.co/paige-ai/Prism2) for the slide encoders.
- [Qwen](https://github.com/QwenLM) for the language model.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) for local inference and
  NVIDIA NIM for hosted inference.
- The providers of the BRACS, EBRAINS Digital Tumor Atlas, AI4SKIN and
  UBC-OCEAN datasets.
