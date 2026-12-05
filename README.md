# APS-WSI: Agentic Patient Similarity Retrieval for Whole Slide Images

![APS-WSI overview](assets/overview.png)

APS-WSI retrieves a five-case differential for a label-blind query whole slide
image (WSI) from a bank of confirmed slides. TITAN builds the first list,
which is fused with PRISM and PRISM2. A tool-calling language-model agent
(`search`, `vet`, `expert_opinion`, `rag`, `experience`, `finish`) checks the
evidence and ranks candidate labels. The Layout Engine turns that ranking into
five cases, and an explanation step writes a short account that is checked
claim by claim. All encoders and language models are frozen: this repository
contains no training code, only the evaluation pipeline (`aps`, run as
`python -m aps <command>`), a FastAPI backend (`api/`) and a React demo
(`web/`).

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
git clone https://github.com/thanminh24/APS-WSI.git
cd APS-WSI
conda create -n aps python=3.11 -y
conda activate aps
pip install -e ".[api]"          # pipeline and demo backend
pip install -e ".[prism2]"       # optional: local PRISM2 server
```

With uv:

```bash
git clone https://github.com/thanminh24/APS-WSI.git
cd APS-WSI
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e ".[api]"
uv pip install -e ".[prism2]"    # optional
```

Copy `.env.example` to `.env` and set `NVIDIA_API_KEY` if you use NVIDIA NIM.

## Dataset

The data is on the Hugging Face Hub at
[`thanminh01/thesis-data`](https://huggingface.co/datasets/thanminh01/thesis-data),
in one `v4.4/` folder with four benchmark views: `bracs` (BRACS, fine labels),
`ebr-coarse30` (EBRAINS), `ai4skin` and `ubc-ocean`. Slide embeddings (TITAN,
PRISM, PRISM2) and PRISM2 slide latents are precomputed, so no WSI has to be
downloaded, tiled or encoded.

| Component | Slides (Bank / Query) | Non-latent size | Latents size | Total size |
|---|---:|---:|---:|---:|
| `v4.4/knowledge/` | — | 0.9 MiB | — | 0.9 MiB |
| `v4.4/bracs/` | 547 (109 / 438) | 22.4 MiB | 684.6 MiB | 707.0 MiB (0.69 GiB) |
| `v4.4/ebr-coarse30/` | 2,319 (464 / 1,855) | 95.5 MiB | 2,903.2 MiB | 2,998.7 MiB (2.93 GiB) |
| `v4.4/ai4skin/` | 625 (124 / 501) | 25.6 MiB | 782.0 MiB | 807.6 MiB (0.79 GiB) |
| `v4.4/ubc-ocean/` | 538 (107 / 431) | 21.8 MiB | 673.1 MiB | 694.9 MiB (0.68 GiB) |
| **All four views + knowledge** | **4,029** | **166.5 MiB** | **5,043.0 MiB** | **5.09 GiB** |

Download everything (5.1 GiB):

```bash
pip install -U "huggingface_hub[cli]"
hf download thanminh01/thesis-data --repo-type dataset \
  --include "v4.4/*" --local-dir data-release
export APS_DATA_ROOT="$PWD/data-release/v4.4"
```

Download the knowledge base and one view only (for example BRACS):

```bash
hf download thanminh01/thesis-data --repo-type dataset \
  --include "v4.4/knowledge/*" "v4.4/bracs/*" --local-dir data-release
```

Without PRISM2 you can skip the latents with `--exclude "v4.4/*/latents/*"`
(166.5 MiB for all four views). Checksums are in `v4.4/SHA256.json`.

### Data layout

Each view folder (`$APS_DATA_ROOT/<view>/`) contains:

- `runtime/catalog.sqlite` — slide metadata and precomputed TITAN (768-d),
  PRISM (1280-d), and PRISM2 (2560-d) slide embeddings. Query rows are
  label-blind.
- `runtime/manifest.json` — runtime view metadata.
- `bank.sqlite` — bank slide records and the primary/secondary `label_family`
  tables used by retrieval and scoring.
- `manifest.json` — full view manifest, split counts, and relative latent paths.
- `slides.csv` — slide inventory for the view.
- `batches/b1.txt` … `b5.txt` — the query ids of the five batches used in the
  reported runs (see Batches and the Experience memory).
- `latents/<slide_id>.pt` — precomputed PRISM2 slide latents (`1 x 256 x 2560`,
  bfloat16) used by the PRISM2 server for `expert_opinion`.
- `scorer/query.sqlite` and `scorer/query_labels.csv` — ground-truth query
  labels. These files are read **only** by `aps score` and are never exposed to
  the retrieval or agent stages.

`$APS_DATA_ROOT/knowledge/` holds the pathology text corpus (`corpus/`),
morphology criteria (`criteria/`), frozen bank calibration answers
(`calibration/`), label spaces (`label_spaces.json`), family partitions
(`families-final.json`, `label-families.json`), and source registry
(`sources.json`). Set `APS_KNOWLEDGE_DIR` to override this path.

### Thumbnails (optional)

Slide previews in the web demo are fetched directly by the browser from the
Hugging Face dataset `johnseenun/thesis-thumbs` when a slide is displayed. No
thumbnails are stored in this repository. If the Hub is unreachable, the demo
falls back to `$APS_DATA_ROOT/<view>/thumbs/<slide>.png` via the API and then
to a neutral placeholder. Set `VITE_THUMB_BASE` at web build time to point at
another host, or set `VITE_THUMB_BASE=""` to disable Hub thumbnail fetches.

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
Experience memory: add the arm's flags from the table below to every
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

The BRACS ablation arms and their recorded results (N=438, percentages):

| Arm | Flags | Acc@1 | FamAcc@3 | FamMVAcc@3 | FamMVAcc@5 |
|---|---|---:|---:|---:|---:|
| Full system | (none) | 57.5 | 100.0 | 79.0 | 79.7 |
| No agent | `--layout-only` | 54.1 | 99.3 | 78.1 | 79.5 |
| No Layout Engine | `--no-layout` | 56.6 | 88.6 | 79.0 | 77.9 |
| No Expert Opinion | `--disable-tools expert_opinion` | 54.1 | 99.5 | 78.1 | 79.5 |
| No Experience, no RAG | `--disable-tools rag,experience` | 54.1 | 99.3 | 78.1 | 79.5 |
| TITAN only | `--retrievers titan` | 50.0 | 100.0 | 77.4 | 77.9 |
| No computed evidence | `--no-layout --disable-tools search,vet --card-strip-computed` | 52.3 | 90.9 | 77.9 | 77.4 |
| No tools | `--no-layout --disable-tools search,vet,rag,experience,expert_opinion --card-bare --card-bank-fields` | 49.3 | 90.0 | 75.1 | 75.1 |

### Scoring metrics

For a query slide $q$ with true leaf label $y_q$, family map $f(\cdot)$
(identity for unmapped labels, true family $F_q = f(y_q)$), and ranked
bank-slide list $L_q = (s_1, \dots, s_{k_q})$ with $k_q \le 5$ and bank labels
$y(s_i)$:

- **$\mathrm{Acc@}K$ ($K \in \{1, 3, 5\}$):** $1$ if any slide in the available
  prefix $L_q[:K]$ has $y(s_i) = y_q$, else $0$; averaged over $N$ queries.
- **$\mathrm{MVAcc@}K$ ($K \in \{3, 5\}$):** $1$ if the plurality leaf label in
  $L_q[:K]$ equals $y_q$. Ties in count are broken in favour of the label with
  the earliest-ranked member in $L_q[:K]$.
- **$\mathrm{FamAcc@}K$ ($K \in \{1, 3, 5\}$):** $1$ if any slide in $L_q[:K]$
  has $f(y(s_i)) = F_q$, else $0$.
- **$\mathrm{FamMVAcc@}K$ ($K \in \{3, 5\}$):** $1$ if the plurality family in
  $L_q[:K]$ equals $F_q$, using the same earliest-rank tie-break rule.
- **$\mathrm{FamP@}5$:** bag family precision $\frac{1}{k_q}\sum_{i=1}^{k_q}\mathbf{1}[f(y(s_i))=F_q]$ over the actual prefix length $k_q = |L_q[:5]|$ ($0$ if $k_q = 0$).
- **$\mathrm{HopSev@}1$ and $\mathrm{HopSev@}1\_\mathrm{cf}$:** discrete top-1
  severity ($0$ for exact leaf match, $1$ for same family / different leaf, $2$
  for cross-family error or empty list; lower is better). $\mathrm{HopSev@}1\_\mathrm{cf}$ is the fraction of queries with severity $2$.

`aps score` computes all metrics across the primary and secondary partitions of
each view, reports exact two-sided binomial sign tests against the TITAN start
list, and computes deterministic 10,000-resample 95% bootstrap confidence
intervals (base seed `20261111`).

## Main results

Percentages on the primary family partition of each view; APS-WSI with
Qwen3.8-27B (Q8).

| View | Method | Acc@1 | FamAcc@3 | FamMVAcc@3 | FamMVAcc@5 |
|---|---|---:|---:|---:|---:|
| **BRACS** (N=438) | TITAN | 49.1 | 92.0 | 76.9 | 75.1 |
| | PRISM | 46.3 | 86.8 | 74.2 | 76.0 |
| | PRISM2 | 48.9 | 90.2 | 76.3 | 78.8 |
| | RRF | 50.2 | 89.7 | 77.9 | 78.1 |
| | **APS-WSI** | **57.5** | **100.0** | **79.0** | **79.7** |
| **EBRAINS** (N=1,855) | TITAN | 70.2 | 96.7 | 93.0 | 93.0 |
| | PRISM | 61.7 | 92.5 | 86.3 | 86.1 |
| | PRISM2 | 65.4 | 95.0 | 89.6 | 89.1 |
| | RRF | 70.5 | 96.7 | 92.7 | 92.2 |
| | **APS-WSI** | **73.4** | **98.8** | **92.6** | **92.6** |
| **AI4SKIN** (N=501) | TITAN | 87.4 | 96.4 | 92.6 | 92.6 |
| | PRISM | 78.4 | 94.4 | 87.8 | 88.8 |
| | PRISM2 | 88.4 | 97.0 | 93.8 | 93.2 |
| | RRF | 88.0 | 96.8 | 93.4 | 92.8 |
| | **APS-WSI** | **88.6** | **99.4** | **93.8** | **94.0** |
| **UBC-OCEAN** (N=431) | TITAN | 81.2 | 94.9 | 86.3 | 87.0 |
| | PRISM | 80.5 | 92.3 | 82.1 | 82.8 |
| | PRISM2 | 83.1 | 92.8 | 88.4 | 89.3 |
| | RRF | 84.9 | 93.5 | 87.5 | 88.6 |
| | **APS-WSI** | **87.0** | **100.0** | **90.0** | **90.0** |
| **Average** (4 views) | TITAN | 72.0 | 95.0 | 87.2 | 86.9 |
| | PRISM | 66.7 | 91.5 | 82.6 | 83.4 |
| | PRISM2 | 71.5 | 93.8 | 87.0 | 87.6 |
| | RRF | 73.4 | 94.2 | 87.9 | 87.9 |
| | **APS-WSI** | **76.6** | **99.6** | **88.8** | **89.1** |

## Demo

Build the React frontend and start the FastAPI server:

```bash
pip install -e ".[api]"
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

## Repository layout

```text
aps-wsi/
├── .env.example        template for NVIDIA_API_KEY
├── pyproject.toml      package metadata and optional extras (api, prism2)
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

## Acknowledgement

We thank the authors of [TITAN](https://huggingface.co/MahmoodLab/TITAN),
[PRISM](https://huggingface.co/paige-ai/Prism) and
[PRISM2](https://huggingface.co/paige-ai/Prism2) for their slide encoders, the
[Qwen](https://github.com/QwenLM) team for the language model,
[llama.cpp](https://github.com/ggml-org/llama.cpp) for local inference and
NVIDIA NIM for hosted inference, and the providers of the BRACS, EBRAINS
Digital Tumor Atlas, AI4SKIN and UBC-OCEAN datasets.
