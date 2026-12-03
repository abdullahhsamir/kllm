<p align="center">
  <img src="docs/logo.svg" alt="kagllm" width="720">
</p>

<p align="center">
  <b>Run any GGUF model on Kaggle's free GPUs and get an OpenAI-compatible API in one command.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/GPU-Kaggle%20T4%20%C3%972-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle T4 x2">
  <img src="https://img.shields.io/badge/engine-llama.cpp-00C2A8" alt="llama.cpp">
  <img src="https://img.shields.io/badge/API-OpenAI%20%26%20Anthropic%20compatible-00A8FF" alt="OpenAI and Anthropic compatible">
  <img src="https://img.shields.io/badge/status-alpha-F5A623" alt="alpha">
</p>

---

**kagllm** turns a free Kaggle notebook into your own private LLM server. Pick a model from Hugging Face, and kagllm
starts it on Kaggle's two Tesla T4 GPUs, opens a secure public URL, and hands you an API key you can plug into
Qwen Code, Claude Code, Cline, Open WebUI or your own code. No GPU, no cloud bill, no notebook clicking.

> [!NOTE]
> **For study purposes.** kagllm is a personal learning project about serving open LLMs: llama.cpp, the Kaggle
> and Hugging Face APIs, secure tunnels and CLI design. It is not affiliated with or endorsed by Kaggle, Google,
> Hugging Face or ngrok. Use it within [Kaggle's terms](https://www.kaggle.com/terms) and the licenses of the
> models you run.

<p align="center">
  <img src="docs/preview.svg" alt="kagllm dashboard and deploy progress" width="820">
</p>

## Features

- **One command to a live API**: `kagllm up` picks the model, deploys it, and prints the URL and key.
- **Live dashboard**: run status, GPU load, memory and temperature per T4, URL health, time left, and your
  weekly GPU hours.
- **Any GGUF model**: browse a Hugging Face repo's files with their sizes; files too big for 2× T4 are greyed out.
- **Fast restarts**: llama.cpp is compiled once and cached, so every deploy after the first skips the build.
- **Multiple accounts**: one profile per Kaggle account, switch with a key press.
- **Works with your tools**: kagllm sets up the apps you choose (Qwen Code, pi coding agent, OpenCode, Claude Code); ready-to-paste settings for everything else.
- **Private by default**: your tokens stay on your PC and in private resources on your own accounts.

## Quick start

**1. Install** (needs [uv](https://docs.astral.sh/uv/) and Python 3.11+)

```bash
git clone https://github.com/abdullahhsamir/kagllm.git
cd kagllm
uv tool install --editable .
```

**2. Connect your accounts**

```bash
kagllm setup
```

You'll need three tokens; kagllm checks each one as you enter it:

| Service | Where to get it | Used for |
|---|---|---|
| Kaggle | kaggle.com → Settings → API → *Generate New Token* | starting GPU runs |
| Hugging Face | huggingface.co/settings/tokens (**write** access) | downloading models, caching llama.cpp |
| ngrok | dashboard.ngrok.com → *Your Authtoken* | the public HTTPS URL |

**3. Deploy a model**

```bash
kagllm up
```

Pick a model, watch the progress, and get your connection details:

```
╭─ Server ready ───────────────────────────────────────────╮
│  Base URL  https://xxxx.ngrok-free.app/v1                │
│  API key   kagllm-xxxxxxxxxxxxxxxx                       │
│  Model     qwen3.8-27b-ud-q4_k_xl · 32,768 tokens        │
╰──────────────────────────────────────────────────────────╯
```

kagllm then stays open on the live dashboard. Press `q` to leave it; the server keeps running.

## Commands

| Command | What it does |
|---|---|
| `kagllm` | Home screen: logo and live dashboard (runs setup on first use) |
| `kagllm setup` | Add or update an account's Kaggle, Hugging Face and ngrok tokens |
| `kagllm up` | Deploy a model, then open the dashboard |
| `kagllm reconnect` | Pick up the server already running on Kaggle (e.g. after a closed terminal): its progress, then its URL, and your apps set up |
| `kagllm status` | URL, API key, model and time left, plus copy-paste settings |
| `kagllm settings` | Choose which apps kagllm sets up automatically |
| `kagllm down` | Stop the server (saves your GPU hours); also cancels a run still waiting for a GPU |
| `kagllm logs [-f]` | The Kaggle run's log, live with `-f`; llama-server's errors show as `[llama] ...` |
| `kagllm watch` | Open the dashboard |
| `kagllm account list \| add \| use \| remove` | Manage Kaggle accounts |

Skip the menus with flags:

```bash
kagllm up --repo unsloth/Qwen3.8-27B-GGUF --file Qwen3.8-27B-UD-Q4_K_XL.gguf --hours 4
```

`--detach` exits once the server is ready, for scripts.

If a run waits more than 5 minutes in Kaggle's GPU queue, `kagllm up` cancels it and submits it again, up to
twice. Change the wait with `--requeue-after MINUTES`, or turn it off with `--requeue-after 0`.

### Dashboard keys

| Key | Action |
|---|---|
| `u` | Deploy, or replace the running model |
| `d` | Stop the server |
| `a` | Accounts: switch, add, edit tokens, remove |
| `c` | Connection info and copy-paste settings |
| `s` | Settings: choose which apps kagllm sets up |
| `l` | Last lines of the live log |
| `q` | Leave the dashboard (the server keeps running) |

## Connect your tools

The server speaks both the **OpenAI** (`/v1/chat/completions`) and **Anthropic** (`/v1/messages`) APIs.

**Qwen Code, pi coding agent, OpenCode and Claude Code** are set up automatically after every deploy — the ones
you chose in `kagllm settings` (Qwen Code alone by default, so nothing changes for existing users).

**Cline, Roo Code, Continue, Open WebUI, …** choose an *OpenAI-compatible* provider and enter:

```
Base URL : https://xxxx.ngrok-free.app/v1
API key  : kagllm-…
Model    : the model name kagllm shows
```

**Claude Code**

Chosen in `kagllm settings`? kagllm writes its own `~/.kagllm/claude-settings.json` (never your `~/.claude`) and tells
you to run `claude --settings "<that path>"`. Otherwise set it yourself:

```powershell
$env:ANTHROPIC_BASE_URL="https://xxxx.ngrok-free.app"; $env:ANTHROPIC_AUTH_TOKEN="kagllm-…"; $env:ANTHROPIC_MODEL="<model>"; claude
```

**Python**

```python
from openai import OpenAI

client = OpenAI(base_url="https://xxxx.ngrok-free.app/v1", api_key="kagllm-…")
print(client.chat.completions.create(model="<model>", messages=[{"role": "user", "content": "hi"}]))
```

`kagllm status` prints all of these with your real URL and key filled in.

## How it works

```mermaid
flowchart LR
    PC["kagllm on your PC"] -->|"notebook + model choice"| K["Kaggle notebook<br/>GPU T4 ×2"]
    PC -->|"tokens (private dataset)"| K
    HF[("Hugging Face<br/>model + llama.cpp cache")] --> K
    K --> S["llama-server<br/>OpenAI + Anthropic API"]
    S --> N["ngrok HTTPS URL"]
    N --> T["Qwen Code · Claude Code<br/>Cline · your apps"]
    K -.->|"live log: progress, GPU stats"| PC
```

1. kagllm generates a notebook for your model and starts it on your Kaggle account as a private notebook, `kagllm-server`.
2. The run reads your tokens from a private Kaggle dataset, `kagllm-secrets`, which kagllm uploads only when they change.
3. llama.cpp comes from your private Hugging Face cache, then kagllm's public cache (SHA-256 verified), and is built
   only if neither has a match (about 45 minutes, once per CUDA version).
4. The model downloads, llama-server loads it across both T4s, and ngrok publishes it over HTTPS behind your API key.
5. kagllm follows the run's live log for progress and GPU stats. `kagllm down` (or the `--hours` limit) stops it.

## Choosing a model

- **Format**: single-file GGUF (repos usually end in `-GGUF`, e.g. from `unsloth` or `bartowski`).
- **Size**: up to about **26 GB**, since 2× T4 = 30 GB of GPU memory and the context needs the rest.
  For a 27B–32B model, `Q4_K_M` / `Q4_K_XL` is the sweet spot. Bigger than that: see [Big models (Strata)](#big-models-strata).
- **For coding agents**: pick an *instruct* model whose chat template supports tool calling.
- **Context**: automatic by default. llama.cpp picks the largest context that fits the model and the GPUs' free
  memory (never below 16K, which agents like Qwen Code need for their instructions). Pin a size with `--ctx 32768`.

### Big models (Strata)

A model over 26 GB can still run: kagllm then uses [Strata](https://github.com/Niko1221/Strata), which keeps the
model's dense weights on the GPUs, caches the most-used experts in GPU memory and leaves the rest in RAM or on disk.

| Model | Download | Context | First start | Speed once running |
|---|---|---|---|---|
| **Qwen3.8 Flash-Next Coder IQ1_M** | 58.4 GB | 256k | about 30 min | 27–34 tok/s writing, about 150 tok/s reading |

Pick it in the model menu (**Big model with Strata…**), or type its repo
`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` under *Another model from Hugging Face…* — kagllm routes it
to Strata by itself. The first start spends about 30 minutes downloading the engine and the model and preparing the
files once; kagllm then keeps those prepared files in your private HF repo, so the next start skips that work and comes
up in about 12–18 minutes. Like any kagllm run, it needs Kaggle's internet (engine and model download) and
GPU T4 x2. Only models kagllm has actually run on Kaggle are listed, so if your model isn't here, choose a quant that
fits instead.

## Security and privacy

| What | Where it lives |
|---|---|
| Your tokens | `~/.kagllm/credentials.json` on your PC, and the private Kaggle dataset `kagllm-secrets` |
| The model server | Your private Kaggle notebook `kagllm-server`; only reachable with your API key |
| llama.cpp builds | Your private HF repo `<you>/kaggle-llama-cache` |
| Strata's prepared files | The same repo, under `strata/<engine version>/<model>/` (older versions are dropped for you) |

The public llama.cpp cache ([abdullah0x0/kllm-llama-server](https://huggingface.co/abdullah0x0/kllm-llama-server))
is used by default and checksum-verified before use. To build your own instead, run `kagllm setup --own-llama`.

## Limits

- Kaggle gives about 30 GPU hours per week; one session runs for up to 12 hours.
- Text models only (vision projector files are skipped).
- The free ngrok plan allows one tunnel at a time per ngrok account.
- Kaggle allows one account per person: use multiple profiles for separate people or teams, not to stack free hours.

## Development

```bash
uv sync
uv run --group dev pytest
uv run python scripts/render_logo.py      # regenerate docs/logo.svg after changing the logo colors
uv run python scripts/render_preview.py   # regenerate the docs/preview.svg screenshot
```

The code lives in `src/kagllm/`: `cli.py` (commands, dashboard), `notebook.py` (the Kaggle notebook),
`kaggle_ops.py`, `hf_ops.py`, `monitor.py`, `ui.py` (logo, theme, screens), `config.py` (profiles).

## License

[MIT](LICENSE). llama.cpp, which kagllm runs on Kaggle, is also MIT-licensed.
