# kllm

Run any GGUF model on Kaggle's free GPU T4 x2 and get an OpenAI-compatible URL + API key
you can plug into Qwen Code, Claude Code, Cline, Open WebUI or your own code.

## Install

```powershell
uv tool install --editable .
```

## Use

```powershell
kllm            # logo + menu
kllm setup      # Kaggle API token, Hugging Face token (write), ngrok authtoken
kllm up         # pick a model, watch it deploy, get the URL
kllm status     # URL, key, model, time left
kllm down       # stop the server (saves GPU hours)
kllm logs -f    # the Kaggle log, live
kllm account list | use NAME | add NAME | remove NAME
```

`kllm up --repo unsloth/Qwen3.8-27B-GGUF --file Qwen3.8-27B-UD-Q4_K_XL.gguf --ctx 32768 --hours 4`
skips the menus.

## What it creates

- Locally: `~/.kllm/config.json` and `~/.kllm/credentials.json` (your tokens).
- On each Kaggle account: a private notebook `kllm-server` and a private dataset `kllm-secrets`
  (the tokens the run reads).
- On Hugging Face: a private repo `<you>/kaggle-llama-cache` with the compiled llama.cpp, so only
  the first run per CUDA version spends ~1 hour building.

## Limits

- Single-file GGUF models up to ~26 GB (2x T4 = 30 GB of GPU memory).
- Text only (vision projector files are skipped).
- Kaggle allows one account per person; using several to stack free GPU hours can get them banned.
