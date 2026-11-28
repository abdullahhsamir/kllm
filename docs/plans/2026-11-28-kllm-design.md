# kllm design

`kllm` deploys any single-file GGUF model to a Kaggle GPU T4 x2 session and hands back an
OpenAI-compatible URL and API key.

## User flow

- `kllm` with no arguments: logo, status line, arrow-key menu. Every menu item is also a command.
- `kllm setup [--profile NAME]`: Kaggle API token, HF token (write), ngrok authtoken, optional
  ngrok static domain. Kaggle and HF tokens are verified live. Generates a per-profile API key.
- `kllm account list | use NAME | remove NAME`: one profile per Kaggle account.
- `kllm up [--repo --file --name --ctx --hours]`: pick a recent model or any HF repo (lists GGUF
  files with sizes, marks what fits 30 GB), live step checklist, final connection panel.
- `kllm status`, `kllm down`, `kllm logs [--follow]`.

## How it works

- Local state in `~/.kllm/` (`KLLM_HOME` overrides): `config.json` (profiles, recent models,
  last run) and `credentials.json` (tokens, API key).
- Per Kaggle account, kllm creates two private resources: notebook `kllm-server` and dataset
  `kllm-secrets` (holds `kllm-secrets.json`; re-uploaded only when tokens change, with old
  versions deleted).
- The notebook is generated per deploy with the model settings baked in. It restores llama.cpp
  from the HF cache repo `<hf-user>/kaggle-llama-cache` (builds once per CUDA version), downloads
  the model, starts llama-server (32K default context, q8_0 KV cache), opens an ngrok tunnel and
  prints `[kllm] stage ...` markers plus `Base URL: ...`.
- kllm streams the live Kaggle log to drive the progress checklist and read the URL.
- Stop: `kllm down` uploads `kllm-stop.txt` (a timestamp) to the HF cache repo; the notebook's
  keep-alive loop checks every 30 s and exits. Every run also has a `--hours` session timeout.
- After a deploy, Qwen Code is configured automatically if installed; snippets are printed for
  OpenAI-compatible clients and Claude Code.

## Tradeoffs

- Tokens reach the run through a private Kaggle dataset (plain text, owner-only), because the
  Kaggle API cannot create Kaggle Secrets.
- The Kaggle API's cancel call needs a session id no other call returns, so stopping uses the
  HF stop file instead.
