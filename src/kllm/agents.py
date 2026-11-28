"""Connecting tools to a running server: Qwen Code is configured automatically, the rest get snippets."""
import json
from pathlib import Path

KEY_NAME = "KLLM_API_KEY"
# Qwen Code hot-reloads settings but keeps the selected model id, so kllm's entry id never changes:
# a new deploy only updates its URL and label. llama-server answers requests for any model name.
QWEN_ENTRY_ID = "kllm"


def qwen_dir() -> Path:
    return Path.home() / ".qwen"


def configure_qwen_code(url: str, api_key: str, model: str, ctx: int) -> bool:
    """Point Qwen Code at the server. Returns False if Qwen Code isn't installed."""
    folder = qwen_dir()
    settings_path = folder / "settings.json"
    if not folder.is_dir():
        return False

    env_path = folder / ".env"
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    lines = [line for line in lines if not line.startswith(f"{KEY_NAME}=")] + [f"{KEY_NAME}={api_key}"]
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
    providers = settings.setdefault("modelProviders", {}).setdefault("openai", [])
    providers[:] = [p for p in providers if p.get("envKey") != KEY_NAME]  # one kllm server at a time
    providers.append({
        "id": QWEN_ENTRY_ID,
        "name": f"kllm · {model}",
        "description": "kllm: llama-server on Kaggle T4 x2 (follows your latest deploy)",
        "envKey": KEY_NAME,
        "baseUrl": url,
        "generationConfig": {"timeout": 300000, "streamIdleTimeoutMs": 600000, "maxRetries": 1, "contextWindowSize": ctx},
    })
    settings.setdefault("security", {}).setdefault("auth", {})["selectedType"] = "openai"
    settings.setdefault("model", {})["name"] = QWEN_ENTRY_ID
    settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return True


def snippets(url: str, api_key: str, model: str) -> dict[str, str]:
    """Copy-paste setups for common clients. `url` ends in /v1."""
    root = url.removesuffix("/v1")
    return {
        "Any OpenAI-compatible app (Cline, Roo Code, Continue, Open WebUI...)": (
            f"Base URL : {url}\nAPI key  : {api_key}\nModel    : {model}"
        ),
        "Claude Code (PowerShell)": (
            f'$env:ANTHROPIC_BASE_URL="{root}"; $env:ANTHROPIC_AUTH_TOKEN="{api_key}"; '
            f'$env:ANTHROPIC_MODEL="{model}"; claude'
        ),
        "Python (openai package)": (
            f'from openai import OpenAI\nclient = OpenAI(base_url="{url}", api_key="{api_key}")\n'
            f'client.chat.completions.create(model="{model}", messages=[{{"role": "user", "content": "hi"}}])'
        ),
    }
