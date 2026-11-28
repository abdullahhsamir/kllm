import json

from huggingface_hub.hf_api import RepoFile, RepoFolder

from kllm import agents, hf_ops


def repo_file(path, size):
    return RepoFile(path=path, size=size, oid="x")


def test_gguf_listing_filters_and_flags():
    entries = [
        RepoFolder(path="BF16", oid="t"),
        repo_file("README.md", 10),
        repo_file("model-Q8_0.gguf", 29_000_000_000),
        repo_file("model-Q4_K_M.gguf", 17_000_000_000),
        repo_file("mmproj-F16.gguf", 900_000_000),
        repo_file("imatrix_unsloth.gguf", 9_000_000),
        repo_file("MTP/mtp-model-Q4_0.gguf", 1_400_000_000),
        repo_file("BF16/model-BF16-00001-of-00002.gguf", 20_000_000_000),
    ]
    files = hf_ops.gguf_files(entries)
    assert [f.file for f in files] == ["model-Q4_K_M.gguf", "BF16/model-BF16-00001-of-00002.gguf", "model-Q8_0.gguf"]
    q4, split, q8 = files
    assert q4.fits and not q4.is_split
    assert split.is_split and not split.fits
    assert not q8.fits  # 29 GB > 26 GB


def test_qwen_code_setup_replaces_only_kllm_entries(isolated_home):
    qwen = isolated_home / ".qwen"
    qwen.mkdir()
    (qwen / ".env").write_text("OTHER_KEY=keep\nKLLM_API_KEY=old\n")
    (qwen / "settings.json").write_text(json.dumps({
        "modelProviders": {"openai": [
            {"id": "mine", "envKey": "OPENAI_API_KEY"},
            {"id": "old-kllm", "envKey": "KLLM_API_KEY"},
        ]},
        "ui": {"theme": "dark"},
    }))
    assert agents.configure_qwen_code("https://u.ngrok-free.app/v1", "kllm-key", "gemma", 32768)

    env = (qwen / ".env").read_text().splitlines()
    assert env == ["OTHER_KEY=keep", "KLLM_API_KEY=kllm-key"]
    settings = json.loads((qwen / "settings.json").read_text())
    ids = [p["id"] for p in settings["modelProviders"]["openai"]]
    assert ids == ["mine", "kllm"]
    assert settings["modelProviders"]["openai"][1]["baseUrl"] == "https://u.ngrok-free.app/v1"
    assert settings["model"]["name"] == "kllm"
    assert settings["ui"] == {"theme": "dark"}


def test_qwen_code_keeps_one_stable_entry_across_deploys(isolated_home):
    """Qwen keeps the selected model id when settings change, so kllm's entry id must never change:
    a new deploy (other model, other URL) only updates that entry's URL and label."""
    (isolated_home / ".qwen").mkdir()
    agents.configure_qwen_code("https://first.ngrok-free.app/v1", "k", "qwen3.8-27b-ud-q4_k_xl", 32768)
    agents.configure_qwen_code("https://second.ngrok-free.app/v1", "k", "inkling-2-mini-ud-iq1_m", 16384)
    settings = json.loads((isolated_home / ".qwen" / "settings.json").read_text())
    [entry] = settings["modelProviders"]["openai"]
    assert entry["id"] == "kllm" and settings["model"]["name"] == "kllm"
    assert entry["baseUrl"] == "https://second.ngrok-free.app/v1"
    assert "inkling-2-mini-ud-iq1_m" in entry["name"]
    assert entry["generationConfig"]["contextWindowSize"] == 16384


def test_qwen_code_setup_skipped_when_not_installed():
    assert agents.configure_qwen_code("https://u/v1", "k", "m", 8192) is False


def test_snippets_use_the_right_urls():
    s = agents.snippets("https://u.ngrok-free.app/v1", "kllm-key", "gemma")
    claude = s["Claude Code (PowerShell)"]
    assert 'ANTHROPIC_BASE_URL="https://u.ngrok-free.app"' in claude  # no /v1 for the Anthropic endpoint
    assert "https://u.ngrok-free.app/v1" in s["Any OpenAI-compatible app (Cline, Roo Code, Continue, Open WebUI...)"]
