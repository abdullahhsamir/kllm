import json

from huggingface_hub.hf_api import RepoFile, RepoFolder

from kagllm import agents, hf_ops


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


def test_qwen_code_setup_replaces_only_kagllm_entries(isolated_home):
    qwen = isolated_home / ".qwen"
    qwen.mkdir()
    (qwen / ".env").write_text("OTHER_KEY=keep\nKAGLLM_API_KEY=old\n")
    (qwen / "settings.json").write_text(json.dumps({
        "modelProviders": {"openai": [
            {"id": "mine", "envKey": "OPENAI_API_KEY"},
            {"id": "old-kagllm", "envKey": "KAGLLM_API_KEY"},
        ]},
        "ui": {"theme": "dark"},
    }))
    assert agents.configure_qwen_code("https://u.ngrok-free.app/v1", "kagllm-key", "gemma", 32768)

    env = (qwen / ".env").read_text().splitlines()
    assert env == ["OTHER_KEY=keep", "KAGLLM_API_KEY=kagllm-key"]
    settings = json.loads((qwen / "settings.json").read_text())
    ids = [p["id"] for p in settings["modelProviders"]["openai"]]
    assert ids == ["mine", "kagllm"]
    assert settings["modelProviders"]["openai"][1]["baseUrl"] == "https://u.ngrok-free.app/v1"
    assert settings["model"]["name"] == "kagllm"
    assert settings["ui"] == {"theme": "dark"}


def test_qwen_code_keeps_one_stable_entry_across_deploys(isolated_home):
    """Qwen keeps the selected model id when settings change, so kagllm's entry id must never change:
    a new deploy (other model, other URL) only updates that entry's URL and label."""
    (isolated_home / ".qwen").mkdir()
    agents.configure_qwen_code("https://first.ngrok-free.app/v1", "k", "qwen3.8-27b-ud-q4_k_xl", 32768)
    agents.configure_qwen_code("https://second.ngrok-free.app/v1", "k", "inkling-2-mini-ud-iq1_m", 16384)
    settings = json.loads((isolated_home / ".qwen" / "settings.json").read_text())
    [entry] = settings["modelProviders"]["openai"]
    assert entry["id"] == "kagllm" and settings["model"]["name"] == "kagllm"
    assert entry["baseUrl"] == "https://second.ngrok-free.app/v1"
    assert "inkling-2-mini-ud-iq1_m" in entry["name"]
    assert entry["generationConfig"]["contextWindowSize"] == 16384


def test_qwen_code_setup_skipped_when_not_installed():
    assert agents.configure_qwen_code("https://u/v1", "k", "m", 8192) is False


def test_qwen_code_backs_up_its_settings_once(isolated_home):
    qwen = isolated_home / ".qwen"
    qwen.mkdir()
    (qwen / "settings.json").write_text('{"theme": "keep"}')
    agents.configure_qwen_code("https://a/v1", "k1", "m", 8192)
    agents.configure_qwen_code("https://b/v1", "k2", "m", 8192)
    backup = qwen / "settings.json.bak-kagllm"
    assert json.loads(backup.read_text()) == {"theme": "keep"}  # what the file held before kagllm's first change


def test_pi_gets_one_kagllm_provider_that_follows_deploys(isolated_home):
    folder = isolated_home / ".pi" / "agent"
    folder.mkdir(parents=True)
    (folder / "models.json").write_text(json.dumps({"providers": {"mine": {"baseUrl": "https://theirs/v1"}}}))
    (folder / "settings.json").write_text(json.dumps({"packages": ["my-plugin"]}))
    assert agents.configure_pi("https://first.ngrok-free.app/v1", "k1", "qwen3.8", 32768, "llama")
    agents.configure_pi("https://second.ngrok-free.app/v1", "k2", "big-coder", 262144, "strata")

    models = json.loads((folder / "models.json").read_text())
    assert list(models["providers"]) == ["mine", "kagllm"]  # one kagllm entry, the user's own provider intact
    entry = models["providers"]["kagllm"]
    assert entry["baseUrl"] == "https://second.ngrok-free.app/v1" and entry["apiKey"] == "k2"
    assert entry["compat"]["thinkingFormat"] == "openai"  # Strata reads reasoning_effort
    assert len(entry["models"]) == 1 and entry["models"][0]["contextWindow"] == 262144
    assert models["providers"]["mine"] == {"baseUrl": "https://theirs/v1"}

    settings = json.loads((folder / "settings.json").read_text())
    assert settings["defaultProvider"] == settings["defaultModel"] == "kagllm"
    assert settings["packages"] == ["my-plugin"]


def test_pi_thinking_format_follows_the_engine(isolated_home):
    (isolated_home / ".pi" / "agent").mkdir(parents=True)
    models_path = isolated_home / ".pi" / "agent" / "models.json"
    for engine, expected in (("llama", "qwen-chat-template"), ("strata", "openai")):
        agents.configure_pi("https://u/v1", "k", "m", 8192, engine)
        entry = json.loads(models_path.read_text())["providers"]["kagllm"]
        assert entry["compat"]["thinkingFormat"] == expected  # Strata reads reasoning_effort, llama.cpp the chat template


def test_opencode_config_is_created_then_updated(isolated_home, monkeypatch):
    monkeypatch.setattr(agents.shutil, "which", lambda name: "C:/fake/opencode" if name == "opencode" else None)
    path = isolated_home / ".config" / "opencode" / "opencode.json"
    assert agents.configure_opencode("https://first.ngrok-free.app/v1", "k1", "qwen3.8", 32768, "llama")
    created = json.loads(path.read_text())
    assert created["$schema"] == "https://opencode.ai/config.json" and created["model"] == "kagllm/kagllm"

    data = json.loads(path.read_text())
    data["provider"]["mine"] = {"npm": "@ai-sdk/anthropic"}
    path.write_text(json.dumps(data))
    agents.configure_opencode("https://second.ngrok-free.app/v1", "k2", "big-coder", 262144, "llama")
    data = json.loads(path.read_text())
    assert sorted(data["provider"]) == ["kagllm", "mine"]
    assert data["provider"]["kagllm"]["options"]["baseURL"] == "https://second.ngrok-free.app/v1"
    assert data["provider"]["kagllm"]["models"]["kagllm"]["limit"] == {"context": 262144, "output": 32768}
    assert data["provider"]["mine"] == {"npm": "@ai-sdk/anthropic"}


def test_claude_code_writes_its_own_settings_file(isolated_home, monkeypatch):
    monkeypatch.setattr(agents.shutil, "which", lambda name: "C:/fake/claude" if name == "claude" else None)
    own = isolated_home / ".claude" / "settings.json"
    own.parent.mkdir()
    own.write_text('{"model": "opus"}')
    assert agents.configure_claude_code("https://x.ngrok-free.app/v1", "k1", "qwen3.8", 32768, "llama")
    assert own.read_text() == '{"model": "opus"}'  # never hijack the user's real Claude Code
    written = json.loads((isolated_home / "kagllm" / "claude-settings.json").read_text())
    assert written["env"]["ANTHROPIC_BASE_URL"] == "https://x.ngrok-free.app"  # no /v1 for the Anthropic API
    assert written["env"]["ANTHROPIC_MODEL"] == written["env"]["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "kagllm"
    assert written["env"]["API_FORCE_IDLE_TIMEOUT"] == "0"  # a long prompt can be silent for minutes


def test_configure_apps_skips_apps_that_are_not_installed(isolated_home, monkeypatch):
    monkeypatch.setattr(agents.shutil, "which", lambda name: None)  # this PC may really have claude or opencode
    (isolated_home / ".qwen").mkdir()
    set_up, why = agents.configure_apps(["qwen", "pi", "claude"], "https://u/v1", "k", "m", 8192, "llama")
    assert set_up == ["qwen"]
    assert why == {"claude": "not installed on this PC", "pi": "not installed on this PC"}


def test_snippets_drop_claude_when_kagllm_set_it_up():
    s = agents.snippets("https://u.ngrok-free.app/v1", "kagllm-key", "gemma", claude_app=True)
    assert "Claude Code (PowerShell)" not in s
    assert "Python (openai package)" in s


def test_snippets_use_the_right_urls():
    s = agents.snippets("https://u.ngrok-free.app/v1", "kagllm-key", "gemma")
    claude = s["Claude Code (PowerShell)"]
    assert 'ANTHROPIC_BASE_URL="https://u.ngrok-free.app"' in claude  # no /v1 for the Anthropic endpoint
    assert "https://u.ngrok-free.app/v1" in s["Any OpenAI-compatible app (Cline, Roo Code, Continue, Open WebUI...)"]
