import json

from kagllm import config


def save(name="personal", kaggle_user="alice", ngrok_domain=None):
    return config.save_profile(name, kaggle_user, "alice-hf", "kg-token", "hf-token", "ngrok-token", ngrok_domain)


def test_saved_profile_becomes_active_and_round_trips():
    p = save()
    assert config.active_name() == "personal"
    assert config.load_profile() == p
    assert p.kernel_ref == "alice/kagllm-server"
    assert p.dataset_ref == "alice/kagllm-secrets"
    assert p.cache_repo == "alice-hf/kaggle-llama-cache"
    assert p.api_key.startswith("kagllm-")


def test_tokens_live_only_in_credentials_file(isolated_home):
    save()
    config_text = (isolated_home / "kagllm" / "config.json").read_text()
    assert "kg-token" not in config_text and "hf-token" not in config_text and "kagllm-" not in config_text
    creds = json.loads((isolated_home / "kagllm" / "credentials.json").read_text())
    assert creds["personal"]["kaggle_token"] == "kg-token"


def test_updating_a_profile_keeps_its_api_key():
    first = save()
    second = save(ngrok_domain="me.ngrok-free.app")
    assert second.api_key == first.api_key
    assert second.ngrok_domain == "me.ngrok-free.app"
    assert second.secrets_hash() != first.secrets_hash()


def test_switch_and_remove_accounts():
    save("personal", "alice")
    save("work", "bob")
    assert config.active_name() == "work"
    config.use_profile("personal")
    assert config.load_profile().kaggle_user == "alice"
    config.remove_profile("personal")
    assert config.profile_names() == ["work"]
    assert config.active_name() == "work"


def test_use_unknown_profile_raises():
    save()
    try:
        config.use_profile("nope")
    except KeyError:
        return
    raise AssertionError("expected KeyError")


def test_profile_state_survives_profile_update():
    save()
    config.update_profile_state("personal", secrets_hash="abc", last_run={"url": "https://x/v1"})
    save()  # re-running setup
    assert config.profile_state("personal")["secrets_hash"] == "abc"
    assert config.profile_state("personal")["last_run"]["url"] == "https://x/v1"


def test_secrets_hash_changes_when_the_kaggle_account_changes():
    first = save()  # alice
    second = save(kaggle_user="bob")  # same tokens, different account
    assert first.notebook_secrets() == second.notebook_secrets()
    # the old hash would keep claiming the tokens are uploaded to a dataset that lives under bob
    assert first.secrets_hash() != second.secrets_hash()


def test_connected_apps_defaults_to_qwen_only():
    assert config.connected_apps() == ["qwen"]


def test_connected_apps_round_trip_saves_the_choice():
    config.set_connected_apps(["qwen", "pi"])
    assert config.connected_apps() == ["qwen", "pi"]
    config.set_connected_apps([])  # an empty list is a choice, not the default
    assert config.connected_apps() == []


def test_recent_models_keep_the_engine_of_a_strata_pick():
    config.remember_model("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF", "IQ1_M", 0, "strata")
    assert config.recent_models()[0]["engine"] == "strata"
    config.remember_model("unsloth/Qwen3.8-27B-GGUF", "model-Q4_K_M.gguf", 32768)  # llama.cpp needs no key
    assert "engine" not in config.recent_models()[0]


def test_recent_models_dedupes_and_caps():
    for i in range(7):
        config.remember_model("repo", f"m{i}.gguf", 32768)
    config.remember_model("repo", "m3.gguf", 16384)
    recent = config.recent_models()
    assert len(recent) == config.RECENT_MODELS_KEPT
    assert recent[0] == {"repo": "repo", "file": "m3.gguf", "ctx": 16384}
    assert [m["file"] for m in recent].count("m3.gguf") == 1


def test_settings_saved_as_kllm_are_copied_once(isolated_home, monkeypatch):
    monkeypatch.delenv("KAGLLM_HOME")
    old = isolated_home / ".kllm"
    old.mkdir()
    (old / "config.json").write_text('{"active": "me", "profiles": {"me": {"kaggle_user": "u", "hf_user": "h"}}}')
    (old / "credentials.json").write_text(
        '{"me": {"kaggle_token": "k", "hf_token": "f", "ngrok_token": "n", "api_key": "kllm-old"}}'
    )

    config.import_kllm_settings()
    assert config.load_profile().api_key == "kllm-old"  # the key people already use keeps working
    assert (old / "credentials.json").exists()

    config.remove_profile("me")
    config.import_kllm_settings()
    assert config.load_profile() is None  # a later run never brings old settings back


def test_a_custom_home_is_not_filled_with_old_settings(isolated_home):
    (isolated_home / ".kllm").mkdir()
    (isolated_home / ".kllm" / "config.json").write_text('{"active": "me"}')
    config.import_kllm_settings()
    assert config.active_name() is None
