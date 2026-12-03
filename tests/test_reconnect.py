"""`kagllm reconnect` picks up a run that is already on Kaggle: its progress, then its URL and the apps."""
import time

from kagllm import cli, config, kaggle_ops

URL = "https://abc.ngrok.app/v1"


def test_reconnect_follows_a_running_server_to_its_url(monkeypatch):
    profile = config.save_profile("p", "alice", "alice-hf", "k", "h", "n", None)
    run = {"url": None, "model": "coder", "ctx": 262144, "version": 2, "started": time.time() - 1800, "hours": 2, "engine": "strata"}
    config.update_profile_state("p", last_run=run)
    log = [
        "[kagllm] stage setup\n",
        "[kagllm] stage strata launching coder IQ1_M at 256k context\n",
        "[kagllm] stage download Downloading the model files: 9.0 of 58.4 GB\n",
        "[kagllm] stage server Starting the engine\n",
        f"Base URL: {URL}\n",
    ]
    monkeypatch.setattr(kaggle_ops, "log_lines", lambda api, ref: iter(log))
    monkeypatch.setattr(cli, "_server_info", lambda url, key: ("coder", 262144))
    shown = []
    monkeypatch.setattr(cli, "_show_connection", lambda *args: shown.append(args))

    cli._reconnect(None, profile)

    assert config.profile_state("p")["last_run"]["url"] == URL  # the dashboard and `kagllm status` know it now
    [(_, url, model, ctx, hours_left, engine)] = shown
    assert (url, model, ctx, engine) == (URL, "coder", 262144, "strata")
    assert 1.4 < hours_left < 1.6  # what is left of the 2 hours, not 2 again
