"""A queued run has no stop watcher yet and Kaggle's API exposes no session id to cancel it with,
so kagllm cancels it by deleting its own kagllm-server notebook (recreated on the next deploy)."""
import contextlib
from types import SimpleNamespace

import pytest

from kagllm import cli, config, hf_ops, kaggle_ops


@pytest.fixture
def account(monkeypatch):
    config.save_profile("p", "alice", "alice-hf", "k", "h", "n", None)
    config.update_profile_state("p", last_run={"url": None, "model": "m", "ctx": 0, "version": 3, "started": 1.0, "hours": 8.0})
    calls = SimpleNamespace(deleted=[], stop_signals=0, statuses=["QUEUED"])
    monkeypatch.setattr(kaggle_ops, "connect", lambda token: object())
    monkeypatch.setattr(kaggle_ops, "status", lambda api, ref: calls.statuses[0])
    monkeypatch.setattr(kaggle_ops, "delete_notebook", lambda api, ref: calls.deleted.append(ref) or calls.statuses.__setitem__(0, "NONE"))
    monkeypatch.setattr(hf_ops, "request_stop", lambda token, repo: setattr(calls, "stop_signals", calls.stop_signals + 1))
    return calls


def test_down_cancels_a_queued_run_by_deleting_the_notebook(account):
    cli.down(yes=True)
    assert account.deleted == ["alice/kagllm-server"]
    assert account.stop_signals == 1  # also sent, in case the run got a GPU in the meantime
    assert "last_run" not in config.profile_state("p") or config.profile_state("p")["last_run"] is None


def test_down_asks_before_deleting_and_respects_no(account, monkeypatch):
    monkeypatch.setattr(cli.questionary, "confirm", lambda *a, **k: SimpleNamespace(ask=lambda: False))
    cli.down(yes=False)
    assert account.deleted == []


def test_down_on_a_running_server_uses_the_stop_signal_not_delete(account, monkeypatch):
    account.statuses[0] = "RUNNING"
    monkeypatch.setattr(cli, "_wait_until_stopped", lambda *a, **k: True)
    cli.down(yes=True)
    assert account.deleted == [] and account.stop_signals == 1


def test_delete_notebook_calls_the_kaggle_api():
    seen = []
    client = SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(
        delete_kernel=lambda request: seen.append((request.user_name, request.kernel_slug)))))
    api = SimpleNamespace(build_kaggle_client=lambda: contextlib.nullcontext(client))
    kaggle_ops.delete_notebook(api, "alice/kagllm-server")
    assert seen == [("alice", "kagllm-server")]
