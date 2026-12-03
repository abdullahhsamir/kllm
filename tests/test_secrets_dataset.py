"""The kagllm-secrets dataset must actually exist on Kaggle, and Kaggle answers 403 both while a new
dataset is still propagating and after it has been deleted by hand. Reported in issue 1: the
readiness poll used to let that transient 403 escape and crash kagllm up right after a successful
create."""
from types import SimpleNamespace

import pytest
import requests

from kagllm import kaggle_ops


class FakeApi:
    """dataset_status answers each queued entry in order, repeating the last one; Exceptions raise."""

    def __init__(self, *status_answers):
        self.status_answers = list(status_answers) or ["ready"]
        self.status_calls = 0

    def dataset_status(self, ref):
        self.status_calls += 1
        answer = self.status_answers.pop(0) if len(self.status_answers) > 1 else self.status_answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


def no_sleep(monkeypatch):
    monkeypatch.setattr(kaggle_ops.time, "sleep", lambda seconds: None)


def test_upload_keeps_polling_through_a_transient_403(monkeypatch):
    no_sleep(monkeypatch)
    monkeypatch.setattr(kaggle_ops, "dataset_exists", lambda api, ref, tries=3: True)
    api = FakeApi(requests.HTTPError("403"), requests.HTTPError("403"), "ready")
    api.dataset_create_version = lambda *a, **k: SimpleNamespace(error=None)
    kaggle_ops.upload_secrets(api, "alice/kagllm-secrets", {"api_key": "k"})
    assert api.status_calls == 3


def test_upload_creates_the_dataset_when_it_is_gone(monkeypatch):
    no_sleep(monkeypatch)
    monkeypatch.setattr(kaggle_ops, "dataset_exists", lambda api, ref, tries=3: False)
    api = FakeApi("ready")
    created = []
    api.dataset_create_new = lambda folder, public, quiet: created.append(1) or SimpleNamespace(error=None)
    kaggle_ops.upload_secrets(api, "alice/kagllm-secrets", {"api_key": "k"})
    assert created, "a missing dataset should be created, not updated"


def test_dataset_exists_retries_before_concluding_anything(monkeypatch):
    no_sleep(monkeypatch)
    api = FakeApi(requests.HTTPError("403"))
    assert kaggle_ops.dataset_exists(api, "alice/kagllm-secrets", tries=2) is False
    assert api.status_calls == 2
    assert kaggle_ops.dataset_exists(FakeApi("ready"), "alice/kagllm-secrets") is True


def test_a_matching_hash_is_not_enough_when_the_dataset_is_gone(monkeypatch):
    """The bug from issue 1: the stored hash said the tokens were uploaded, the dataset had been
    deleted by hand, and every run failed inside the notebook instead of being healed here."""
    no_sleep(monkeypatch)
    from kagllm import cli, config

    config.save_profile("personal", "alice", "alice-hf", "kg-token", "hf-token", "ngrok-token", None)
    profile = config.load_profile()
    config.update_profile_state("personal", secrets_hash=profile.secrets_hash())

    assert cli._tokens_uploaded(FakeApi("ready"), profile) is True
    assert cli._tokens_uploaded(FakeApi(requests.HTTPError("403")), profile) is False

    config.update_profile_state("personal", secrets_hash="stale")
    assert cli._tokens_uploaded(FakeApi("ready"), profile) is False


def test_start_run_refuses_to_queue_a_run_without_its_dataset(monkeypatch):
    """Kaggle drops a dataset_sources ref that does not exist instead of failing the push, so the
    notebook starts with nothing mounted and errors deep inside the run. Fail before queueing."""
    no_sleep(monkeypatch)
    api = FakeApi(requests.HTTPError("403"))
    pushed = []
    api.kernels_push = lambda *a, **k: pushed.append(k) or SimpleNamespace(error=None, version_number=1)
    with pytest.raises(RuntimeError, match="kagllm up"):
        kaggle_ops.start_run(api, "alice", "{}", "alice/kagllm-secrets", 8.0)
    assert pushed == []
