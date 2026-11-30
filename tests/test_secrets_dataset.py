"""The kllm-secrets dataset must actually exist on Kaggle, and Kaggle answers 403 both while a new
dataset is still propagating and after it has been deleted by hand. Reported in issue 1: the
readiness poll used to let that transient 403 escape and crash kllm up right after a successful
create."""
from types import SimpleNamespace

import pytest
import requests

from kllm import kaggle_ops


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
    kaggle_ops.upload_secrets(api, "alice/kllm-secrets", {"api_key": "k"})
    assert api.status_calls == 3


def test_upload_creates_the_dataset_when_it_is_gone(monkeypatch):
    no_sleep(monkeypatch)
    monkeypatch.setattr(kaggle_ops, "dataset_exists", lambda api, ref, tries=3: False)
    api = FakeApi("ready")
    created = []
    api.dataset_create_new = lambda folder, public, quiet: created.append(1) or SimpleNamespace(error=None)
    kaggle_ops.upload_secrets(api, "alice/kllm-secrets", {"api_key": "k"})
    assert created, "a missing dataset should be created, not updated"


def test_dataset_exists_retries_before_concluding_anything(monkeypatch):
    no_sleep(monkeypatch)
    api = FakeApi(requests.HTTPError("403"))
    assert kaggle_ops.dataset_exists(api, "alice/kllm-secrets", tries=2) is False
    assert api.status_calls == 2
    assert kaggle_ops.dataset_exists(FakeApi("ready"), "alice/kllm-secrets") is True
