"""Kaggle drops a quiet live log every few minutes. kagllm must keep following a run that is still going."""
from types import SimpleNamespace

import pytest
import requests

from kagllm import kaggle_ops


class FakeApi:
    """Every connection replays the log from the start, as Kaggle's does, then closes or breaks."""

    def __init__(self, connections, statuses):
        self.connections = list(connections)  # (lines served, error raised after them or None)
        self.statuses = list(statuses)  # what Kaggle answers after each closed connection

    def kernels_logs_stream(self, ref):
        lines, error = self.connections.pop(0)
        for line in lines:
            yield {"data": line}
        if error:
            raise error

    def kernels_status(self, ref):
        status = self.statuses.pop(0)
        if isinstance(status, Exception):
            raise status
        return SimpleNamespace(status=status)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(kaggle_ops.time, "sleep", lambda seconds: None)


def test_a_dropped_stream_is_followed_until_kaggle_says_the_run_ended():
    api = FakeApi(
        connections=[(["a", "b"], None), (["a", "b", "c"], requests.ConnectionError()), (["a", "b", "c", "d"], None)],
        statuses=["RUNNING", "RUNNING", "COMPLETE"],
    )
    assert list(kaggle_ops.log_lines(api, "alice/kagllm-server")) == ["a", "b", "c", "d"]  # each line once


def test_a_failed_status_check_does_not_end_the_run():
    # The user's own network blipped: that says nothing about the run, so keep following it.
    api = FakeApi(connections=[(["a"], None), (["a", "b"], None)], statuses=[requests.ConnectionError(), "ERROR"])
    assert list(kaggle_ops.log_lines(api, "alice/kagllm-server")) == ["a", "b"]
