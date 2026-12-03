"""`kagllm up` resubmits by itself when a run waits too long in Kaggle's GPU queue, and says the wait is Kaggle's."""
from types import SimpleNamespace

import pytest

from kagllm import cli, kaggle_ops, ui


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def world(monkeypatch):
    clock = Clock()
    w = SimpleNamespace(clock=clock, submits=0, deleted=0, start_after={}, statuses=[])
    monkeypatch.setattr(cli.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(cli.time, "sleep", clock.sleep)

    def submit():
        w.submits += 1
        w.submitted_at = clock.now
        return w.submits, {"version": w.submits}

    def status(api, ref):
        # the run of submit N starts after start_after[N] seconds in the queue (never, if absent)
        wait = w.start_after.get(w.submits)
        return "RUNNING" if wait is not None and clock.now - w.submitted_at >= wait else "QUEUED"

    monkeypatch.setattr(kaggle_ops, "status", status)
    monkeypatch.setattr(kaggle_ops, "delete_notebook", lambda api, ref: setattr(w, "deleted", w.deleted + 1))
    w.submit = submit
    w.profile = SimpleNamespace(kernel_ref="alice/kagllm-server")
    return w


def test_a_quick_start_is_not_resubmitted(world):
    world.start_after = {1: 20}
    steps = ui.Checklist()
    version, run, state = cli._wait_for_gpu(None, world.profile, steps, world.submit, requeue_after=5)
    assert (version, state, world.submits, world.deleted) == (1, "RUNNING", 1, 0)


def test_a_slow_queue_is_cancelled_and_resubmitted(world):
    world.start_after = {2: 30}  # the first submit never starts, the second starts after 30 s
    steps = ui.Checklist()
    version, run, state = cli._wait_for_gpu(None, world.profile, steps, world.submit, requeue_after=5)
    assert (version, state) == (2, "RUNNING")
    assert world.submits == 2 and world.deleted == 1
    assert world.clock.now >= 5 * 60  # it waited the full limit before resubmitting


def test_it_stops_resubmitting_after_the_limit_and_keeps_waiting(world):
    world.start_after = {cli.MAX_SUBMITS: 3600}  # only the last submit ever starts, after an hour
    steps = ui.Checklist()
    version, run, state = cli._wait_for_gpu(None, world.profile, steps, world.submit, requeue_after=5)
    assert world.submits == cli.MAX_SUBMITS and state == "RUNNING"


def test_requeue_can_be_turned_off(world):
    world.start_after = {1: 1800}
    steps = ui.Checklist()
    cli._wait_for_gpu(None, world.profile, steps, world.submit, requeue_after=0)
    assert world.submits == 1 and world.deleted == 0


def test_the_wait_is_attributed_to_kaggle():
    hint = ui.queue_hint(150)
    assert "Kaggle" in hint and "busy" in hint and "Ctrl+C" in hint
    resubmit = ui.queue_hint(10, attempt=2, max_attempts=3)
    assert "Kaggle" in resubmit and "2 of 3" in resubmit
