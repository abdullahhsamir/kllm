"""The dashboard must reflect the live run, not stale saved state."""
import time

from rich.console import Console

from kagllm import config, ui
from kagllm.monitor import Monitor, Snapshot

OLD_URL = "https://old-dead.ngrok-free.app/v1"
NEW_URL = "https://new-live.ngrok-free.app/v1"


def render(renderable) -> str:
    console = Console(record=True, width=140)
    console.print(renderable)
    return console.export_text()


def make_monitor():
    profile = config.save_profile("p", "alice", "alice-hf", "k", "h", "n", None)
    config.update_profile_state("p", last_run={"url": OLD_URL, "model": "m", "ctx": 8192, "version": 3,
                                               "started": time.time() - 600, "hours": 8.0})
    return Monitor(profile)


def test_log_lines_update_url_gpus_and_stopped():
    mon = make_monitor()
    mon.consume("[kagllm] stage tunnel\n")
    mon.consume(f"Base URL: {NEW_URL}\n")
    mon.consume("[kagllm] gpu 0,10,100,15360,50 | 1,20,200,15360,51\n")
    snap = mon.get()
    assert snap.url == NEW_URL and len(snap.gpus) == 2 and not snap.stopped
    mon.consume("[kagllm] stage stopped\n")
    assert mon.get().stopped


def test_dashboard_prefers_the_live_url_over_saved_one():
    run = {"url": OLD_URL, "model": "m", "ctx": 8192, "started": time.time() - 60, "hours": 8.0}
    text = render(ui.dashboard("p", "alice", run, Snapshot(status="RUNNING", url=NEW_URL)))
    assert NEW_URL in text and OLD_URL not in text


def test_dashboard_shows_starting_when_no_url_yet():
    run = {"url": None, "model": "m", "ctx": 8192, "started": time.time() - 60, "hours": 8.0}
    text = render(ui.dashboard("p", "alice", run, Snapshot(status="RUNNING")))
    assert "starting" in text.lower() and "None" not in text


def test_dashboard_shows_stopping_from_log_or_request():
    started = time.time() - 600
    run = {"url": NEW_URL, "model": "m", "ctx": 8192, "started": started, "hours": 8.0}
    from_log = render(ui.dashboard("p", "alice", run, Snapshot(status="RUNNING", stopped=True)))
    assert "stopping" in from_log
    from_request = render(ui.dashboard("p", "alice", run, Snapshot(status="RUNNING"), stop_requested_at=started + 60))
    assert "stopping" in from_request
    old_request = render(ui.dashboard("p", "alice", run, Snapshot(status="RUNNING"), stop_requested_at=started - 60))
    assert "stopping" not in old_request and "running" in old_request


def test_a_url_found_in_the_log_is_saved_for_status_and_tools():
    from kagllm.cli import _adopt_url

    mon = make_monitor()
    run = {**mon.run, "url": None}
    _adopt_url(mon.profile, run, NEW_URL)
    assert config.profile_state("p")["last_run"]["url"] == NEW_URL


def test_a_stopped_run_that_kaggle_marks_error_shows_as_stopped():
    started = time.time() - 600
    run = {"url": NEW_URL, "model": "m", "ctx": 8192, "started": started, "hours": 8.0}
    text = render(ui.dashboard("p", "alice", run, Snapshot(status="ERROR"), stop_requested_at=started + 60))
    assert "stopped" in text and "failed" not in text
    real_failure = render(ui.dashboard("p", "alice", run, Snapshot(status="ERROR")))
    assert "failed" in real_failure
