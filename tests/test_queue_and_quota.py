"""Queue hints while Kaggle has no free GPU, and the weekly GPU-hours readout."""
import contextlib
import datetime as dt
import time
from types import SimpleNamespace

from rich.console import Console

from kagllm import kaggle_ops, ui
from kagllm.monitor import Snapshot


def render(renderable) -> str:
    console = Console(record=True, width=140)
    console.print(renderable)
    return console.export_text()


def test_queue_hint_appears_after_a_couple_of_minutes():
    assert ui.queue_hint(30) == ""
    hint = ui.queue_hint(150)
    assert "busy" in hint and "Ctrl+C" in hint


def test_gpu_quota_is_read_from_the_kaggle_api():
    stats = SimpleNamespace(
        quota_refresh_time=dt.datetime(2026, 12, 5),
        gpu_quota=SimpleNamespace(time_used=dt.timedelta(seconds=8043), total_time_allowed=dt.timedelta(hours=30)),
    )
    client = SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(
        get_accelerator_quota_statistics=lambda request: stats)))
    api = SimpleNamespace(build_kaggle_client=lambda: contextlib.nullcontext(client))
    quota = kaggle_ops.gpu_quota(api)
    assert round(quota["used_h"], 1) == 2.2 and quota["total_h"] == 30 and quota["resets"] == dt.datetime(2026, 12, 5)


def test_dashboard_shows_gpu_hours_and_queue_time():
    started = time.time() - 300
    run = {"url": None, "model": "m", "ctx": 8192, "started": started, "hours": 8.0}
    quota = {"used_h": 2.2, "total_h": 30.0, "resets": dt.datetime(2026, 12, 5)}
    text = render(ui.dashboard("p", "alice", run, Snapshot(status="QUEUED", quota=quota)))
    assert "2.2 of 30 h used this week" in text and "Dec 05" in text
    assert "waiting for a GPU" in text and "5:0" in text  # queued for ~5:00
    assert "busy" in text
