from rich.console import Console

from kagllm import ui


def test_checklist_advance_marks_earlier_steps_done():
    steps = ui.Checklist()
    steps.done("account", "alice")
    steps.start("queue")
    steps.advance_to("download", "model.gguf")
    assert steps.state["queue"] == "done"
    assert steps.state["setup"] == "done" and steps.state["llama"] == "done"
    assert steps.state["download"] == "running" and steps.detail["download"] == "model.gguf"
    assert steps.state["server"] == "pending"
    assert steps.current() == "download"


def test_checklist_skips_the_engine_this_run_does_not_use():
    steps = ui.Checklist()
    steps.skip("llama")
    assert "llama" not in steps.keys and "strata" in steps.keys
    steps.done("account", "alice")
    steps.start("setup")
    steps.advance_to("download")
    assert steps.state["strata"] == "done" and steps.current() == "download"
    text = render(steps)
    assert "Strata engine" in text and "llama.cpp" not in text  # the skipped row disappears


def render(renderable) -> str:
    console = Console(record=True, width=120)
    console.print(renderable)
    return console.export_text()


def test_dashboard_running_with_gpus():
    import time

    from kagllm.monitor import Snapshot

    run = {"url": "https://u.ngrok-free.app/v1", "model": "qwen", "ctx": 32768, "started": time.time() - 3700, "hours": 8.0}
    snap = Snapshot(
        status="RUNNING",
        gpus=[{"index": 0, "util": 35.0, "mem_used": 8005.0, "mem_total": 15360.0, "temp": 52.0}],
        gpus_at=time.time() - 5,
        url_ok=True,
        latency_ms=240,
    )
    text = render(ui.dashboard("personal", "alice", run, snap))
    assert "running" in text and "up 1:01:" in text and "stops in about 7.0 h" in text
    assert "qwen · 32,768 context" in text
    assert "answering · 240 ms" in text
    assert "GPU 0" in text and "35%" in text and "7.8/15.0 GB" in text and "52°C" in text
    assert "deploy" in text and "accounts" in text and "quit" in text


def test_dashboard_stopped_and_old_server_without_gpu_stats():
    from kagllm.monitor import Snapshot

    stopped = render(ui.dashboard("personal", "alice", {}, Snapshot(status="COMPLETE")))
    assert "stopped" in stopped and "GPU" not in stopped
    old = render(ui.dashboard("personal", "alice", {"url": "https://u/v1", "model": "m", "ctx": 8192}, Snapshot(status="RUNNING")))
    assert "waiting for stats" in old


def test_checklist_and_panels_render():
    console = Console(record=True, width=100)
    steps = ui.Checklist()
    steps.done("account", "alice")
    steps.start("model")
    steps.fail("tokens", "boom")
    console.print(steps)
    console.print(ui.connection_panel("alice", "https://u/v1", "kagllm-key", "gemma", 32768, 7.5))
    text = console.export_text()
    assert "Kaggle account" in text and "alice" in text and "boom" in text
    assert "https://u/v1" in text and "32,768 tokens" in text
