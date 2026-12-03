"""The notebook's stop watcher: `kagllm down` must end a run at any stage, not only once it's serving."""
from pathlib import Path

from kagllm import notebook

DEPLOYED_AT = 1000.0


class FakeServer:
    def __init__(self):
        self.terminated = False

    def poll(self):
        return 0 if self.terminated else None

    def terminate(self):
        self.terminated = True


class FakeOs:
    def __init__(self):
        self.exit_code = None
        self.environ = {}

    def _exit(self, code):
        self.exit_code = code


def load_watcher(tmp_path, stop_time=None, broken=False):
    """Exec the watcher cell with fake HF; returns its namespace (the thread is not started)."""

    class FakeHfApi:
        def __init__(self, token):
            pass

        def whoami(self):
            return {"name": "me"}

        def create_repo(self, *a, **k):
            pass

        def file_exists(self, repo, name):
            if broken:
                raise ConnectionError("network blip")
            return stop_time is not None and (repo, name) == ("me/kaggle-llama-cache", "kagllm-stop.txt")

    def fake_download(repo_id, filename, force_download, local_dir):
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(stop_time))
        return str(path)

    class FakeThreading:
        class Thread:
            def __init__(self, target, daemon):
                pass

            def start(self):
                pass

    source = notebook.STOP_WATCHER_CELL
    for line in ("import threading\n", "from huggingface_hub import HfApi, hf_hub_download\n"):
        source = source.replace(line, "")
    import time

    namespace = {
        "HF_TOKEN": "t", "ROOT": tmp_path, "DEPLOYED_AT": DEPLOYED_AT, "Path": Path, "time": time,
        "os": FakeOs(), "HfApi": FakeHfApi, "hf_hub_download": fake_download, "threading": FakeThreading,
    }
    exec(source, namespace)
    return namespace


def test_stop_while_loading_ends_the_run_at_once(tmp_path, capsys):
    ns = load_watcher(tmp_path, stop_time=DEPLOYED_AT + 60)
    ns["server"] = FakeServer()  # llama-server started but still loading
    assert ns["stop_requested"]() is True
    ns["stop_now"]()
    assert ns["server"].terminated
    assert ns["os"].exit_code == 0
    assert "[kagllm] stage stopped" in capsys.readouterr().out


def test_stop_while_downloading_with_no_server_yet(tmp_path):
    ns = load_watcher(tmp_path, stop_time=DEPLOYED_AT + 60)
    ns["stop_now"]()
    assert ns["os"].exit_code == 0


def test_stop_when_serving_shuts_down_cleanly(tmp_path):
    ns = load_watcher(tmp_path, stop_time=DEPLOYED_AT + 60)
    ns["server"] = FakeServer()
    ns["READY"] = True  # the keep-alive cell is running; it ends normally once the server exits
    ns["stop_now"]()
    assert ns["server"].terminated
    assert ns["os"].exit_code is None


def test_old_stop_signal_and_no_signal_are_ignored(tmp_path):
    assert load_watcher(tmp_path, stop_time=DEPLOYED_AT - 5)["stop_requested"]() is False
    assert load_watcher(tmp_path, stop_time=None)["stop_requested"]() is False


def test_network_errors_never_crash_the_run(tmp_path):
    assert load_watcher(tmp_path, stop_time=DEPLOYED_AT + 60, broken=True)["stop_requested"]() is False


def test_watcher_starts_before_any_long_step():
    import json

    cells = ["".join(c["source"]) for c in json.loads(notebook.build("r", "f.gguf", "n", 8192, 1.0))["cells"]]
    watcher = next(i for i, c in enumerate(cells) if "watch_for_stop" in c)
    llama = next(i for i, c in enumerate(cells) if "[kagllm] stage llama" in c)
    download = next(i for i, c in enumerate(cells) if "[kagllm] stage download" in c)
    assert watcher < llama < download
    keep_alive = cells[-1]
    assert "READY = True" in keep_alive and "kagllm-stop.txt" not in keep_alive  # one stop mechanism: the watcher
