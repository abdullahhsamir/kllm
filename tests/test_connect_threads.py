"""Connecting to Kaggle from several threads must never leave the screen output swapped away.

kaggle_ops.connect() silences the Kaggle SDK by swapping sys.stdout, which is process-wide. Two threads
doing that at once used to restore each other's dummy buffer, so the dashboard drew into nothing.
"""
import importlib
import sys
import threading
import time

from kagllm import config, kaggle_ops

# Not `import kaggle.api.kaggle_api_extended`: the kaggle package's own `api` variable hides that subpackage.
ext = importlib.import_module("kaggle.api.kaggle_api_extended")
from kagllm.monitor import Monitor


class SlowFakeApi:
    CONFIG_NAME_AUTH_METHOD = "auth_method"
    CONFIG_NAME_USER = "username"

    def __init__(self):
        self.config_values = {}

    def authenticate(self):
        time.sleep(0.1 if threading.current_thread().name == "fast" else 0.4)
        self.config_values["auth_method"] = str(ext.AuthMethod.ACCESS_TOKEN)


def test_overlapping_connects_restore_the_real_stdout(monkeypatch):
    monkeypatch.setattr(ext, "KaggleApi", SlowFakeApi)
    before = sys.stdout
    fast = threading.Thread(target=kaggle_ops.connect, args=("t",), name="fast")
    slow = threading.Thread(target=kaggle_ops.connect, args=("t",), name="slow")
    fast.start()
    time.sleep(0.05)  # slow enters while fast is still inside; fast leaves first: the bad order
    slow.start()
    fast.join()
    slow.join()
    assert sys.stdout is before


def test_monitor_uses_the_given_connection_instead_of_connecting_in_threads(monkeypatch):
    def no_connect(token):
        raise AssertionError("monitor threads must not connect on their own")

    monkeypatch.setattr(kaggle_ops, "connect", no_connect)
    monkeypatch.setattr(kaggle_ops, "status", lambda api, ref: "COMPLETE")
    monkeypatch.setattr(kaggle_ops, "log_lines", lambda api, ref: iter(["[kagllm] stage stopped\n"]))
    profile = config.save_profile("p", "alice", "alice-hf", "k", "h", "n", None)
    mon = Monitor(profile, api=object()).start()
    time.sleep(0.5)
    mon.stop()
    snap = mon.get()
    assert snap.status == "COMPLETE" and snap.error is None
