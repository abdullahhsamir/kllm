"""Render the README screenshot (dashboard + deploy checklist) with neutral sample values.

Run: uv run python scripts/render_preview.py   ->  docs/preview.svg
"""
import time
from pathlib import Path

from rich.console import Console
from rich.terminal_theme import MONOKAI

from kagllm import ui
from kagllm.monitor import Snapshot

console = Console(record=True, width=100, force_terminal=True, color_system="truecolor")

run = {"url": "https://your-tunnel.ngrok-free.app/v1", "model": "qwen3.8-27b-ud-q4_k_xl", "ctx": 32768,
       "started": time.time() - 2770, "hours": 8.0}
snap = Snapshot(status="RUNNING", gpus_at=time.time() - 6, url_ok=True, latency_ms=412, gpus=[
    {"index": 0, "util": 64.0, "mem_used": 9120.0, "mem_total": 15360.0, "temp": 61.0},
    {"index": 1, "util": 58.0, "mem_used": 10480.0, "mem_total": 15360.0, "temp": 58.0},
])
console.print(ui.dashboard("personal", "your-kaggle-user", run, snap))
console.print()

steps = ui.Checklist()
steps.skip("strata")
now = time.monotonic()
for key, detail, took in [
    ("account", "your-kaggle-user", 0), ("model", "Qwen3.8-27B-UD-Q4_K_XL.gguf · 17.7 GB", 1), ("tokens", "up to date", 0),
    ("run", "kagllm-server version 2", 4), ("queue", "", 31), ("setup", "", 44), ("llama", "restoring from your cache", 9),
]:
    steps.done(key, detail)
    steps.started[key], steps.finished[key] = now - took, now
steps.start("download", "Qwen3.8-27B-UD-Q4_K_XL.gguf")
steps.started["download"] = now - 71
console.print(steps)

out = Path(__file__).resolve().parent.parent / "docs" / "preview.svg"
console.save_svg(str(out), title="kagllm", theme=MONOKAI)  # the default export theme turns "green" olive
print("wrote", out)
