"""Context size: auto (llama.cpp fits it to the model and the GPUs' free memory) unless the user pins one."""
import ast
import json
import re

from rich.console import Console

from kagllm import notebook, ui
from kagllm.monitor import Snapshot


def server_args(context):
    namespace = {}
    exec(notebook.SERVER_ARGS_SNIPPET, namespace)
    return namespace["server_args"](context)


def test_auto_context_lets_llama_cpp_fit_everything():
    args = server_args(0)
    assert args[args.index("--fit") + 1] == "on"
    assert int(args[args.index("--fit-ctx") + 1]) >= 16384  # agents need room for their instructions
    # --fit only adjusts arguments the user did not set, so none of these may be passed:
    for flag in ("--ctx-size", "--n-gpu-layers", "--tensor-split", "--split-mode"):
        assert flag not in args


def test_pinned_context_keeps_the_fixed_two_gpu_layout():
    args = server_args(16384)
    assert args[args.index("--ctx-size") + 1] == "16384"
    assert args[args.index("--n-gpu-layers") + 1] == "all" and args[args.index("--tensor-split") + 1] == "1,1"
    assert "--fit-ctx" not in args


def test_server_cell_uses_the_snippet_and_relays_server_log_lines():
    cells = ["".join(c["source"]) for c in json.loads(notebook.build("r", "f.gguf", "n", 0, 1.0))["cells"]]
    server = next(c for c in cells if "[kagllm] stage server" in c)
    ast.parse(server)
    assert "server_args(CONTEXT)" in server and "[llama] " in server
    assert "CONTEXT = 0" in cells[0]


def test_important_server_log_lines_are_relayed_and_chatter_is_not():
    pattern = re.compile(notebook.SERVER_LOG_PATTERN, re.I)
    assert pattern.search("srv  send_error: task id = 5, error: the request exceeds the available context size")
    assert pattern.search("llama_params_fit: context size reduced from 262144 to 81920")
    assert pattern.search("ggml_cuda: out of memory")
    assert not pattern.search("slot launch_slot_: id  0 | task 12 | processing task")


def test_dashboard_says_auto_until_the_server_reports_its_context():
    console = Console(record=True, width=120)
    run = {"url": None, "model": "m", "ctx": 0, "started": 1.0, "hours": 8.0}
    console.print(ui.dashboard("p", "alice", run, Snapshot(status="RUNNING")))
    text = console.export_text()
    assert "auto context" in text and "0 context" not in text
