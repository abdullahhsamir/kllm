import ast
import builtins
import json
import re
import types

from kagllm import cli, hf_ops, notebook, strata


class Picked:
    """Stands in for a questionary menu the test answers."""

    def __init__(self, value):
        self._value = value

    def ask(self):
        return self._value


def menu_for(monkeypatch, repo: str, files: list[hf_ops.GGUF]) -> list:
    """The choices _pick_file builds for a fake repo listing."""
    captured = []
    monkeypatch.setattr(hf_ops, "list_gguf", lambda repo, token: files)
    monkeypatch.setattr(cli.questionary, "select", lambda title, choices: captured.append(choices) or Picked(choices[0]))
    cli._pick_file(repo, "hf-token")
    return captured[0]


def test_a_catalog_repo_is_routed_to_strata():
    repo = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF"
    assert strata.find_repo(repo) is strata.STRATA_MODELS[0]
    assert cli._engine(repo) == strata.STRATA


def test_models_that_fit_never_switch_engines():
    assert cli._engine("unsloth/Qwen3.8-27B-GGUF") == strata.LLAMA
    assert cli._engine("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF") == strata.STRATA


def test_strata_files_are_offered_as_strata_runs(monkeypatch):
    parts = [
        hf_ops.GGUF("IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf", 29_600_000_000),
        hf_ops.GGUF("IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf", 28_800_000_000),
    ]
    choices = menu_for(monkeypatch, "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF", parts)
    assert len(choices) == 2 and all(not c.disabled for c in choices)  # split and too big, yet selectable
    assert all("→ runs with Strata" in c.title for c in choices)


def test_a_big_file_outside_the_catalog_says_why_it_is_disabled(monkeypatch):
    files = [hf_ops.GGUF("model-Q4_K_M.gguf", 17_000_000_000), hf_ops.GGUF("model-Q8_0.gguf", 40_000_000_000)]
    choices = menu_for(monkeypatch, "unsloth/Qwen3.8-27B-GGUF", files)
    disabled = [c for c in choices if c.disabled]
    assert [c.value.file for c in disabled] == ["model-Q8_0.gguf"]
    assert disabled[0].disabled == "too big for 2× T4, and kagllm's Strata list doesn't have it"


def strata_cells() -> list[str]:
    entry = strata.STRATA_MODELS[0]
    return ["".join(cell["source"]) for cell in json.loads(
        notebook.build_strata(entry.family, entry.model, "qwen3.8-flash-next-coder-iq1_m", entry.context,
                             entry.retry_context, 1795800000.5, entry.raw)
    )["cells"]]


def test_every_strata_cell_is_valid_python():
    for cell in strata_cells():
        ast.parse(cell)


def test_every_name_a_strata_cell_reads_is_assigned_somewhere():
    # The cells only run on Kaggle, so a name nobody assigns (ENGINE_VERSION was one) would only fail there.
    nodes = [node for cell in strata_cells() for node in ast.walk(ast.parse(cell))]
    bound = set(dir(builtins))
    for node in nodes:
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.alias):
            bound.add((node.asname or node.name).split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    read = {node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    assert read - bound == set()


def test_the_engine_version_is_one_folder_name():
    # drop_old_keys reads the model from strata/<version>/<model>/..., so the version must not add a "/".
    engine = next(c for c in strata_cells() if "restore_cache" in c)
    line = [line for line in engine.splitlines() if line.startswith("ENGINE_VERSION =")][0].split("  #")[0]
    namespace = {"re": re, "ENGINE": "strata 0.4.2 (cuda 12.4/sm75)"}
    exec(line, namespace)
    assert re.fullmatch(r"[\w.-]+", namespace["ENGINE_VERSION"])


def test_strata_reuses_every_other_cell_unchanged():
    cells = strata_cells()
    for shared in (notebook.SETUP_CELL, notebook.SECRETS_CELL, notebook.STOP_WATCHER_CELL, notebook.TUNNEL_CELL,
                   notebook.KEEP_ALIVE_CELL):
        assert shared in cells
    for llama_only in (notebook.LLAMA_CELL, notebook.MODEL_CELL, notebook.SERVER_CELL):
        assert llama_only not in cells
    assert "--cache-type-k" not in "".join(cells)  # no llama.cpp options in a Strata run


def test_the_launch_command_is_the_one_that_worked():
    source = next(cell for cell in strata_cells() if "launch_args" in cell)
    for flag in ("'--family', FAMILY", "'--model', MODEL_ID", "'--yes'", "'--no-tui'", "'--gpu', '0,1'",
                 "'--vision', 'off'", "'--port', str(PORT)", "'--api-key-env', 'STRATA_KEY'",
                 "'--data-dir', str(DATA)", "'--context', context"):
        assert flag in source
    assert "os.environ['STRATA_KEY'] = API_KEY" in source and "'/tmp/strata-data'" in source
    assert "curl -fsSL --connect-timeout 15 --max-time 120 " in source  # the install line is wrapped in the cell
    assert "https://github.com/Niko1221/Strata/releases/latest/download/install.sh" in source
    assert "/root/.local/bin" in source
    assert "'--stop'" in source and "launch(RETRY_CONTEXT)" in source  # stop, then retry at the smaller context


def test_strata_announces_its_stages_once_and_skips_progress_spam():
    for line, stage in (
        ("Downloading the model files (58.4 GB)", "download"),
        ("Packing the experts into one file for low-memory mode", "download"),
        ("Preparing the draft layer", "download"),
        ("Starting the engine", "server"),
        ("Strata is serving.", "server"),
    ):
        assert [s for p, s in notebook.STRATA_STAGES if re.search(p, line, re.I)] == [stage]
    for spam in ("Reading 12.3 GB/58.4 GB", "checking experts 21%", "still working (eta 4m)"):
        assert re.search(notebook.STRATA_PROGRESS, spam, re.I)


def test_download_progress_reaches_the_cli_every_30_seconds():
    cell = next(c for c in strata_cells() if "def relay" in c)
    printed, clock = [], [0.0]
    namespace = {"re": re, "time": types.SimpleNamespace(monotonic=lambda: clock[0]),
                 "print": lambda text, flush=False: printed.append(text)}
    exec(cell[cell.index("_STAGES = "):cell.index("def launch_args")], namespace)
    for at, line in (
        (0, "Downloading the model files: 1.9 of 58.4 GB"),
        (10, "Downloading the model files: 9.0 of 58.4 GB"),  # too soon after the last one
        (31, "Downloading the model files: 20.4 of 58.4 GB"),
        (35, "Packing the experts into one file"),  # a new kind of line shows right away
        (40, "Starting the engine"),
        (75, "Downloading the model files: 58.4 of 58.4 GB"),  # never step back to a finished stage
    ):
        clock[0] = at
        namespace["relay"](line)
    assert printed == [
        "[kagllm] stage download Downloading the model files: 1.9 of 58.4 GB",
        "[kagllm] stage download Downloading the model files: 20.4 of 58.4 GB",
        "[kagllm] stage download Packing the experts into one file",
        "[kagllm] stage server Starting the engine",
    ]


def test_the_data_folder_is_listed_for_the_cache():
    source = next(cell for cell in strata_cells() if "class StrataServer" in cell)
    assert "[strata] data" in source and "DATA.rglob" in source


def test_prepared_files_are_restored_before_launching():
    engine = next(c for c in strata_cells() if "restore_cache" in c)
    assert "CACHE_KEY = f'strata/{ENGINE_VERSION}/{MODEL_PART}'" in engine  # a new engine version means a new folder
    assert engine.index("restore_cache()") < engine.index("launch(CONTEXT)")


def test_prepared_files_from_older_engine_versions_are_dropped():
    # Otherwise every Strata update leaves another copy of tens of GB on your 100 GB private quota.
    engine = next(c for c in strata_cells() if "restore_cache" in c)
    assert "MODEL_PART = f'{FAMILY}-{MODEL_ID}-sm75'" in engine
    assert "def drop_old_keys():" in engine and "api.delete_file" in engine


def test_the_cache_is_saved_in_the_background_after_serving():
    engine = next(c for c in strata_cells() if "restore_cache" in c)
    assert engine.index("[strata] data") < engine.index("save_cache, daemon")  # serving first, then a thread
    assert "api.upload_folder" in engine and "os.symlink" in engine
    assert "except Exception" in engine  # a failed upload must never end the run
    assert "MAX_CACHE_GB" in engine  # a free HF account only gets 100 GB of private storage


def test_the_repo_s_own_files_are_not_cached():
    engine = next(c for c in strata_cells() if "restore_cache" in c)
    pattern = [line for line in engine.splitlines() if line.startswith("RAW = re.compile")][0].split("  #")[0]
    namespace = {"re": re}
    exec(pattern, namespace)
    search = namespace["RAW"].search
    assert search("Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf")  # 58.4 GB raw weights: HF serves them faster
    assert search("mmproj-Qwen3.8-Flash-Next-BF16.gguf")  # the picture reader, not used with --vision off
    assert search("experts-packed.bin") is None  # the ~4 min packing result: worth caching
    assert search("draft/mtp-draft-layer.bin") is None  # the ~8 min draft layer: worth caching


def test_the_server_stand_in_matches_the_tunnel_and_keep_alive_cells():
    cell = next(c for c in strata_cells() if "class StrataServer" in c)
    source = cell[cell.index("class StrataServer"):]
    stopped = []
    answering = iter([True] + [False] * 6).__next__
    namespace = {
        "STRATA": "/root/.local/bin/strata",
        "PORT": 8000,
        "MODEL_NAME": "m",
        "serving": answering,
        "subprocess": types.SimpleNamespace(run=lambda cmd, **kw: stopped.append(cmd)),
    }
    exec(source, namespace)
    server = namespace["server"]
    assert server.poll() is None  # serving
    assert [server.poll() for _ in range(3)] == [None, None, None]  # three failed checks are tolerated
    assert server.poll() == 1  # the fourth ends the keep-alive loop
    server.terminate()
    assert stopped == [["/root/.local/bin/strata", "launch", "--stop"]]
    assert namespace["LOCAL_URL"] == "http://127.0.0.1:8000"
