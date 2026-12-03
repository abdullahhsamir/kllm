import ast
import json

from kagllm import notebook


def build():
    return json.loads(notebook.build("bartowski/Some-GGUF", 'we"ird.gguf', "some-model", 16384, 1795800000.5))


def test_every_hf_call_in_the_notebook_exists_in_the_huggingface_hub_it_installs():
    # huggingface_hub 2.x dropped upload_large_folder, so every Strata cache upload failed on Kaggle unnoticed.
    from huggingface_hub import HfApi

    cells = (notebook.STOP_WATCHER_CELL, notebook.LLAMA_CELL, notebook.STRATA_CELL)
    used = {node.attr for cell in cells for node in ast.walk(ast.parse(cell))
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "api"}
    assert "upload_folder" in used
    assert [name for name in sorted(used) if not hasattr(HfApi, name)] == []
    assert "'huggingface_hub>=2.5,<3'" in notebook.SETUP_CELL  # the major these tests run against


def test_every_cell_is_valid_python():
    for cell in build()["cells"]:
        ast.parse("".join(cell["source"]))


def test_settings_cell_holds_the_model_choice():
    namespace = {}
    exec("".join(build()["cells"][0]["source"]), namespace)
    assert namespace["MODEL_REPO"] == "bartowski/Some-GGUF"
    assert namespace["MODEL_FILE"] == 'we"ird.gguf'
    assert namespace["MODEL_NAME"] == "some-model"
    assert namespace["CONTEXT"] == 16384
    assert namespace["DEPLOYED_AT"] == 1795800000.5


def test_each_progress_stage_is_announced_in_order():
    source = "".join("".join(c["source"]) for c in build()["cells"])
    positions = [source.index(f"[kagllm] stage {stage}") for stage in ("setup", "llama", "download", "server", "tunnel", "ready")]
    assert positions == sorted(positions)
    assert 'print("Base URL:", BASE_URL' in source


def test_tokens_come_from_the_dataset_not_the_source():
    source = "".join("".join(c["source"]) for c in build()["cells"])
    assert "kagllm-secrets.json" in source
    assert "UserSecretsClient" not in source


def test_keep_alive_reports_gpu_stats_in_the_parsed_format():
    source = "".join(build()["cells"][-1]["source"])
    assert 'print("[kagllm] gpu "' in source
    assert "index,utilization.gpu,memory.used,memory.total,temperature.gpu" in source


def test_parse_gpu_lines():
    gpus = notebook.parse_gpus("[kagllm] gpu 0,35,8005,15360,52 | 1,40,9205,15360,50\n")
    assert gpus == [
        {"index": 0, "util": 35.0, "mem_used": 8005.0, "mem_total": 15360.0, "temp": 52.0},
        {"index": 1, "util": 40.0, "mem_used": 9205.0, "mem_total": 15360.0, "temp": 50.0},
    ]
    assert notebook.parse_gpus('{"data":"[kagllm] gpu 0,1,2,3,4\\n"}')[0]["temp"] == 4.0
    assert notebook.parse_gpus("[kagllm] gpu 0,35,8005") is None  # truncated line
    assert notebook.parse_gpus("[kagllm] stage ready") is None


def test_parse_stage_and_url_from_log_lines():
    assert notebook.parse_stage("[kagllm] stage llama restoring from cache\n") == ("llama", "restoring from cache")
    assert notebook.parse_stage('{"data": "[kagllm] stage setup\\n"}') == ("setup", "")
    assert notebook.parse_stage("[kagllm] stage download Qwen-Q4_K_M.gguf") == ("download", "Qwen-Q4_K_M.gguf")
    assert notebook.parse_stage("Model downloaded: /tmp/x") is None
    assert notebook.parse_url("Base URL: https://abc.ngrok-free.app/v1\n") == "https://abc.ngrok-free.app/v1"
    assert notebook.parse_url('{"data":"Base URL: https://a.ngrok-free.app/v1\\n"}') == "https://a.ngrok-free.app/v1"
    assert notebook.parse_url("Model: x") is None
