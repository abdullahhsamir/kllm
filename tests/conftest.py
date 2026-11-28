import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Never touch the real ~/.kllm or ~/.qwen."""
    monkeypatch.setenv("KLLM_HOME", str(tmp_path / "kllm"))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    return tmp_path
