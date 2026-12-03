import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Never touch the real ~/.kagllm or ~/.qwen."""
    monkeypatch.setenv("KAGLLM_HOME", str(tmp_path / "kagllm"))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    return tmp_path
