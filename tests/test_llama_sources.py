"""Run the notebook's llama.cpp cell with fake Hugging Face / subprocess to check where llama.cpp comes from."""
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

import pytest

from kagllm import hf_ops, notebook

CUDA = "13.0.88"
CACHE_FILE = f"llama-server-cuda{CUDA}-sm75.tar.gz"


def make_tarball(path: Path, build_info: str | None = None) -> bytes:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in [("bin/llama-server", b"binary"), *([("bin/BUILD_INFO.txt", build_info.encode())] if build_info else [])]:
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    return path.read_bytes()


class World:
    """Fake HF repos + subprocess, recording what the cell did."""

    def __init__(self, tmp: Path, private: bool, public: bool, public_sha: str | None = None):
        self.tmp, self.calls, self.uploads = tmp, [], []
        self.files = {}
        blob = make_tarball(tmp / "src.tar.gz")
        if private:
            self.files[("me/kaggle-llama-cache", CACHE_FILE)] = blob
        if public:
            self.files[("kagllm/public", CACHE_FILE)] = blob
            sha = public_sha or hashlib.sha256(blob).hexdigest()
            self.files[("kagllm/public", "manifest.json")] = json.dumps({"builds": {CACHE_FILE: {"sha256": sha}}}).encode()

    def namespace(self, use_public: bool, llama_from: str) -> dict:
        world = self

        class FakeHfApi:
            def __init__(self, token):
                pass

            def whoami(self):
                return {"name": "me"}

            def create_repo(self, *a, **k):
                pass

            def file_exists(self, repo, name):
                return (repo, name) in world.files

            def upload_file(self, path_or_fileobj, path_in_repo, repo_id):
                world.uploads.append((repo_id, path_in_repo))

        def fake_download(repo_id, filename, local_dir, **kw):
            path = Path(local_dir) / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(world.files[(repo_id, filename)])
            return str(path)

        class FakeSubprocess:
            @staticmethod
            def check_output(cmd, text=True):
                return f"Cuda compilation tools, release 13.0, V{CUDA}" if cmd[0] == "nvcc" else "abc1234\n"

            @staticmethod
            def run(cmd, check=True):
                world.calls.append(cmd[0] if cmd[0] != "tar" else f"tar {cmd[1]}")
                if cmd[0] == "tar" and cmd[1] == "-xzf":
                    with tarfile.open(cmd[2]) as tar:
                        tar.extractall(cmd[4])
                if cmd[:2] == ["cmake", "--build"]:
                    (world.tmp / "root/llama.cpp/build/bin").mkdir(parents=True, exist_ok=True)
                    (world.tmp / "root/llama.cpp/build/bin/llama-server").write_bytes(b"built")
                if cmd[0] == "tar" and cmd[1] == "-czf":
                    Path(cmd[2]).write_bytes(b"tarball")

        return {
            "ROOT": self.tmp / "root", "HF_TOKEN": "t", "os": os, "json": json, "Path": Path,
            "subprocess": FakeSubprocess, "hf_hub_download": fake_download,
            "api": FakeHfApi("t"), "CACHE_REPO": "me/kaggle-llama-cache",  # made by the stop-watcher cell
            "USE_PUBLIC_CACHE": use_public, "PUBLIC_CACHE_REPO": "kagllm/public", "LLAMA_FROM": llama_from,
        }

    def run(self, use_public=True, llama_from="auto", capsys=None) -> str:
        source = notebook.LLAMA_CELL.replace("from huggingface_hub import HfApi, hf_hub_download\n", "")
        exec(source, self.namespace(use_public, llama_from))
        return capsys.readouterr().out if capsys else ""


def test_private_cache_wins(tmp_path, capsys):
    out = World(tmp_path, private=True, public=True).run(capsys=capsys)
    assert "restoring from your cache" in out


def test_public_cache_used_when_private_missing(tmp_path, capsys):
    world = World(tmp_path, private=False, public=True)
    out = world.run(capsys=capsys)
    assert "from the kagllm public cache" in out
    assert "cmake" not in world.calls and world.uploads == []


def test_public_cache_with_bad_checksum_is_refused(tmp_path):
    with pytest.raises(AssertionError, match="checksum"):
        World(tmp_path, private=False, public=True, public_sha="0" * 64).run()


def test_builds_and_caches_privately_when_nothing_cached(tmp_path, capsys):
    world = World(tmp_path, private=False, public=False)
    out = world.run(capsys=capsys)
    assert "building for CUDA 13.0.88" in out
    assert "cmake" in world.calls and world.uploads == [("me/kaggle-llama-cache", CACHE_FILE)]
    assert "llama.cpp abc1234" in (tmp_path / "root/llama.cpp/build/bin/BUILD_INFO.txt").read_text()


def test_opting_out_of_public_cache_builds_instead(tmp_path, capsys):
    out = World(tmp_path, private=False, public=True).run(use_public=False, capsys=capsys)
    assert "building" in out


def test_forced_sources(tmp_path, capsys):
    out = World(tmp_path, private=True, public=True).run(llama_from="public", capsys=capsys)
    assert "public cache" in out
    with pytest.raises(RuntimeError, match="No llama.cpp build"):
        World(tmp_path, private=True, public=False).run(llama_from="public")


def test_build_info_read_from_tarball(tmp_path):
    with_info = tmp_path / "a.tar.gz"
    make_tarball(with_info, "llama.cpp abc1234\nCUDA 13.0.88\nsm_75\n")
    assert hf_ops.build_info(with_info) == {"llama_cpp_commit": "abc1234", "cuda": "13.0.88"}
    without = tmp_path / "b.tar.gz"
    make_tarball(without)
    assert hf_ops.build_info(without) == {}


def test_settings_cell_rejects_unknown_source():
    with pytest.raises(ValueError):
        notebook.build("r", "f.gguf", "n", 8192, 1.0, llama_from="nope")


def test_public_readme_lists_builds_and_flags():
    from kagllm.cli import public_cache_readme

    text = public_cache_readme({CACHE_FILE: {"cuda": CUDA, "llama_cpp_commit": "ed2153e", "sha256": "ab" * 32}})
    assert CACHE_FILE in text and "ed2153e" in text and "-DCMAKE_CUDA_ARCHITECTURES=75" in text
