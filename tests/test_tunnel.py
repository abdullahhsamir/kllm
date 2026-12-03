"""The ngrok tunnel: a fixed domain must reach ngrok in the form pyngrok 9 sends, and never cost the run."""
import sys
import types
from types import SimpleNamespace

from kagllm import cli, notebook


class PyngrokError(Exception):
    pass


class FakeNgrok:
    def __init__(self, refuse_domain):
        self.calls = []
        self.refuse_domain = refuse_domain

    def set_auth_token(self, token):
        pass

    def connect(self, **options):
        self.calls.append(options)
        if self.refuse_domain and "url" in options:
            raise PyngrokError("API returned 400: invalid endpoint configuration")
        return SimpleNamespace(public_url=options.get("url", "https://random.ngrok-free.app"))


def run_tunnel_cell(monkeypatch, domain, refuse_domain=False):
    ngrok = FakeNgrok(refuse_domain)
    exception = types.ModuleType("pyngrok.exception")
    exception.PyngrokError = PyngrokError
    package = types.ModuleType("pyngrok")
    package.ngrok, package.exception = ngrok, exception
    monkeypatch.setitem(sys.modules, "pyngrok", package)
    monkeypatch.setitem(sys.modules, "pyngrok.exception", exception)
    printed = []
    namespace = {
        "NGROK_TOKEN": "t", "NGROK_DOMAIN": domain, "PORT": 8000, "LOCAL_URL": "http://127.0.0.1:8000",
        "requests": SimpleNamespace(get=lambda *a, **k: SimpleNamespace(status_code=401)),
        "print": lambda *args, **kwargs: printed.append(" ".join(map(str, args))),
    }
    exec(notebook.TUNNEL_CELL, namespace)
    return ngrok.calls, namespace["BASE_URL"], printed


def test_a_fixed_domain_is_asked_for_as_a_url(monkeypatch):
    # pyngrok 9 uses ngrok's v3 endpoints API, which refuses a `domain` field.
    calls, base_url, _ = run_tunnel_cell(monkeypatch, "me.ngrok-free.app")
    assert calls == [{"addr": 8000, "proto": "http", "url": "https://me.ngrok-free.app"}]
    assert base_url == "https://me.ngrok-free.app/v1"


def test_no_domain_gets_a_random_url(monkeypatch):
    calls, base_url, _ = run_tunnel_cell(monkeypatch, None)
    assert calls == [{"addr": 8000, "proto": "http"}]
    assert base_url == "https://random.ngrok-free.app/v1"


def test_a_refused_domain_falls_back_to_a_random_url(monkeypatch):
    # The model took many minutes to load; a domain ngrok won't give must not end the run.
    calls, base_url, printed = run_tunnel_cell(monkeypatch, "not-mine.ngrok-free.app", refuse_domain=True)
    assert calls[1] == {"addr": 8000, "proto": "http"}
    assert base_url == "https://random.ngrok-free.app/v1"
    assert any("not-mine.ngrok-free.app" in line and "random URL" in line for line in printed)


def test_the_notebook_installs_the_pyngrok_it_was_written_for():
    assert "'pyngrok>=9,<10'" in notebook.SETUP_CELL  # a new major changed the ngrok API once already


def test_setup_wants_the_full_ngrok_domain():
    assert cli._ngrok_domain_problem("personal-kagllm") is not True  # a bare name: the message to show
    assert cli._ngrok_domain_problem("") is True  # skipping is fine
    assert cli._ngrok_domain_problem("https://me.ngrok-free.app/") is True
    assert cli._bare_domain(" https://me.ngrok-free.app/ ") == "me.ngrok-free.app"
