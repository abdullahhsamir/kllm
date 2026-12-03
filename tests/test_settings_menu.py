"""In `kagllm settings`, Enter on an app must choose it: a checkbox saved without it, which looked like a lost choice."""
from types import SimpleNamespace

from kagllm import agents, cli, config


def test_enter_on_an_app_switches_it_and_done_saves(monkeypatch):
    for app_id, (name, _, configure) in list(agents.APPS.items()):
        monkeypatch.setitem(agents.APPS, app_id, (name, lambda: True, configure))  # every app found on this PC
    answers = iter(["pi", "qwen", "claude", "claude", "done"])  # pi on, qwen off, claude on and off again, Done
    menus = []

    def select(message, choices, default=None):
        menus.append({c.value: c.title for c in choices if isinstance(c, cli.questionary.Choice)})
        return SimpleNamespace(ask=lambda: next(answers))

    monkeypatch.setattr(cli.questionary, "select", select)
    assert config.connected_apps() == ["qwen"]
    cli._settings_menu()
    assert config.connected_apps() == ["pi"]
    assert menus[1]["pi"].startswith("●") and menus[1]["qwen"].startswith("●")  # each menu shows what is on so far
    assert menus[2]["qwen"].startswith("○")
