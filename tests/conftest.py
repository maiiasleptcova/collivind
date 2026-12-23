import os
from pathlib import Path

import pytest

# Resolved before the home is redirected, so a downloaded model is still found.
os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))


@pytest.fixture(autouse=True)
def _temp_home(monkeypatch, tmp_path_factory):
    """Tests must never touch the developer's live ~/.collivind. Tests that
    set their own HOME still win: they run after this."""
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))


@pytest.fixture(autouse=True)
def _no_embed_daemon(monkeypatch):
    """Never spawn a resident embedding daemon from a test; the daemon's own
    tests opt back in."""
    monkeypatch.setenv("COLLIVIND_EMBED_DAEMON", "0")


@pytest.fixture(autouse=True)
def _no_live_copilot_home(monkeypatch):
    """COPILOT_HOME overrides Path.home() for Copilot paths; a value set on
    the developer's machine would point tests at live config."""
    monkeypatch.delenv("COPILOT_HOME", raising=False)


@pytest.fixture(autouse=True)
def _pinned_project(monkeypatch):
    """Tests run inside this git checkout; without a pin every unlabelled call
    would resolve to the repo's own name instead of "default"."""
    monkeypatch.setenv("COLLIVIND_PROJECT", "default")
