"""What the lock says the kernels were compared with."""

import importlib.metadata
import json
import subprocess

from jcm_metal import cli


def _package(directory, monkeypatch):
    (directory / "some_package").mkdir(parents=True)
    (directory / "some_package" / "__init__.py").touch()
    monkeypatch.syspath_prepend(directory)


def test_the_commit_of_a_source_tree(tmp_path, monkeypatch):
    _package(tmp_path, monkeypatch)
    git = ["git", "-C", tmp_path, "-c", "user.name=x", "-c", "user.email=x@x"]
    subprocess.run([*git, "init", "-q"], check=True)
    # Not tracked yet, like an environment inside some other repository.
    assert cli._commit("some_package", "some-package") is None
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    assert cli._commit("some_package", "some-package") == head


def test_the_commit_pip_installed(tmp_path, monkeypatch):
    _package(tmp_path, monkeypatch)
    info = tmp_path / "some_package-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: some-package\nVersion: 1.0\n")
    assert importlib.metadata.version("some-package") == "1.0"
    assert cli._commit("some_package", "some-package") is None
    (info / "direct_url.json").write_text(json.dumps(
        {"url": "https://x", "vcs_info": {"vcs": "git", "commit_id": "abc"}}))
    assert cli._commit("some_package", "some-package") == "abc"
