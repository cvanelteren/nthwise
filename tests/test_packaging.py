"""Regression checks for tagged builds and the installed Python distribution."""

import importlib.metadata
import importlib.util
import io
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import ModuleType
from typing import get_origin
from urllib.error import HTTPError

import nthwise
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github/scripts/release_version.py"


@pytest.fixture
def release():
    spec = importlib.util.spec_from_file_location("release_version", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_package_version():
    assert nthwise.__version__ == importlib.metadata.version("nthwise")


def test_numpy_120_array_annotations(monkeypatch):
    # NumPy 1.20 ships ArrayLike but lacks the NDArray alias.
    monkeypatch.setitem(sys.modules, "numpy.typing", ModuleType("numpy.typing"))
    typing_file = Path(nthwise.__file__).with_name("_typing.py")
    array = runpy.run_path(str(typing_file))["NDArray"]
    assert get_origin(array[np.float64]) is np.ndarray


@pytest.mark.parametrize(
    "tag, expected",
    [
        ("v1.2.3", "1.2.3"),
        ("v1.2.3-rc.2", "1.2.3rc2"),
        ("v1.2.3-alpha.1", "1.2.3a1"),
        ("v1.2.3-beta.1", "1.2.3b1"),
    ],
)
def test_python_release_name(release, tag, expected):
    assert release.python_version(release.cargo_version(tag)) == expected


def test_release_retries_only_missing_registry(release, monkeypatch):
    published = set()

    def lookup(request, timeout):
        url = request.full_url
        if url not in published:
            raise HTTPError(url, 404, "Not found", {}, None)
        record = (
            {"info": {"version": "1.2.3rc1"}}
            if "pypi.org" in url
            else {"version": {"num": "1.2.3-rc.1"}}
        )
        return io.BytesIO(json.dumps(record).encode())

    monkeypatch.setattr(release, "urlopen", lookup)
    assert release.plan("1.2.3-rc.1") == {"pypi": True, "crate": True}
    published.add("https://pypi.org/pypi/nthwise/1.2.3rc1/json")
    assert release.plan("1.2.3-rc.1") == {"pypi": False, "crate": True}
    published.add("https://crates.io/api/v1/crates/nthwise/1.2.3-rc.1")
    assert release.plan("1.2.3-rc.1") == {"pypi": False, "crate": False}


def test_release_registry_failure_stops_upload(release, monkeypatch):
    def unavailable(request, timeout):
        raise HTTPError(request.full_url, 503, "Unavailable", {}, None)

    monkeypatch.setattr(release, "urlopen", unavailable)
    with pytest.raises(HTTPError, match="503"):
        release.plan("1.2.3")


def test_wrong_wheel_fails_before_upload(release, tmp_path):
    with pytest.raises(ValueError, match="No distributions"):
        release.verify_dist(tmp_path, "1.2.3")
    path = tmp_path / "nthwise-1.2.3-py3-none-any.whl"
    for version in ("1.2.2", "1.2.3"):
        with zipfile.ZipFile(path, "w") as wheel:
            wheel.writestr(
                "nthwise-1.2.3.dist-info/METADATA",
                f"Name: nthwise\nVersion: {version}\n",
            )
        if version == "1.2.2":
            with pytest.raises(ValueError, match="inside"):
                release.verify_dist(tmp_path, "1.2.3")
        else:
            release.verify_dist(tmp_path, "1.2.3")
    with pytest.raises(ValueError, match="Unexpected file"):
        release.verify_dist(tmp_path, "1.2.4")


def test_release_version(tmp_path, monkeypatch):
    monkeypatch.delenv("RELEASED_AT", raising=False)
    monkeypatch.delenv("RELEASE_ARCHIVE", raising=False)
    files = ("Cargo.toml", "Cargo.lock")
    for filename in files:
        shutil.copyfile(ROOT / filename, tmp_path / filename)
    original = [(tmp_path / name).read_bytes() for name in files]
    for tag in ("v1.2", "main", "v1.2.3\nversion = 1", "v01.2.3"):
        with pytest.raises(subprocess.CalledProcessError):
            subprocess.run(
                [sys.executable, SCRIPT],
                cwd=tmp_path,
                check=True,
                env={**os.environ, "RELEASE_TAG": tag},
                capture_output=True,
            )
    assert original == [(tmp_path / name).read_bytes() for name in files]
    for tag in ("v8.7.6-rc.1", "v8.7.6"):
        subprocess.run(
            [sys.executable, SCRIPT],
            cwd=tmp_path,
            check=True,
            env={**os.environ, "RELEASE_TAG": tag},
        )
        for filename, previous in zip(files, original):
            text = (tmp_path / filename).read_text()
            assert f'name = "nthwise"\nversion = "{tag[1:]}"' in text
            expected = re.sub(
                r'(?m)^name = "nthwise"\nversion = "[^"]+"$',
                f'name = "nthwise"\nversion = "{tag[1:]}"',
                previous.decode().replace("\r\n", "\n"),
            )
            assert text == expected
    # Maturin reads Cargo's version. A static pyproject version would override it.
    project = (ROOT / "pyproject.toml").read_text()
    assert 'dynamic = ["version"]' in project
    assert not re.search(r"(?m)^version\s*=", project)


def test_missing_lock_entry_leaves_manifest_untouched(tmp_path):
    manifest = tmp_path / "Cargo.toml"
    original = (ROOT / "Cargo.toml").read_bytes()
    manifest.write_bytes(original)
    (tmp_path / "Cargo.lock").write_text(
        '[[package]]\nname = "other"\nversion = "1.0.0"\n'
    )
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(
            [sys.executable, SCRIPT],
            cwd=tmp_path,
            check=True,
            env={**os.environ, "RELEASE_TAG": "v8.7.6"},
            capture_output=True,
        )
    assert manifest.read_bytes() == original
