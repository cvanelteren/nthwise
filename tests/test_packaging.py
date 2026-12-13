"""Regression checks for tagged builds and the installed Python distribution."""

import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import nthwise
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github/scripts/release_version.py"


def test_package_version():
    assert nthwise.__version__ == importlib.metadata.version("nthwise")


def test_release_version(tmp_path):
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
