"""Stamp tagged builds and check registry versions and Python artifacts."""

import argparse
import json
import os
import re
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def cargo_version(tag):
    number = r"(?:0|[1-9][0-9]*)"
    pattern = rf"v({number}\.{number}\.{number}(?:-(?:alpha|beta|rc)\.{number})?)"
    match = re.fullmatch(pattern, tag)
    if not match:
        raise ValueError(
            f"Expected a release tag like v1.2.3 or v1.2.3-rc.1, got {tag!r}"
        )
    return match[1]


def python_version(version):
    """Translate the prerelease spellings allowed by cargo_version to PEP 440."""
    return version.replace("-alpha.", "a").replace("-beta.", "b").replace("-rc.", "rc")


def set_version(root, tag):
    version = cargo_version(tag)

    # Restrict the replacement to our own package, never a dependency.
    updated = {}
    for filename, section in (
        ("Cargo.toml", "[package]"),
        ("Cargo.lock", "[[package]]"),
    ):
        path = root / filename
        source = path.read_text(encoding="utf-8")
        header = re.escape(section + '\nname = "nthwise"\nversion = "')
        text, count = re.subn(rf'(?m)^({header})[^"\n]+"$', rf'\g<1>{version}"', source)
        if count != 1:
            raise ValueError(f"Expected one nthwise package in {filename}")
        updated[path] = text
    for path, text in updated.items():
        path.write_text(text, encoding="utf-8")
    print(f"Building nthwise {version} from {tag}")


def missing(url, expected, keys):
    """Only a genuine 404 permits a new upload. Fail on other registry errors."""
    request = Request(
        url, headers={"User-Agent": "nthwise releases (github.com/cvanelteren/nthwise)"}
    )
    try:
        with urlopen(request, timeout=30) as response:
            data = json.load(response)
    except HTTPError as error:
        if error.code == 404:
            return True
        raise
    if data[keys[0]][keys[1]] != expected:
        raise ValueError(f"Unexpected version returned by {url}")
    return False


def plan(version):
    py = python_version(version)
    return {
        "pypi": missing(
            f"https://pypi.org/pypi/nthwise/{py}/json", py, ("info", "version")
        ),
        "crate": missing(
            f"https://crates.io/api/v1/crates/nthwise/{version}",
            version,
            ("version", "num"),
        ),
    }


def verify_dist(directory, version):
    """Check both filenames and embedded metadata before uploading artifacts."""
    py = python_version(version)
    prefix = f"nthwise-{py}"
    files = list(directory.iterdir())
    if not files:
        raise ValueError(f"No distributions found in {directory}")
    for path in files:
        if path.name.startswith(prefix + "-") and path.suffix == ".whl":
            with zipfile.ZipFile(path) as wheel:
                data = wheel.read(f"{prefix}.dist-info/METADATA")
        elif path.name == f"{prefix}.tar.gz":
            with tarfile.open(path) as sdist:
                data = sdist.extractfile(f"{prefix}/PKG-INFO").read()
        else:
            raise ValueError(f"Unexpected file {path.name} for {prefix}")
        metadata = BytesParser().parsebytes(data, headersonly=True)
        if metadata["Name"] != "nthwise" or metadata["Version"] != py:
            raise ValueError(f"Wrong package name or version inside {path.name}")
        print(f"Verified {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--verify-dist", type=Path)
    args = parser.parse_args()
    tag = os.environ["RELEASE_TAG"]
    if args.plan:
        decisions = plan(cargo_version(tag))
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
            for name, publish in decisions.items():
                print(f"{name}={str(publish).lower()}", file=output)
                print(f"{name} — {'publish' if publish else 'already published'}")
    elif args.verify_dist:
        verify_dist(args.verify_dist, cargo_version(tag))
    else:
        set_version(Path.cwd(), tag)
