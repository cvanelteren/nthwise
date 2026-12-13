"""Use the GitHub release tag in the build checkout, without committing changes."""

import os
import re
from pathlib import Path


def set_version(root, tag):
    number = r"(?:0|[1-9][0-9]*)"
    pattern = rf"v({number}\.{number}\.{number}(?:-(?:alpha|beta|rc)\.{number})?)"
    match = re.fullmatch(pattern, tag)
    if not match:
        raise ValueError(
            f"Expected a release tag like v1.2.3 or v1.2.3-rc.1, got {tag!r}"
        )
    version = match[1]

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


if __name__ == "__main__":
    set_version(Path.cwd(), os.environ["RELEASE_TAG"])
