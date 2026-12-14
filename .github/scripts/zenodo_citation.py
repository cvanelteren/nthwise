"""Read the archive created by Zenodo's native GitHub integration."""

import json
import os
import re
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from release_version import cargo_version

REPOSITORY = "cvanelteren/nthwise"
BADGE = "https://zenodo.org/badge/1491500931.svg"


def read(url):
    request = Request(
        url, headers={"User-Agent": f"nthwise release (github.com/{REPOSITORY})"}
    )
    with urlopen(request, timeout=10) as response:
        return response.read()


def lookup(tag):
    """Match the version, repository and file before accepting either DOI."""
    version = cargo_version(tag)
    matches = set(re.findall(rb"10\.5281/zenodo\.([0-9]+)", read(BADGE)))
    if len(matches) != 1:
        return None
    record_id = matches.pop().decode("ascii")
    # The badge may still be cached for an earlier release in this series.
    record = json.loads(
        read(f"https://zenodo.org/api/records/{record_id}/versions/latest")
    )
    meta = record["metadata"]
    if meta.get("version") not in {tag, version}:
        return None
    if (
        record.get("status") != "published"
        or not record.get("submitted")
        or meta.get("resource_type", {}).get("type") != "software"
        or record.get("doi") != f"10.5281/zenodo.{record['id']}"
        or record.get("conceptdoi") != f"10.5281/zenodo.{record['conceptrecid']}"
        or record["doi"] == record["conceptdoi"]
        or not any(
            entry.get("identifier") == f"https://github.com/{REPOSITORY}"
            for entry in meta.get("related_identifiers", [])
        )
        or not any(
            item.get("key") == f"{REPOSITORY}-{tag}.zip"
            for item in record.get("files", [])
        )
    ):
        raise ValueError("Unexpected Zenodo release metadata")
    return {"doi": record["doi"], "concept": record["conceptdoi"]}


def wait_for_archive(tag, attempts=20):
    for attempt in range(attempts):
        try:
            result = lookup(tag)
            if result:
                return result
        except (URLError, TimeoutError, json.JSONDecodeError) as error:
            print(f"Waiting for Zenodo ({error})")
        if attempt + 1 < attempts:
            time.sleep(15)
    print(
        "::warning::Zenodo is still pending. Citing the GitHub release. "
        "Run the release workflow on main to refresh the citation later."
    )
    return {}


if __name__ == "__main__":
    archive = wait_for_archive(os.environ["RELEASE_TAG"])
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        print("archive=" + json.dumps(archive), file=output)
