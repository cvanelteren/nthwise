"""Exercise release metadata without credentials or network access."""

import json
from pathlib import Path
from urllib.error import URLError

import pytest


@pytest.fixture
def zenodo(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / ".github" / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import zenodo_citation as zenodo

    record = {
        "id": 1001,
        "conceptrecid": "1000",
        "doi": "10.5281/zenodo.1001",
        "conceptdoi": "10.5281/zenodo.1000",
        "status": "published",
        "submitted": True,
        "metadata": {
            "version": "v1.2.3",
            "resource_type": {"type": "software"},
            "related_identifiers": [
                {"identifier": "https://github.com/cvanelteren/nthwise"}
            ],
        },
        "files": [{"key": "cvanelteren/nthwise-v1.2.3.zip"}],
    }

    def read(url):
        if url == "https://zenodo.org/badge/1491500931.svg":
            # A cached badge can point to the preceding record.
            return b"<svg><text>10.5281/zenodo.999</text></svg>"
        assert url == "https://zenodo.org/api/records/999/versions/latest"
        return json.dumps(record).encode()

    monkeypatch.setattr(zenodo, "read", read)
    return zenodo, record


def test_native_archive_uses_both_identifiers(zenodo):
    module, record = zenodo
    assert module.lookup("v1.2.3") == {
        "doi": record["doi"],
        "concept": record["conceptdoi"],
    }
    assert module.lookup("v1.2.4") is None


@pytest.mark.parametrize("change", ["repo", "source", "concept", "doi", "pending"])
def test_wrong_or_incomplete_deposit_cannot_supply_a_doi(zenodo, change):
    module, record = zenodo
    if change == "repo":
        record["metadata"]["related_identifiers"] = []
    elif change == "source":
        record["files"][0]["key"] = "cvanelteren/nthwise-v1.2.2.zip"
    elif change == "concept":
        record["conceptdoi"] = record["doi"]
    elif change == "doi":
        record["doi"] = "10.5281/zenodo.999"
    else:
        record["submitted"] = False
    with pytest.raises(ValueError, match="Unexpected Zenodo"):
        module.lookup("v1.2.3")


def test_lag_and_outage_keep_the_github_link(zenodo, monkeypatch):
    module, _ = zenodo
    assert module.wait_for_archive("v1.2.4", attempts=1) == {}

    def offline(_):
        raise URLError("unavailable")

    monkeypatch.setattr(module, "read", offline)
    assert module.wait_for_archive("v1.2.3", attempts=1) == {}
