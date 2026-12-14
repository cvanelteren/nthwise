"""Verify that the offline citation identifies the archived source."""

import json
import re
import runpy
import shutil
from pathlib import Path

import nthwise
import pytest

ROOT = Path(__file__).resolve().parents[1]
DOI = "10.5281/zenodo.25145877"


def test_archived_citation(monkeypatch, capsys):
    monkeypatch.setattr(nthwise, "__version__", "0.3.1")
    record = json.loads((ROOT / ".zenodo.json").read_text())
    author = record["creators"][0]
    bib = nthwise.cite()
    assert bib == nthwise.cite("bibtex")
    assert bib.startswith("@software{nthwise-0.3.1,\n")
    assert f"author = {{{author['name']}}}" in bib
    assert f"title = {{{{{record['title']}}}}}" in bib
    assert "version = {0.3.1}" in bib
    assert "year = {2026}" in bib
    assert f"doi = {{{DOI}}}" in bib
    assert nthwise.cite("text") == (
        f"{author['name']} (2026). {record['title']} (version 0.3.1). "
        f"Zenodo. https://doi.org/{DOI}"
    )
    assert capsys.readouterr().out == ""


def test_citation_metadata():
    cff = (ROOT / "CITATION.cff").read_text()
    record = json.loads((ROOT / ".zenodo.json").read_text())
    author = record["creators"][0]
    assert f'title: "{record["title"]}"' in cff
    assert f'affiliation: "{author["affiliation"]}"' in cff
    assert f'orcid: "https://orcid.org/{author["orcid"]}"' in cff
    assert f"license: {record['license']}" in cff
    assert not re.search(r"^(version|date-released):", cff, re.MULTILINE)
    assert {"version", "doi", "publication_date"}.isdisjoint(record)
    concept = re.search(r"^doi: (10\.5281/zenodo\.\d+)$", cff, re.MULTILINE)[1]
    assert concept != DOI
    assert (
        f"https://zenodo.org/badge/DOI/{concept}.svg"
        in (ROOT / "README.md").read_text()
    )


def test_readme_matches_the_stable_release(monkeypatch):
    manifest = (ROOT / "Cargo.toml").read_text()
    version = re.search(r'^version = "([^"]+)"', manifest, re.MULTILINE)[1]
    monkeypatch.setattr(nthwise, "__version__", version)
    assert f"```bibtex\n{nthwise.cite()}\n```" in (ROOT / "README.md").read_text()


@pytest.fixture
def release_tree(tmp_path, monkeypatch):
    scripts = ROOT / ".github/scripts"
    monkeypatch.syspath_prepend(str(scripts))
    for name in ("README.md", "CITATION.cff", "python/nthwise/citation.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    return tmp_path, runpy.run_path(str(scripts / "release_version.py"))[
        "sync_citation"
    ]


def test_release_citation_pending_then_archived(release_tree):
    root, sync = release_tree
    args = (root, "v91.2.3", "2030-01-02T00:00:00Z")
    sync(*args)
    readme = (root / "README.md").read_text()
    assert "https://github.com/cvanelteren/nthwise/releases/tag/v91.2.3" in readme
    assert "doi = " not in readme
    archive = ("10.5281/zenodo.90011", "10.5281/zenodo.90010")
    sync(*args, *archive)
    after = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    # Neither a retry nor a temporary outage can erase the recorded DOI.
    sync(*args, *archive)
    sync(*args)
    assert all(p.read_bytes() == text for p, text in after.items())
    readme = (root / "README.md").read_text()
    cite = runpy.run_path(str(root / "python/nthwise/citation.py"))["_citation"]
    assert cite("91.2.3") in readme
    assert f"doi = {{{archive[0]}}}" in readme
    assert "year = {2030}" in readme
    assert f"doi: {archive[1]}" in (root / "CITATION.cff").read_text()
    assert DOI in cite("0.3.1")


@pytest.mark.parametrize(
    "doi,concept",
    [(DOI, "10.5281/zenodo.25145876"), ("invalid", ""), (DOI, DOI)],
)
def test_refuse_mismatched_citations(release_tree, doi, concept):
    root, sync = release_tree
    original = (root / "README.md").read_bytes()
    with pytest.raises(ValueError):
        sync(root, "v91.2.3", "2030-01-02", doi, concept)
    assert (root / "README.md").read_bytes() == original


@pytest.mark.parametrize("format", ["bibtex", "text"])
def test_unarchived_version_uses_repository(monkeypatch, format):
    monkeypatch.setattr(nthwise, "__version__", "9.0.0rc1")
    citation = nthwise.cite(format)
    assert "9.0.0rc1" in citation
    assert "https://github.com/cvanelteren/nthwise" in citation
    assert "zenodo" not in citation.lower()
    assert "doi" not in citation.lower()


def test_bad_citation_format():
    with pytest.raises(ValueError, match="bibtex.*text"):
        nthwise.cite("xml")
