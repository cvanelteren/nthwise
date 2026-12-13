"""Verify that the offline citation identifies the archived source."""

import json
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
    assert f"```bibtex\n{bib}\n```" in (ROOT / "README.md").read_text()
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
    assert f"doi: {DOI}" in cff
    assert 'version: "0.3.1"' in cff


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
