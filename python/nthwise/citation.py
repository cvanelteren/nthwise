"""Offline citations for nthwise."""

_AUTHOR = "van Elteren, Casper"
_TITLE = "nthwise: High-Speed Multivariate Information Theory in Rust and Python"
_REPOSITORY = "https://github.com/cvanelteren/nthwise"

# Release dates and version DOIs are embedded so citation never needs a network.
# Begin generated releases
_RELEASES = {
    "0.3.1": ("2026-12-13", "10.5281/zenodo.25145877"),
    "0.3.2": ("2026-12-13", ""),
    "0.4.0": ("2026-12-14", ""),
    "0.4.5": ("2026-12-15", ""),
    "0.4.6": ("2026-12-15", ""),
    "0.5.0": ("2026-12-23", ""),
}
# End generated releases


def cite(format: str = "bibtex") -> str:
    """Return a BibTeX or plain-text citation for the installed version.

    Use ``print(nthwise.cite())`` for BibTeX or ``print(nthwise.cite("text"))``
    for plain text. Versions without a known DOI cite the repository.
    """
    from . import __version__

    return _citation(__version__, format)


def _citation(version: str, format: str = "bibtex") -> str:
    date, doi = _RELEASES.get(version, ("", ""))
    year = date[:4]
    url = _REPOSITORY
    if doi:
        url = f"https://doi.org/{doi}"
    elif date:
        url += f"/releases/tag/v{version}"
    if format == "text":
        date = f" ({year})" if year else ""
        publisher = " Zenodo." if doi else ""
        return f"{_AUTHOR}{date}. {_TITLE} (version {version}).{publisher} {url}"
    if format != "bibtex":
        raise ValueError("format must be 'bibtex' or 'text'")

    fields = {
        "author": _AUTHOR,
        "title": f"{{{_TITLE}}}",
        "version": version,
        "year": year,
        "publisher": "Zenodo" if doi else None,
        "doi": doi,
        "url": url,
    }
    entries = [f"  {key} = {{{value}}}" for key, value in fields.items() if value]
    return f"@software{{nthwise-{version},\n" + ",\n".join(entries) + "\n}"
