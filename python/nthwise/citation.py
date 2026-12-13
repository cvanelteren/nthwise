"""Offline citations for nthwise."""

_AUTHOR = "van Elteren, Casper"
_TITLE = "nthwise: High-Speed Multivariate Information Theory in Rust and Python"
_REPOSITORY = "https://github.com/cvanelteren/nthwise"

# A version DOI identifies only the source snapshot deposited for that version.
_ARCHIVES = {"0.3.1": ("2026", "10.5281/zenodo.25145877")}


def cite(format: str = "bibtex") -> str:
    """Return a BibTeX or plain-text citation for the installed version.

    Use ``print(nthwise.cite())`` for BibTeX or ``print(nthwise.cite("text"))``
    for plain text. Versions without a known DOI cite the repository.
    """
    from . import __version__

    year, doi = _ARCHIVES.get(__version__, (None, None))
    url = f"https://doi.org/{doi}" if doi else _REPOSITORY
    if format == "text":
        date = f" ({year})" if year else ""
        publisher = " Zenodo." if doi else ""
        return f"{_AUTHOR}{date}. {_TITLE} (version {__version__}).{publisher} {url}"
    if format != "bibtex":
        raise ValueError("format must be 'bibtex' or 'text'")

    fields = {
        "author": _AUTHOR,
        "title": f"{{{_TITLE}}}",
        "version": __version__,
        "year": year,
        "publisher": "Zenodo" if doi else None,
        "doi": doi,
        "url": url,
    }
    entries = [f"  {key} = {{{value}}}" for key, value in fields.items() if value]
    return f"@software{{nthwise-{__version__},\n" + ",\n".join(entries) + "\n}"
