# Releasing nthwise

Draft the next stable release against a tested commit on `main`. Use the
tag followed by the package name and a short description for every title,
for example `v0.4.0 nthwise: Faster imports and more reliable Gaussian estimates`.
Keep the tag itself in the form `v0.4.0`.

Publishing the GitHub release starts the package builds and gives Zenodo its release
event. A draft leaves the registries and archive untouched. A direct push
of a version tag can start the package builds before a release exists, so
use GitHub’s release editor when you want the DOI included in the wheels.

## One source of truth

GitHub supplies the version and release date. The [release workflow](workflows/publish-pypi.yml)
stamps the Cargo manifest and lockfile. Maturin reads that version for
Python. A published stable release also updates the current version on
`main`, the README’s BibTeX block, the project DOI in `CITATION.cff` and
the offline lookup used by `nthwise.cite()`. The workflow leaves earlier
citations in place.

## Zenodo

Enable `cvanelteren/nthwise` under [GitHub in Zenodo settings](https://zenodo.org/account/settings/vcs/github/)
before publishing. Check that the repository appears under enabled repositories.
Zenodo handles the archive through its own integration. Keep version, date
and DOI out of `.zenodo.json` so they come from the release. GitHub Actions
only reads public Zenodo metadata. It needs no Zenodo token.

The [lookup](scripts/zenodo_citation.py) waits for the repository’s badge
and verifies the release version, source archive and repository link.
The README and Python cite the specific version. The badge and GitHub
citation panel use the project DOI. The original 0.3.1 record was deposited
manually. Its version DOI belongs only to that release.

If an archive is late, the release citation links to the matching GitHub
tag. Once Zenodo shows the release, run **Publish to PyPI and crates.io**
manually on **main** to refresh the citation. On that branch the workflow
only updates metadata. Already uploaded distributions retain the citation
they contained at build time.
