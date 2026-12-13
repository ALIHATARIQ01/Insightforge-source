"""Direct links: any public https URL to a CSV/TSV/XLSX file (or a .zip/.gz containing one).

GitHub "blob" page links are rewritten to the raw file. The link must resolve to a public address.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

from discovery.base import DatasetCandidate, DiscoveryError, Downloaded
from discovery.fetch import filename_from_url, get, unpack

_GH_BLOB = re.compile(r"^https://github\.com/([^/]+)/([^/]+)/blob/(.+)$")


def normalise(url: str) -> str:
    url = url.strip()
    m = _GH_BLOB.match(url)
    if m:
        return f"https://raw.githubusercontent.com/{m.group(1)}/{m.group(2)}/{m.group(3)}"
    return url


class URLSource:
    name = "url"
    label = "Direct link (CSV / XLSX / ZIP URL)"

    def __init__(self, session: Any = None) -> None:
        self.session = session

    def search(self, query: str, limit: int = 20) -> list[DatasetCandidate]:
        url = normalise(query)
        p = urlparse(url)
        if p.scheme != "https" or not p.hostname:
            raise DiscoveryError("Paste a full https:// link to a CSV, TSV, XLSX or ZIP file.")
        return [
            DatasetCandidate(
                source="url",
                id=url,
                title=filename_from_url(url),
                page_url=url,
                license="unknown: check the website's terms before using this data",
                note=f"from {p.hostname}",
            )
        ]

    def download(self, cand: DatasetCandidate) -> Downloaded:
        body, final = get(normalise(cand.id), session=self.session)
        data, inner, note = unpack(body, filename_from_url(final))
        return Downloaded(data=data, filename=inner, url=final, note=note)
