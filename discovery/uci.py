"""UCI Machine Learning Repository: free, no login. Uses the public API that the official `ucimlrepo` package uses.

Only datasets that UCI marks as importable (they have a standard CSV, `data_url`) are offered.
"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlencode

from discovery.base import DatasetCandidate, DiscoveryError, Downloaded
from discovery.fetch import filename_from_url, get, unpack

LIST_URL = "https://archive.ics.uci.edu/api/datasets/list"
INFO_URL = "https://archive.ics.uci.edu/api/dataset"
HOSTS = ("archive.ics.uci.edu",)


def _json(url: str, session: Any = None) -> dict[str, Any]:
    body, _ = get(url, trusted_hosts=HOSTS, limit=20 * 1024 * 1024, session=session)
    try:
        data = json.loads(body)
    except ValueError as e:
        raise DiscoveryError("UCI returned a response that is not JSON.") from e
    if not isinstance(data, dict) or data.get("status") != 200:
        msg = data.get("message") if isinstance(data, dict) else None
        raise DiscoveryError(f"UCI: {msg or 'dataset not found'}.")
    return data


def _int(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


class UCISource:
    name = "uci"
    label = "UCI ML Repository"

    def __init__(self, session: Any = None) -> None:
        self.session = session

    def search(self, query: str, limit: int = 20) -> list[DatasetCandidate]:
        q = query.strip()
        if not q:
            return []
        if q.isdigit():
            return [self.describe(q)]
        data = _json(f"{LIST_URL}?{urlencode({'filter': 'python', 'search': q})}", self.session)
        out = []
        for e in (data.get("data") or [])[:limit]:
            did = str(e.get("id", ""))
            out.append(
                DatasetCandidate(
                    source="uci",
                    id=did,
                    title=str(e.get("name", "?")),
                    description=str(e.get("description") or "")[:300],
                    page_url=f"https://archive.ics.uci.edu/dataset/{did}",
                    note="Details (rows, licence, target) are fetched when you pick it.",
                )
            )
        return out

    def describe(self, did: str) -> DatasetCandidate:
        m = _json(f"{INFO_URL}?{urlencode({'id': int(did)})}", self.session)["data"]
        target = m.get("target_col")
        if isinstance(target, list):
            target = target[0] if target else None
        lic = m.get("license") or m.get("licence")
        return DatasetCandidate(
            source="uci",
            id=str(m.get("uci_id", did)),
            title=str(m.get("name", "?")),
            description=str(m.get("abstract") or "")[:600],
            rows=_int(m.get("num_instances")),
            cols=_int(m.get("num_features")),
            license=str(lic) if lic else "unknown here; see the dataset page",
            page_url=str(m.get("repository_url") or f"https://archive.ics.uci.edu/dataset/{did}"),
            target_hint=str(target) if target else None,
            note=""
            if m.get("data_url")
            else "UCI has no standard CSV for this dataset, so it cannot be imported.",
        )

    def download(self, cand: DatasetCandidate) -> Downloaded:
        m = _json(f"{INFO_URL}?{urlencode({'id': int(cand.id)})}", self.session)["data"]
        url = m.get("data_url")
        if not url:
            raise DiscoveryError("UCI has no standard CSV for this dataset, so it cannot be imported.")
        body, final = get(str(url), trusted_hosts=HOSTS, session=self.session)
        data, inner, note = unpack(body, filename_from_url(final, "uci.csv"))
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", inner)[:80]
        return Downloaded(data=data, filename=f"uci_{cand.id}_{name}", url=final, note=note)
