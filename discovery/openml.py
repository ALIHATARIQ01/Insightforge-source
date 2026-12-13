"""OpenML (openml.org): free, no login. Uses the public JSON API v1 (same endpoints scikit-learn's fetch_openml uses)."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import pandas as pd

from discovery.base import DatasetCandidate, DiscoveryError, Downloaded
from discovery.fetch import get

API = "https://www.openml.org/api/v1/json"
HOSTS = ("openml.org",)
_CATALOGUE: dict[str, Any] = {"at": 0.0, "rows": []}
CATALOGUE_TTL = 6 * 3600


def _json(url: str, session: Any = None) -> Any:
    try:
        body, _ = get(url, trusted_hosts=HOSTS, limit=60 * 1024 * 1024, session=session)
    except DiscoveryError as e:
        if "412" in str(e):  # OpenML answers 412 "No results" for an empty listing
            return None
        raise
    try:
        return json.loads(body)
    except ValueError as e:
        raise DiscoveryError("OpenML returned a response that is not JSON.") from e


def _quality(entry: dict[str, Any], name: str) -> int | None:
    for q in entry.get("quality", []) or []:
        if q.get("name") == name:
            try:
                return int(float(q.get("value")))
            except (TypeError, ValueError):
                return None
    return None


def _to_candidate(e: dict[str, Any]) -> DatasetCandidate:
    did = str(e.get("did", ""))
    return DatasetCandidate(
        source="openml",
        id=did,
        title=f"{e.get('name', '?')} (v{e.get('version', '?')})",
        rows=_quality(e, "NumberOfInstances"),
        cols=_quality(e, "NumberOfFeatures"),
        page_url=f"https://www.openml.org/search?type=data&id={did}",
        note=f"format {e.get('format', '?')}",
    )


class OpenMLSource:
    name = "openml"
    label = "OpenML"

    def __init__(self, session: Any = None) -> None:
        self.session = session

    def _catalogue(self) -> list[dict[str, Any]]:
        if _CATALOGUE["rows"] and time.time() - _CATALOGUE["at"] < CATALOGUE_TTL:
            return list(_CATALOGUE["rows"])
        data = _json(f"{API}/data/list/limit/10000/status/active", self.session)
        rows = (data or {}).get("data", {}).get("dataset", [])
        _CATALOGUE.update(at=time.time(), rows=rows)
        return list(rows)

    def search(self, query: str, limit: int = 20) -> list[DatasetCandidate]:
        q = query.strip()
        if not q:
            return []
        if q.isdigit():
            d = self.describe(q)
            return [d] if d else []
        words = [w for w in re.split(r"[\s_\-]+", q.lower()) if w]
        hits = [e for e in self._catalogue() if all(w in str(e.get("name", "")).lower() for w in words)]
        # Prefer exact names, then the most-used (smaller ids are the classic, well-documented versions).
        hits.sort(key=lambda e: (str(e.get("name", "")).lower() != q.lower(), int(e.get("did", 0))))
        return [_to_candidate(e) for e in hits[:limit]]

    def describe(self, did: str) -> DatasetCandidate | None:
        data = _json(f"{API}/data/{int(did)}", self.session)
        d = (data or {}).get("data_set_description")
        if not d:
            return None
        return DatasetCandidate(
            source="openml",
            id=str(d.get("id", did)),
            title=f"{d.get('name', '?')} (v{d.get('version', '?')})",
            description=str(d.get("description", ""))[:600],
            license=str(d.get("licence") or "unknown (check the source page)"),
            page_url=f"https://www.openml.org/search?type=data&id={did}",
            target_hint=(str(d["default_target_attribute"]).split(",")[0] or None)
            if d.get("default_target_attribute")
            else None,
            note=f"format {d.get('format', '?')}",
        )

    def download(self, cand: DatasetCandidate) -> Downloaded:
        data = _json(f"{API}/data/{int(cand.id)}", self.session)
        d = (data or {}).get("data_set_description")
        if not d or not d.get("url"):
            raise DiscoveryError("OpenML has no downloadable file for this dataset.")
        if str(d.get("format", "")).lower() != "arff":
            raise DiscoveryError(
                f"Only ARFF datasets are supported from OpenML (this one is {d.get('format')})."
            )
        body, url = get(
            str(d["url"]).replace("http://", "https://", 1), trusted_hosts=HOSTS, session=self.session
        )
        csv = arff_to_csv(body)
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(d.get("name", "openml")))[:60] or "openml"
        return Downloaded(
            data=csv,
            filename=f"openml_{cand.id}_{name}.csv",
            url=url,
            note="Converted from OpenML's ARFF file to CSV (values unchanged; '?' read as missing).",
        )


def arff_to_csv(body: bytes) -> bytes:
    """Parse a dense ARFF file with the pure-Python liac-arff parser bundled in scikit-learn (no eval)."""
    from sklearn.externals import _arff

    try:
        parsed = _arff.loads(body.decode("utf-8", errors="replace"))
    except Exception as e:  # liac-arff raises its own exception family
        raise DiscoveryError(f"Could not read the ARFF file: {type(e).__name__}.") from e
    cols = [str(a[0]) for a in parsed["attributes"]]
    rows = parsed["data"]
    if isinstance(rows, dict) or (rows and not isinstance(rows[0], list)):
        raise DiscoveryError("Sparse ARFF datasets are not supported.")
    df = pd.DataFrame(rows, columns=cols)
    return df.to_csv(index=False).encode("utf-8")
