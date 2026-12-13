"""Kaggle (optional): needs the user's own API credentials from https://www.kaggle.com/settings/api.

Credentials come only from the environment: KAGGLE_API_TOKEN (new-style token, sent as a Bearer token) or
KAGGLE_USERNAME + KAGGLE_KEY (legacy kaggle.json key, sent as HTTP Basic auth). They are never logged or stored.
Endpoints follow Kaggle's official `kagglesdk` client: POST https://api.kaggle.com/v1/<service>/<method>.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from discovery.base import DatasetCandidate, DiscoveryError, Downloaded
from discovery.fetch import get, max_bytes, unpack

API = "https://api.kaggle.com/v1/datasets.DatasetApiService"
HOSTS = ("kaggle.com",)


def credentials() -> tuple[dict[str, str], Any] | None:
    """Return (headers, auth) or None when no credentials are configured."""
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if token:
        return {"Authorization": f"Bearer {token}"}, None
    user, key = os.environ.get("KAGGLE_USERNAME", "").strip(), os.environ.get("KAGGLE_KEY", "").strip()
    if user and key:
        return {}, (user, key)
    return None


class KaggleSource:
    name = "kaggle"
    label = "Kaggle (needs your API token)"

    def __init__(self, session: Any = None) -> None:
        self.session = session

    def _call(self, method: str, body: dict[str, Any], limit: int) -> tuple[bytes, str]:
        creds = credentials()
        if creds is None:
            raise DiscoveryError(
                "Kaggle needs your own API token: create one at kaggle.com/settings/api and set KAGGLE_API_TOKEN "
                "(or KAGGLE_USERNAME and KAGGLE_KEY) in .env, then restart the app."
            )
        headers, auth = creds
        return get(
            f"{API}/{method}",
            trusted_hosts=HOSTS,
            method="POST",
            json_body=body,
            headers=headers,
            auth=auth,
            limit=limit,
            session=self.session,
        )

    def search(self, query: str, limit: int = 20) -> list[DatasetCandidate]:
        q = query.strip()
        if not q:
            return []
        body, _ = self._call("ListDatasets", {"search": q, "pageSize": limit}, 10 * 1024 * 1024)
        try:
            data = json.loads(body)
        except ValueError as e:
            raise DiscoveryError("Kaggle returned a response that is not JSON.") from e
        out = []
        for d in (data.get("datasets") or [])[:limit]:
            ref = str(d.get("ref", ""))
            if "/" not in ref:
                continue
            size = d.get("totalBytes")
            out.append(
                DatasetCandidate(
                    source="kaggle",
                    id=ref,
                    title=str(d.get("title") or ref),
                    description=str(d.get("subtitle") or "")[:300],
                    size_bytes=int(size) if str(size or "").isdigit() else None,
                    license=str(d.get("licenseName") or "unknown (check the source page)"),
                    page_url=f"https://www.kaggle.com/datasets/{ref}",
                    note=f"{d.get('downloadCount', '?')} downloads",
                )
            )
        return out

    def download(self, cand: DatasetCandidate) -> Downloaded:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", cand.id):
            raise DiscoveryError("Not a valid Kaggle dataset reference (owner/dataset).")
        if cand.size_bytes and cand.size_bytes > 4 * max_bytes():
            raise DiscoveryError("This Kaggle dataset is too large to import here.")
        owner, slug = cand.id.split("/", 1)
        body, final = self._call(
            "DownloadDataset", {"ownerSlug": owner, "datasetSlug": slug}, 4 * max_bytes()
        )
        data, inner, note = unpack(body, f"{slug}.zip")
        return Downloaded(
            data=data, filename=inner, url=f"https://www.kaggle.com/datasets/{cand.id}", note=note
        )
