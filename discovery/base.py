"""Common types for public-dataset sources."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel

SourceName = Literal["openml", "uci", "url", "kaggle"]


class DiscoveryError(RuntimeError):
    """A search or download failed; the message is safe to show to the user (no secrets)."""


class DatasetCandidate(BaseModel):
    """One dataset a source offers. Every field comes from the source's own API response."""

    source: SourceName
    id: str
    title: str
    description: str = ""
    rows: int | None = None
    cols: int | None = None
    size_bytes: int | None = None
    license: str = "unknown (check the source page)"
    page_url: str = ""
    target_hint: str | None = None
    note: str = ""


class Downloaded(BaseModel):
    """Bytes ready for the normal upload pipeline, plus where they came from."""

    data: bytes
    filename: str
    url: str
    note: str = ""


class Source(Protocol):
    name: SourceName
    label: str

    def search(self, query: str, limit: int = 20) -> list[DatasetCandidate]: ...

    def download(self, cand: DatasetCandidate) -> Downloaded: ...
