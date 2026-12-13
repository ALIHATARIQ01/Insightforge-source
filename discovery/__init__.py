"""Public dataset import: search OpenML, UCI or Kaggle, or paste a direct link, then load it like an upload."""

from __future__ import annotations

from typing import Any

from discovery.base import DatasetCandidate, DiscoveryError, Downloaded, Source, SourceName
from discovery.kaggle import KaggleSource
from discovery.kaggle import credentials as kaggle_credentials
from discovery.openml import OpenMLSource
from discovery.uci import UCISource
from discovery.url import URLSource

__all__ = [
    "DatasetCandidate",
    "DiscoveryError",
    "Downloaded",
    "Source",
    "SourceName",
    "get_source",
    "kaggle_configured",
    "SOURCE_LABELS",
]

SOURCE_LABELS: dict[str, str] = {
    "openml": OpenMLSource.label,
    "uci": UCISource.label,
    "url": URLSource.label,
    "kaggle": KaggleSource.label,
}


def get_source(name: str, session: Any = None) -> Source:
    classes: dict[str, Any] = {
        "openml": OpenMLSource,
        "uci": UCISource,
        "url": URLSource,
        "kaggle": KaggleSource,
    }
    if name not in classes:
        raise DiscoveryError(f"Unknown source '{name}'.")
    src: Source = classes[name](session)
    return src


def kaggle_configured() -> bool:
    return kaggle_credentials() is not None
