"""Guarded HTTP downloads for public datasets.

Rules: HTTPS only; size capped while streaming (never trusts Content-Length alone); redirects followed by hand
so every hop is re-checked; hosts given by the user must resolve to public IP addresses (no localhost, private
networks or cloud metadata endpoints); archives are opened in memory with member-count, size and ratio caps and
nothing is ever written using a name taken from the archive.
"""

from __future__ import annotations

import gzip
import io
import ipaddress
import socket
import zipfile
from typing import Any
from urllib.parse import urljoin, urlparse

import requests

from core.config import get_settings
from discovery.base import DiscoveryError

TABULAR_EXT = (".csv", ".tsv", ".txt", ".xlsx")
MAX_REDIRECTS = 4
MAX_ZIP_MEMBERS = 500
MAX_ZIP_RATIO = 200
USER_AGENT = "InsightForge-AI/1.0 (+public dataset import)"


def max_bytes() -> int:
    return get_settings().max_upload_mb * 1024 * 1024


def _is_public_ip(ip: str) -> bool:
    a = ipaddress.ip_address(ip)
    return not (
        a.is_private
        or a.is_loopback
        or a.is_link_local
        or a.is_multicast
        or a.is_reserved
        or a.is_unspecified
    )


def check_public_host(host: str) -> None:
    """Refuse hosts that resolve to non-public addresses (SSRF guard for user-supplied links)."""
    if not host or host.lower() in ("localhost",) or host.lower().endswith((".local", ".internal")):
        raise DiscoveryError("That address points to a local or private network, which is not allowed.")
    try:
        infos = socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
    except OSError as e:
        raise DiscoveryError(f"Could not resolve the host '{host}'.") from e
    ips = {str(i[4][0]) for i in infos}
    if not ips or not all(_is_public_ip(ip) for ip in ips):
        raise DiscoveryError("That address points to a local or private network, which is not allowed.")


def _check_url(url: str, trusted_hosts: tuple[str, ...]) -> str:
    p = urlparse(url)
    if p.scheme != "https":
        raise DiscoveryError("Only https:// links are allowed.")
    if p.username or p.password:
        raise DiscoveryError("Links with embedded user names or passwords are not allowed.")
    host = (p.hostname or "").lower()
    if not any(host == h or host.endswith("." + h) for h in trusted_hosts):
        check_public_host(host)
    return host


def get(
    url: str,
    *,
    trusted_hosts: tuple[str, ...] = (),
    limit: int | None = None,
    timeout: int = 60,
    method: str = "GET",
    json_body: dict[str, Any] | None = None,
    auth: Any = None,
    headers: dict[str, str] | None = None,
    session: Any = None,
) -> tuple[bytes, str]:
    """Download ``url`` with the guards above; returns (body, final_url). Auth is sent to the first host only."""
    limit = limit or max_bytes()
    sess = session or requests
    first_host = _check_url(url, trusted_hosts)
    hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
    for _ in range(MAX_REDIRECTS + 1):
        host = _check_url(url, trusted_hosts)
        same = host == first_host
        try:
            r = sess.request(
                method,
                url,
                json=json_body,
                auth=auth if same else None,
                headers=hdrs if same else {"User-Agent": USER_AGENT},
                timeout=timeout,
                stream=True,
                allow_redirects=False,
            )
        except requests.RequestException as e:
            raise DiscoveryError(f"Could not reach {host}: {type(e).__name__}.") from e
        if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("Location"):
            url = urljoin(url, r.headers["Location"])
            if r.status_code == 303 or (r.status_code in (301, 302) and method != "GET"):
                method, json_body = "GET", None
            r.close()
            continue
        if r.status_code in (401, 403):
            raise DiscoveryError(
                f"{host} refused the request (HTTP {r.status_code}). Check access or credentials."
            )
        if r.status_code == 404:
            raise DiscoveryError(f"{host} has no file at that address (HTTP 404).")
        if r.status_code >= 400:
            raise DiscoveryError(f"{host} returned HTTP {r.status_code}.")
        declared = r.headers.get("Content-Length")
        if declared and declared.isdigit() and int(declared) > limit:
            r.close()
            raise DiscoveryError(f"The file is larger than the {limit // (1024 * 1024)} MB limit.")
        buf = io.BytesIO()
        for chunk in r.iter_content(64 * 1024):
            buf.write(chunk)
            if buf.tell() > limit:
                r.close()
                raise DiscoveryError(f"The file is larger than the {limit // (1024 * 1024)} MB limit.")
        return buf.getvalue(), url
    raise DiscoveryError("Too many redirects.")


def unpack(data: bytes, name: str) -> tuple[bytes, str, str]:
    """Return (tabular bytes, inner filename, note). Opens .zip/.gz in memory; plain files pass through."""
    limit = max_bytes()
    if data[:4] == b"PK\x03\x04" and not name.lower().endswith(".xlsx"):
        try:
            zf = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile as e:
            raise DiscoveryError("The archive is damaged.") from e
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_MEMBERS:
            raise DiscoveryError("The archive has too many files.")
        tab = [i for i in infos if not i.is_dir() and i.filename.lower().endswith(TABULAR_EXT)]
        if not tab:
            raise DiscoveryError("The archive contains no CSV, TSV or XLSX file.")
        ok = [
            i for i in tab if i.file_size <= limit and i.file_size <= max(1, i.compress_size) * MAX_ZIP_RATIO
        ]
        if not ok:
            raise DiscoveryError(
                f"Every table in the archive is larger than the {limit // (1024 * 1024)} MB limit."
            )
        pick = max(ok, key=lambda i: i.file_size)
        with zf.open(pick) as fh:
            body = fh.read(limit + 1)
        if len(body) > limit:
            raise DiscoveryError("The table in the archive is larger than the size limit.")
        others = [i.filename for i in tab if i is not pick]
        note = f"Archive contained {len(tab)} table file(s); loaded the largest, '{pick.filename}'."
        if others:
            note += " Others: " + ", ".join(others[:8]) + ("…" if len(others) > 8 else "")
        return body, pick.filename.rsplit("/", 1)[-1], note
    if data[:2] == b"\x1f\x8b":
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as g:
            body = g.read(limit + 1)
        if len(body) > limit:
            raise DiscoveryError("The decompressed file is larger than the size limit.")
        inner = name[:-3] if name.lower().endswith(".gz") else name
        return body, inner, "Decompressed a .gz file."
    return data, name, ""


def filename_from_url(url: str, default: str = "dataset.csv") -> str:
    last = urlparse(url).path.rstrip("/").rsplit("/", 1)[-1]
    return last or default
