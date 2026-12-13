"""Public dataset import. Network calls are replaced by a fake session that returns responses shaped like each
source's documented API (OpenML JSON v1, UCI api/dataset, Kaggle kagglesdk); no request leaves the machine."""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any

import pytest

from core.planner import plan_project
from discovery import DatasetCandidate, DiscoveryError, get_source
from discovery import fetch as fetchmod
from discovery.fetch import unpack
from discovery.url import normalise

CSV = b"a,b,label\n1,2,x\n3,4,y\n5,6,x\n"


class Resp:
    def __init__(self, status: int = 200, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
        self.status_code, self.body, self.headers = status, body, headers or {}

    def iter_content(self, n: int):
        for i in range(0, len(self.body), n):
            yield self.body[i : i + n]

    def close(self) -> None:
        pass


class FakeSession:
    def __init__(self, routes: dict[str, Resp]) -> None:
        self.routes, self.calls = routes, []

    def request(self, method: str, url: str, **kw: Any) -> Resp:
        self.calls.append((method, url, kw))
        for prefix, resp in self.routes.items():
            if url.startswith(prefix):
                return resp
        return Resp(404)


@pytest.fixture(autouse=True)
def _public_dns(monkeypatch):
    # Pretend every non-trusted host resolves to a public address unless a test says otherwise.
    monkeypatch.setattr(
        fetchmod.socket, "getaddrinfo", lambda *a, **k: [(0, 0, 0, "", ("93.184.216.34", 443))]
    )


def test_url_rewrites_github_blob_and_downloads():
    assert (
        normalise("https://github.com/o/r/blob/main/d/x.csv")
        == "https://raw.githubusercontent.com/o/r/main/d/x.csv"
    )
    s = FakeSession({"https://raw.githubusercontent.com/o/r/main/x.csv": Resp(body=CSV)})
    src = get_source("url", s)
    cand = src.search("https://github.com/o/r/blob/main/x.csv")[0]
    got = src.download(cand)
    assert got.data == CSV and got.filename == "x.csv"


@pytest.mark.parametrize(
    "url",
    ["http://x.org/a.csv", "https://user:pw@x.org/a.csv", "ftp://x.org/a.csv", "https://localhost/a.csv"],
)
def test_url_rejects_unsafe_links(url):
    src = get_source("url", FakeSession({}))
    with pytest.raises(DiscoveryError):
        src.download(DatasetCandidate(source="url", id=url, title="a"))


def test_private_address_and_redirect_to_private_are_blocked(monkeypatch):
    monkeypatch.setattr(fetchmod.socket, "getaddrinfo", lambda h, *a, **k: [(0, 0, 0, "", ("10.0.0.5", 443))])
    with pytest.raises(DiscoveryError, match="private"):
        fetchmod.get("https://intranet.example/a.csv", session=FakeSession({}))

    def resolve(h, *a, **k):
        return [(0, 0, 0, "", ("169.254.169.254" if h == "evil.example" else "93.184.216.34", 443))]

    monkeypatch.setattr(fetchmod.socket, "getaddrinfo", resolve)
    s = FakeSession({"https://ok.example/": Resp(302, headers={"Location": "https://evil.example/meta"})})
    with pytest.raises(DiscoveryError, match="private"):
        fetchmod.get("https://ok.example/a.csv", session=s)


def test_size_limit_enforced_while_streaming():
    big = Resp(body=b"x" * 5000)
    with pytest.raises(DiscoveryError, match="limit"):
        fetchmod.get("https://ok.example/a.csv", limit=1000, session=FakeSession({"https://ok.example": big}))
    lying = Resp(body=b"x", headers={"Content-Length": "999999999"})
    with pytest.raises(DiscoveryError, match="limit"):
        fetchmod.get("https://ok.example/a.csv", session=FakeSession({"https://ok.example": lying}))


def test_auth_not_forwarded_to_redirect_host():
    s = FakeSession(
        {
            "https://api.kaggle.com/": Resp(302, headers={"Location": "https://storage.example/f.zip"}),
            "https://storage.example/": Resp(body=CSV),
        }
    )
    fetchmod.get(
        "https://api.kaggle.com/v1/x",
        trusted_hosts=("kaggle.com",),
        method="POST",
        json_body={"a": 1},
        headers={"Authorization": "Bearer secret"},
        session=s,
    )
    (_, _, first), (m2, _, second) = s.calls
    assert first["headers"]["Authorization"] == "Bearer secret"
    assert "Authorization" not in second["headers"] and second["auth"] is None and m2 == "GET"


def _zip(files: dict[str, bytes]) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for n, d in files.items():
            z.writestr(n, d)
    return b.getvalue()


def test_unpack_zip_picks_largest_table_and_ignores_paths():
    data, name, note = unpack(
        _zip({"../../etc/small.csv": b"a\n1\n", "dir/big.csv": CSV, "readme.md": b"hi"}), "d.zip"
    )
    assert data == CSV and name == "big.csv" and "small.csv" in note
    with pytest.raises(DiscoveryError, match="no CSV"):
        unpack(_zip({"readme.md": b"hi"}), "d.zip")


def test_unpack_zip_bomb_rejected():
    with pytest.raises(DiscoveryError, match="limit"):
        unpack(_zip({"bomb.csv": b"0" * (60 * 1024 * 1024)}), "d.zip")


OML_DESC = {
    "data_set_description": {
        "id": "61",
        "name": "iris",
        "version": "1",
        "format": "ARFF",
        "licence": "Public",
        "url": "https://api.openml.org/data/v1/download/61/iris.arff",
        "default_target_attribute": "class",
        "description": "Iris",
    }
}
ARFF = b"""@RELATION iris
@ATTRIBUTE sepallength REAL
@ATTRIBUTE class {Iris-setosa,Iris-versicolor}
@DATA
5.1,Iris-setosa
?,Iris-versicolor
"""


def test_openml_search_by_name_and_download_converts_arff():
    listing = {
        "data": {
            "dataset": [
                {
                    "did": 61,
                    "name": "iris",
                    "version": 1,
                    "format": "ARFF",
                    "quality": [{"name": "NumberOfInstances", "value": "150.0"}],
                },
                {"did": 969, "name": "iris", "version": 3, "format": "ARFF", "quality": []},
                {"did": 31, "name": "credit-g", "version": 1, "format": "ARFF", "quality": []},
            ]
        }
    }
    s = FakeSession(
        {
            "https://www.openml.org/api/v1/json/data/list": Resp(body=json.dumps(listing).encode()),
            "https://www.openml.org/api/v1/json/data/61": Resp(body=json.dumps(OML_DESC).encode()),
            "https://api.openml.org/data/v1/download/61": Resp(body=ARFF),
        }
    )
    from discovery import openml

    openml._CATALOGUE.update(at=0.0, rows=[])
    src = get_source("openml", s)
    hits = src.search("iris")
    assert [h.id for h in hits] == ["61", "969"] and hits[0].rows == 150
    full = src.describe("61")
    assert full is not None and full.target_hint == "class" and full.license == "Public"
    got = src.download(full)
    assert got.data.decode().splitlines() == ["sepallength,class", "5.1,Iris-setosa", ",Iris-versicolor"]


def test_uci_search_describe_download():
    meta = {
        "status": 200,
        "data": {
            "uci_id": 53,
            "name": "Iris",
            "abstract": "Classic",
            "num_instances": 150,
            "num_features": 4,
            "data_url": "https://archive.ics.uci.edu/static/public/53/data.csv",
            "repository_url": "https://archive.ics.uci.edu/dataset/53/iris",
            "target_col": ["class"],
        },
    }
    s = FakeSession(
        {
            "https://archive.ics.uci.edu/api/datasets/list": Resp(
                body=json.dumps({"status": 200, "data": [{"id": 53, "name": "Iris"}]}).encode()
            ),
            "https://archive.ics.uci.edu/api/dataset?": Resp(body=json.dumps(meta).encode()),
            "https://archive.ics.uci.edu/static/public/53/data.csv": Resp(body=CSV),
        }
    )
    src = get_source("uci", s)
    assert src.search("iris")[0].id == "53"
    full = src.describe("53")  # type: ignore[attr-defined]
    assert full.rows == 150 and full.target_hint == "class" and "unknown" in full.license
    got = src.download(full)
    assert got.data == CSV and got.filename == "uci_53_data.csv"


def test_kaggle_requires_credentials(monkeypatch):
    for k in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(DiscoveryError, match="API token"):
        get_source("kaggle", FakeSession({})).search("churn")


def test_kaggle_search_and_download(monkeypatch):
    monkeypatch.setenv("KAGGLE_API_TOKEN", "tok")
    listing = {
        "datasets": [
            {"ref": "acme/telco-churn", "title": "Telco churn", "totalBytes": 1000, "licenseName": "CC0-1.0"}
        ]
    }
    s = FakeSession(
        {
            "https://api.kaggle.com/v1/datasets.DatasetApiService/ListDatasets": Resp(
                body=json.dumps(listing).encode()
            ),
            "https://api.kaggle.com/v1/datasets.DatasetApiService/DownloadDataset": Resp(
                302, headers={"Location": "https://storage.example/telco.zip"}
            ),
            "https://storage.example/telco.zip": Resp(body=_zip({"telco.csv": CSV})),
        }
    )
    src = get_source("kaggle", s)
    cand = src.search("churn")[0]
    assert cand.id == "acme/telco-churn" and cand.license == "CC0-1.0"
    got = src.download(cand)
    assert got.data == CSV and got.filename == "telco.csv"
    assert s.calls[0][2]["json"] == {"search": "churn", "pageSize": 20}
    assert s.calls[1][2]["json"] == {"ownerSlug": "acme", "datasetSlug": "telco-churn"}
    with pytest.raises(DiscoveryError):
        src.download(DatasetCandidate(source="kaggle", id="../../x", title="x"))


def test_service_import_goes_through_upload_validation(svc, monkeypatch):
    monkeypatch.setattr(svc.settings, "demo_mode", False)
    monkeypatch.setattr(svc.settings, "public_data", True)
    s = FakeSession({"https://data.example/": Resp(body=CSV)})
    pid = svc.create_project("p", plan_project("Customer churn prediction"))
    cand = svc.search_public("url", "https://data.example/x.csv", session=s)[0]
    did, rep, _ = svc.import_public(pid, cand, session=s)
    ds = svc.db.active_dataset(pid)
    assert rep.n_rows == 3 and ds["source"].startswith("web link · https://data.example/x.csv")
    assert "data_loaded" in svc.db.get_project(pid)["stages_done"]
    # A binary file pretending to be CSV is rejected by the same content check as uploads.
    from core.loader import LoaderError

    bad = FakeSession({"https://data.example/": Resp(body=b"\x7fELF\x00\x00binary")})
    with pytest.raises((LoaderError, DiscoveryError)):
        svc.import_public(pid, cand, session=bad)


def test_public_import_off_in_demo_mode(svc, monkeypatch):
    monkeypatch.setattr(svc.settings, "demo_mode", True)
    with pytest.raises(DiscoveryError, match="off"):
        svc.search_public("openml", "iris")
