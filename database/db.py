"""SQLite persistence with versioned migrations. Files live under data/projects/<project_id>/."""

from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.config import get_settings

MIGRATIONS: list[str] = [
    # v1: initial schema
    """
    CREATE TABLE projects (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        topic TEXT NOT NULL,
        mode TEXT NOT NULL DEFAULT 'guided',
        stage TEXT NOT NULL DEFAULT 'planned',
        stages_done TEXT NOT NULL DEFAULT '[]',
        plan_json TEXT,
        target TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE TABLE datasets (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        filename TEXT NOT NULL,
        path TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        load_report_json TEXT NOT NULL,
        source TEXT NOT NULL DEFAULT 'upload',
        license TEXT NOT NULL DEFAULT 'user-provided',
        is_active INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL
    );
    CREATE TABLE cleaning_steps (
        id TEXT PRIMARY KEY,
        dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
        position INTEGER NOT NULL,
        op_json TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE runs (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        kind TEXT NOT NULL,
        status TEXT NOT NULL,
        params_json TEXT NOT NULL DEFAULT '{}',
        result_json TEXT NOT NULL DEFAULT '{}',
        meta_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    );
    CREATE TABLE artifacts (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        run_id TEXT,
        kind TEXT NOT NULL,
        path TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    """,
]


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_id() -> str:
    return uuid.uuid4().hex[:12]


class Database:
    def __init__(self, path: Path | None = None) -> None:
        s = get_settings()
        self.path = path or s.db_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.projects_dir = self.path.parent / "projects"
        self.migrate()

    @contextmanager
    def conn(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        try:
            yield con
            con.commit()
        finally:
            con.close()

    def migrate(self) -> int:
        with self.conn() as con:
            version = con.execute("PRAGMA user_version").fetchone()[0]
            for i, sql in enumerate(MIGRATIONS[version:], start=version + 1):
                con.executescript(sql)
                con.execute(f"PRAGMA user_version = {int(i)}")
            return int(con.execute("PRAGMA user_version").fetchone()[0])

    # ---- generic helpers -------------------------------------------------
    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with self.conn() as con:
            con.execute(sql, params)

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self.conn() as con:
            return [dict(r) for r in con.execute(sql, params).fetchall()]

    def project_dir(self, project_id: str) -> Path:
        if not project_id.isalnum():
            raise ValueError("invalid project id")
        d = self.projects_dir / project_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ---- projects --------------------------------------------------------
    def create_project(self, name: str, topic: str, plan: dict[str, Any] | None, mode: str = "guided") -> str:
        pid = new_id()
        t = now()
        self.execute(
            "INSERT INTO projects (id,name,topic,mode,plan_json,created_at,updated_at) VALUES (?,?,?,?,?,?,?)",
            (pid, name[:200], topic[:2000], mode, json.dumps(plan) if plan else None, t, t),
        )
        self.project_dir(pid)
        return pid

    def get_project(self, pid: str) -> dict[str, Any] | None:
        rows = self.query("SELECT * FROM projects WHERE id=?", (pid,))
        if not rows:
            return None
        p = rows[0]
        p["stages_done"] = json.loads(p["stages_done"])
        p["plan"] = json.loads(p["plan_json"]) if p["plan_json"] else None
        return p

    def list_projects(self) -> list[dict[str, Any]]:
        return self.query(
            "SELECT id,name,topic,mode,stage,created_at,updated_at FROM projects ORDER BY updated_at DESC"
        )

    def update_project(self, pid: str, **fields: Any) -> None:
        allowed = {"name", "mode", "stage", "stages_done", "plan_json", "target"}
        sets, vals = [], []
        for k, v in fields.items():
            if k not in allowed:
                raise ValueError(f"cannot update {k}")
            sets.append(f"{k}=?")
            vals.append(json.dumps(v) if k == "stages_done" else v)
        sets.append("updated_at=?")
        vals.append(now())
        self.execute(f"UPDATE projects SET {', '.join(sets)} WHERE id=?", (*vals, pid))  # noqa: S608

    def delete_project(self, pid: str) -> None:
        self.execute("DELETE FROM projects WHERE id=?", (pid,))
        d = self.projects_dir / pid
        if pid.isalnum() and d.exists():
            for f in d.rglob("*"):
                if f.is_file():
                    f.chmod(0o644)
            shutil.rmtree(d)

    # ---- datasets --------------------------------------------------------
    def add_dataset(
        self,
        pid: str,
        filename: str,
        path: Path,
        sha256: str,
        report: dict[str, Any],
        source: str = "upload",
        license: str = "user-provided",
    ) -> str:
        did = new_id()
        with self.conn() as con:
            con.execute("UPDATE datasets SET is_active=0 WHERE project_id=?", (pid,))
            con.execute(
                "INSERT INTO datasets (id,project_id,filename,path,sha256,load_report_json,source,license,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (did, pid, filename, str(path), sha256, json.dumps(report), source, license, now()),
            )
        return did

    def update_dataset_report(self, did: str, report: dict[str, Any]) -> None:
        self.execute("UPDATE datasets SET load_report_json=? WHERE id=?", (json.dumps(report), did))

    def active_dataset(self, pid: str) -> dict[str, Any] | None:
        rows = self.query("SELECT * FROM datasets WHERE project_id=? AND is_active=1", (pid,))
        if not rows:
            return None
        d = rows[0]
        d["load_report"] = json.loads(d["load_report_json"])
        return d

    # ---- cleaning steps --------------------------------------------------
    def steps(self, did: str, status: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM cleaning_steps WHERE dataset_id=?"
        params: tuple[Any, ...] = (did,)
        if status:
            sql += " AND status=?"
            params = (did, status)
        rows = self.query(sql + " ORDER BY position", params)
        for r in rows:
            r["op"] = json.loads(r["op_json"])
        return rows

    def add_step(self, did: str, op: dict[str, Any], status: str) -> str:
        sid = new_id()
        with self.conn() as con:
            pos = con.execute(
                "SELECT COALESCE(MAX(position),0)+1 FROM cleaning_steps WHERE dataset_id=?", (did,)
            ).fetchone()[0]
            con.execute(
                "INSERT INTO cleaning_steps (id,dataset_id,position,op_json,status,created_at) VALUES (?,?,?,?,?,?)",
                (sid, did, pos, json.dumps(op), status, now()),
            )
        return sid

    def set_step_status(self, sid: str, status: str) -> None:
        self.execute("UPDATE cleaning_steps SET status=? WHERE id=?", (status, sid))

    # ---- runs & artifacts ------------------------------------------------
    def add_run(
        self,
        pid: str,
        kind: str,
        status: str,
        params: dict[str, Any],
        result: dict[str, Any],
        meta: dict[str, Any],
    ) -> str:
        rid = new_id()
        self.execute(
            "INSERT INTO runs (id,project_id,kind,status,params_json,result_json,meta_json,created_at) VALUES (?,?,?,?,?,?,?,?)",
            (
                rid,
                pid,
                kind,
                status,
                json.dumps(params, default=str),
                json.dumps(result, default=str),
                json.dumps(meta, default=str),
                now(),
            ),
        )
        return rid

    def latest_run(self, pid: str, kind: str) -> dict[str, Any] | None:
        rows = self.query(
            "SELECT * FROM runs WHERE project_id=? AND kind=? ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (pid, kind),
        )
        if not rows:
            return None
        r = rows[0]
        for k in ("params", "result", "meta"):
            r[k] = json.loads(r[f"{k}_json"])
        return r

    def runs(self, pid: str) -> list[dict[str, Any]]:
        return self.query(
            "SELECT id,kind,status,created_at,meta_json FROM runs WHERE project_id=? ORDER BY created_at DESC, rowid DESC",
            (pid,),
        )

    def add_artifact(self, pid: str, kind: str, path: Path, run_id: str | None = None) -> str:
        aid = new_id()
        self.execute(
            "INSERT INTO artifacts (id,project_id,run_id,kind,path,created_at) VALUES (?,?,?,?,?,?)",
            (aid, pid, run_id, kind, str(path), now()),
        )
        return aid

    def artifacts(self, pid: str) -> list[dict[str, Any]]:
        return self.query(
            "SELECT * FROM artifacts WHERE project_id=? ORDER BY created_at DESC, rowid DESC", (pid,)
        )

    # ---- settings --------------------------------------------------------
    def get_setting(self, key: str, default: str = "") -> str:
        rows = self.query("SELECT value FROM settings WHERE key=?", (key,))
        return rows[0]["value"] if rows else default

    def set_setting(self, key: str, value: str) -> None:
        self.execute(
            "INSERT INTO settings (key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
