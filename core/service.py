"""Application service layer: orchestrates core logic + persistence. No Streamlit imports."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from core import workflow
from core.cleaner import CleaningOp, Suggestion, apply_steps, generate_script, suggest
from core.config import get_settings
from core.loader import LoaderError, inspect_file, read_frame, save_upload
from core.planner import JsonLLM, plan_project
from core.profiler import profile_dataset
from core.schemas import DatasetProfile, LoadOptions, LoadReport, PlannerResult
from database.db import Database

if TYPE_CHECKING:
    from engines.automl import AutoMLConfig, AutoMLResult
    from engines.eda import EDAResult
    from engines.facts import FactsPack
    from engines.insight import InsightReport

_FRAME_CACHE: OrderedDict[str, pd.DataFrame] = OrderedDict()
_CACHE_SIZE = 6


def _cache_get(key: str) -> pd.DataFrame | None:
    if key in _FRAME_CACHE:
        _FRAME_CACHE.move_to_end(key)
        return _FRAME_CACHE[key].copy()
    return None


def _cache_put(key: str, df: pd.DataFrame) -> None:
    _FRAME_CACHE[key] = df.copy()
    while len(_FRAME_CACHE) > _CACHE_SIZE:
        _FRAME_CACHE.popitem(last=False)


class ProjectService:
    def __init__(self, db: Database | None = None, llm: JsonLLM | None = None) -> None:
        self.db = db or Database()
        self.llm = llm
        self.settings = get_settings()

    # ---- projects ---------------------------------------------------------
    def plan(self, topic: str) -> PlannerResult:
        return plan_project(topic, self.llm)

    def create_project(self, name: str, result: PlannerResult, mode: str = "guided") -> str:
        plan = result.model_dump() if result.status == "ok" else None
        pid = self.db.create_project(
            name or result.english_topic[:60] or "Untitled project", result.original_topic, plan, mode
        )
        self.mark_done(pid, "planned")
        return pid

    def mark_done(self, pid: str, stage: workflow.Stage) -> None:
        p = self.db.get_project(pid)
        assert p is not None
        done = workflow.complete(stage, p["stages_done"])
        self.db.update_project(pid, stages_done=done, stage=workflow.current_stage(done))

    def invalidate_after(self, pid: str, stage: workflow.Stage) -> None:
        p = self.db.get_project(pid)
        assert p is not None
        done = workflow.invalidate_after(stage, p["stages_done"])
        self.db.update_project(pid, stages_done=done, stage=workflow.current_stage(done))

    # ---- datasets ---------------------------------------------------------
    def upload(
        self, pid: str, data: bytes, filename: str, source: str = "upload", license: str = "user-provided"
    ) -> tuple[str, LoadReport]:
        digest = hashlib.sha256(data).hexdigest()[:10]
        dest = self.db.project_dir(pid) / "original" / digest
        path = save_upload(data, dest, filename)
        _, report = inspect_file(path)
        did = self.db.add_dataset(pid, path.name, path, report.sha256, report.model_dump(), source, license)
        self.invalidate_after(pid, "planned")
        self.mark_done(pid, "data_loaded")
        return did, report

    def search_public(self, source: str, query: str, session: Any = None) -> list[Any]:
        """Search a public source (OpenML, UCI, Kaggle) or validate a direct link. Sends only the query text."""
        from discovery import DiscoveryError, get_source

        if not self.settings.public_data_enabled:
            raise DiscoveryError(
                "Public dataset import is turned off (demo/offline mode or INSIGHTFORGE_PUBLIC_DATA=false)."
            )
        return get_source(source, session).search(query[:300])

    def describe_public(self, cand: Any, session: Any = None) -> Any:
        """Fill in details (rows, licence, target) for a search hit when the source has a detail call."""
        from discovery import get_source

        src = get_source(cand.source, session)
        describe = getattr(src, "describe", None)
        full = describe(cand.id) if describe else None
        return full or cand

    def import_public(self, pid: str, cand: Any, session: Any = None) -> tuple[str, LoadReport, Any]:
        """Download a public dataset and load it through exactly the same validation as a manual upload."""
        from datetime import UTC, datetime

        from discovery import DiscoveryError, get_source

        if not self.settings.public_data_enabled:
            raise DiscoveryError(
                "Public dataset import is turned off (demo/offline mode or INSIGHTFORGE_PUBLIC_DATA=false)."
            )
        got = get_source(cand.source, session).download(cand)
        when = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        label = {"openml": "OpenML", "uci": "UCI", "kaggle": "Kaggle", "url": "web link"}[cand.source]
        source = (
            f"{label} {cand.id if cand.source != 'url' else ''}".strip() + f" · {got.url} · retrieved {when}"
        )
        did, report = self.upload(
            pid, got.data, got.filename, source=source[:500], license=cand.license[:200]
        )
        return did, report, got

    def reinspect(self, pid: str, **kwargs: Any) -> LoadReport:
        """Re-read with user-chosen options (encoding, delimiter, sheet, header row); resets cleaning."""
        ds = self.db.active_dataset(pid)
        if ds is None:
            raise LoaderError("No dataset uploaded yet.")
        _, report = inspect_file(Path(ds["path"]), **kwargs)
        self.db.update_dataset_report(ds["id"], report.model_dump())
        for st in self.db.steps(ds["id"]):
            self.db.set_step_status(st["id"], "discarded")
        self.invalidate_after(pid, "data_loaded")
        return report

    def dataset(self, pid: str) -> tuple[dict[str, Any], LoadReport] | None:
        ds = self.db.active_dataset(pid)
        if ds is None:
            return None
        return ds, LoadReport.model_validate(ds["load_report"])

    def original_frame(self, pid: str) -> pd.DataFrame:
        got = self.dataset(pid)
        if got is None:
            raise LoaderError("No dataset uploaded yet.")
        ds, report = got
        return self._read(Path(ds["path"]), report.options, report.sha256)

    def _read(self, path: Path, opts: LoadOptions, sha: str) -> pd.DataFrame:
        key = sha + hashlib.sha256(opts.model_dump_json().encode()).hexdigest()
        df = _cache_get(key)
        if df is None:
            df = read_frame(path, opts)
            _cache_put(key, df)
        return df

    def profile(self, pid: str, df: pd.DataFrame | None = None) -> DatasetProfile:
        p = self.db.get_project(pid)
        hint = (p or {}).get("target")
        frame = self.original_frame(pid) if df is None else df
        return profile_dataset(frame, target_hint=hint)

    def set_target(self, pid: str, target: str | None) -> None:
        self.db.update_project(pid, target=target)

    @staticmethod
    def frame_key(df: pd.DataFrame) -> str:
        return hashlib.sha256(
            pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
            + json.dumps(list(map(str, df.columns))).encode()
        ).hexdigest()[:16]

    # ---- cleaning ---------------------------------------------------------
    def _active_id(self, pid: str) -> str:
        ds = self.db.active_dataset(pid)
        if ds is None:
            raise LoaderError("No dataset uploaded yet.")
        return str(ds["id"])

    def approved_ops(self, pid: str) -> list[CleaningOp]:
        return [CleaningOp.model_validate(s["op"]) for s in self.db.steps(self._active_id(pid), "approved")]

    def history(self, pid: str) -> list[dict[str, Any]]:
        return [
            {
                "id": s["id"],
                "position": s["position"],
                "status": s["status"],
                **CleaningOp.model_validate(s["op"]).model_dump(),
            }
            for s in self.db.steps(self._active_id(pid))
            if s["status"] != "discarded"
        ]

    def working_frame(self, pid: str, skip_learned: bool = False) -> pd.DataFrame:
        ops = self.approved_ops(pid)
        base = self.original_frame(pid)
        key = (
            "w"
            + hashlib.sha256(
                (
                    self.frame_key(base) + json.dumps([o.model_dump() for o in ops]) + str(skip_learned)
                ).encode()
            ).hexdigest()
        )
        df = _cache_get(key)
        if df is None:
            df = apply_steps(base, ops, skip_learned=skip_learned)
            _cache_put(key, df)
        return df

    def suggestions(self, pid: str) -> list[Suggestion]:
        df = self.working_frame(pid)
        p = self.db.get_project(pid) or {}
        decided = {
            (CleaningOp.model_validate(s["op"]).kind, CleaningOp.model_validate(s["op"]).params.get("column"))
            for s in self.db.steps(self._active_id(pid))
            if s["status"] == "rejected"
        }
        return [s for s in suggest(df, target=p.get("target")) if (s.kind, s.column) not in decided]

    def _after_cleaning_change(self, pid: str) -> None:
        p = self.db.get_project(pid)
        if p and "cleaned" in p["stages_done"]:
            self.invalidate_after(pid, "profiled")

    def approve(self, pid: str, op: CleaningOp) -> str:
        did = self._active_id(pid)
        for s in self.db.steps(did, "undone"):
            self.db.set_step_status(s["id"], "discarded")  # new action clears the redo stack
        sid = self.db.add_step(did, op.model_dump(), "approved")
        self._after_cleaning_change(pid)
        return sid

    def reject(self, pid: str, op: CleaningOp) -> str:
        return self.db.add_step(self._active_id(pid), op.model_dump(), "rejected")

    def undo(self, pid: str) -> bool:
        approved = self.db.steps(self._active_id(pid), "approved")
        if not approved:
            return False
        self.db.set_step_status(approved[-1]["id"], "undone")
        self._after_cleaning_change(pid)
        return True

    def redo(self, pid: str) -> bool:
        undone = self.db.steps(self._active_id(pid), "undone")
        if not undone:
            return False
        self.db.set_step_status(undone[0]["id"], "approved")
        self._after_cleaning_change(pid)
        return True

    def can_redo(self, pid: str) -> bool:
        return bool(self.db.steps(self._active_id(pid), "undone"))

    def cleaning_script(self, pid: str) -> str:
        got = self.dataset(pid)
        assert got is not None
        ds, rep = got
        return generate_script(rep.options, ds["filename"], rep.sha256, self.approved_ops(pid))

    def finish_cleaning(self, pid: str) -> None:
        self.mark_done(pid, "cleaned")

    def verify_script(self, pid: str) -> tuple[bool, str]:
        """Replay the generated script on the original file in a separate process and compare outputs."""
        import subprocess
        import sys
        import tempfile

        got = self.dataset(pid)
        assert got is not None
        ds, _ = got
        script = self.cleaning_script(pid)
        expected = self.working_frame(pid).to_csv(index=False)
        with tempfile.TemporaryDirectory() as tmp:
            sp, out = Path(tmp) / "clean_data.py", Path(tmp) / "out.csv"
            sp.write_text(script, encoding="utf-8")
            r = subprocess.run(  # noqa: S603 - runs our own generated script, not user content
                [sys.executable, "-I", str(sp), ds["path"], str(out)],
                capture_output=True,
                text=True,
                timeout=300,
                cwd=tmp,
            )
            if r.returncode != 0:
                return False, r.stderr[-500:]
            ok = out.read_text(encoding="utf-8") == expected
            return (
                ok,
                "Replay output is identical to the cleaned dataset." if ok else "Replay output differs.",
            )

    # ---- EDA & insights -----------------------------------------------------
    def analysis_df(self, pid: str) -> tuple[pd.DataFrame, bool]:
        from core.loader import analysis_frame

        return analysis_frame(self.working_frame(pid))

    def run_eda(self, pid: str) -> EDAResult:
        from engines.eda import compute_eda

        df, sampled = self.analysis_df(pid)
        p = self.db.get_project(pid) or {}
        target = p.get("target") if p.get("target") in df.columns else None
        eda = compute_eda(df, profile_dataset(df), target)
        if sampled:
            eda.notes.insert(
                0, f"EDA uses a random sample of {len(df):,} rows (seed {self.settings.random_seed})."
            )
        self.db.add_run(
            pid, "eda", "done", {"target": target, "sampled": sampled}, eda.model_dump(), {"rows": len(df)}
        )
        self.mark_done(pid, "eda")
        return eda

    def latest_eda(self, pid: str) -> EDAResult | None:
        from engines.eda import EDAResult

        r = self.db.latest_run(pid, "eda")
        return (
            EDAResult.model_validate(r["result"])
            if r and "eda" in (self.db.get_project(pid) or {}).get("stages_done", [])
            else None
        )

    def facts(self, pid: str) -> FactsPack:
        from engines.facts import build_facts_pack

        eda = self.latest_eda(pid) or self.run_eda(pid)
        df, sampled = self.analysis_df(pid)
        p = self.db.get_project(pid) or {}
        model = self.db.latest_run(pid, "automl") if "modeled" in p.get("stages_done", []) else None
        return build_facts_pack(
            profile_dataset(df),
            eda,
            eda.target,
            (model or {}).get("result", {}).get("summary"),
            len(self.approved_ops(pid)),
            sampled,
        )

    def run_insights(self, pid: str, send_sample: bool = False) -> InsightReport:
        from engines.insight import generate_insights

        facts = self.facts(pid)
        sample = None
        if send_sample and self.llm is not None:
            df, _ = self.analysis_df(pid)
            sample = json.loads(
                df.sample(min(5, len(df)), random_state=self.settings.random_seed).to_json(
                    orient="records", date_format="iso"
                )
            )
        if self.llm is not None and hasattr(self.llm, "reset_budget"):
            self.llm.reset_budget()
        rep = generate_insights(facts, self.llm, sample)
        self.db.add_run(
            pid,
            "insights",
            "done",
            {"send_sample": bool(sample)},
            {"report": rep.model_dump(), "facts": facts.model_dump()},
            {"source": rep.source, "provider": rep.provider, "model": rep.model, "attempts": rep.attempts},
        )
        self.mark_done(pid, "insights")
        return rep

    def latest_insights(self, pid: str) -> tuple[InsightReport, FactsPack] | None:
        from engines.facts import FactsPack
        from engines.insight import InsightReport

        r = self.db.latest_run(pid, "insights")
        if not r or "insights" not in (self.db.get_project(pid) or {}).get("stages_done", []):
            return None
        return InsightReport.model_validate(r["result"]["report"]), FactsPack.model_validate(
            r["result"]["facts"]
        )

    # ---- AutoML -------------------------------------------------------------
    def modelling_df(self, pid: str) -> tuple[pd.DataFrame, bool]:
        """Cleaned data WITHOUT learned steps (imputation/clipping are re-fit inside the ML pipeline)."""
        from core.loader import analysis_frame

        return analysis_frame(self.working_frame(pid, skip_learned=True))

    def run_automl(self, pid: str, cfg: AutoMLConfig, progress: Any = None) -> AutoMLResult:
        from engines.automl import run_automl

        df, sampled = self.modelling_df(pid)
        res = run_automl(df, cfg, progress)
        if sampled:
            res.warnings.insert(
                0, f"Modelling used a random sample of {len(df):,} rows (seed {self.settings.random_seed})."
            )
        cancelled = any(m.status == "cancelled" for m in res.models)
        self.db.add_run(
            pid,
            "automl",
            "cancelled" if cancelled else "done",
            cfg.model_dump(),
            {"result": res.model_dump(), "summary": res.summary},
            {"recommended": res.recommended, "primary_metric": res.primary_metric},
        )
        if not cancelled:
            self.mark_done(pid, "modeled")
        return res

    def latest_automl(self, pid: str) -> AutoMLResult | None:
        from engines.automl import AutoMLResult

        r = self.db.latest_run(pid, "automl")
        if not r or "modeled" not in (self.db.get_project(pid) or {}).get("stages_done", []):
            return None
        return AutoMLResult.model_validate(r["result"]["result"])

    # ---- report & artifacts ---------------------------------------------------
    def build_report(self, pid: str, verify: bool = True) -> dict[str, Path]:
        """Write the PDF and all downloadable artifacts for the current state; returns {kind: path}."""
        import platform
        import zipfile
        from datetime import UTC, datetime

        import sklearn

        from core.exporter import to_csv_bytes
        from reports.charts import eda_charts, model_charts
        from reports.pdf import build_pdf

        p = self.db.get_project(pid)
        assert p is not None
        got = self.dataset(pid)
        if got is None:
            raise LoaderError("No dataset uploaded yet.")
        ds, rep = got
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        out = self.db.project_dir(pid) / "artifacts" / stamp
        out.mkdir(parents=True, exist_ok=True)
        files: dict[str, Path] = {}
        cleaned = self.working_frame(pid)
        files["cleaned_csv"] = out / "cleaned.csv"
        files["cleaned_csv"].write_bytes(to_csv_bytes(cleaned, bom=True))
        files["script"] = out / "clean_data.py"
        files["script"].write_text(self.cleaning_script(pid), encoding="utf-8")
        verified = "not run"
        if verify and self.approved_ops(pid):
            ok, _msg = self.verify_script(pid)
            verified = "identical" if ok else "MISMATCH"
        elif not self.approved_ops(pid):
            verified = "no steps"
        eda = self.latest_eda(pid)
        df_an, _ = self.analysis_df(pid)
        charts_dir = out / "charts"
        e_charts = eda_charts(df_an, eda, charts_dir) if eda else []
        am = self.latest_automl(pid)
        m_charts = model_charts(am, charts_dir) if am else []
        for i, (_t, path) in enumerate(e_charts + m_charts):
            files[f"chart_{i}"] = path
        if am:
            rows = []
            for m in am.models:
                row: dict[str, Any] = {
                    "model": m.name,
                    "status": m.status,
                    "folds": m.folds_done,
                    "fit_seconds": m.fit_seconds,
                }
                for k, v in m.cv.items():
                    row[f"cv_{k}_mean"], row[f"cv_{k}_std"] = v["mean"], v["std"]
                for k, hv in m.holdout.items():
                    row[f"test_{k}"] = hv
                rows.append(row)
            files["model_csv"] = out / "model_results.csv"
            pd.DataFrame(rows).to_csv(files["model_csv"], index=False)
            files["model_json"] = out / "model_results.json"
            files["model_json"].write_text(
                json.dumps(am.model_dump(), indent=2, default=str), encoding="utf-8"
            )
        ins = self.latest_insights(pid)
        prof = self.profile(pid)
        limitations: list[str] = []
        if ins:
            limitations += ins[0].limitations
        elif eda:
            limitations += self.facts(pid).limitations
        if am:
            limitations += [x for x in am.summary.get("limitations", []) if x not in limitations]
        if rep.sampled_for_analysis:
            limitations.append(
                "Analyses used a seeded random sample because the dataset exceeds the row cap."
            )
        if not limitations:
            limitations.append("Only descriptive profiling and cleaning were performed.")
        recs = self._recommendations(prof, am)
        conclusion = self._conclusion(p, prof, am)
        repro = {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "random_seed": self.settings.random_seed,
            "analysis_row_cap": self.settings.max_analysis_rows,
            "load_options": rep.options.model_dump_json(exclude={"column_names"}),
            "source_sha256": rep.sha256,
            "cleaning_steps": len(self.approved_ops(pid)),
            "llm": f"{ins[0].provider}:{ins[0].model}"
            if ins and ins[0].model
            else "none (template insights)",
        }
        if am:
            repro.update({f"automl_{k}": v for k, v in am.reproducibility.items()})
        ctx = {
            "project": p,
            "generated": stamp,
            "dataset": {
                "filename": ds["filename"],
                "source": ds["source"],
                "license": ds["license"],
                "report": rep.model_dump(),
            },
            "profile": prof.model_dump(),
            "cleaning": self.history(pid),
            "script_verified": verified,
            "eda": eda.model_dump() if eda else None,
            "eda_charts": e_charts,
            "insights": ins[0].model_dump() if ins else None,
            "automl": am.model_dump() if am else None,
            "model_charts": m_charts,
            "limitations": limitations,
            "recommendations": recs,
            "conclusion": conclusion,
            "reproducibility": repro,
        }
        files["pdf"] = build_pdf(ctx, out / "report.pdf")
        files["bundle"] = out / "insightforge_artifacts.zip"
        with zipfile.ZipFile(files["bundle"], "w", zipfile.ZIP_DEFLATED) as zf:
            for k, f in files.items():
                if k != "bundle":
                    zf.write(f, f.relative_to(out))
        rid = self.db.add_run(
            pid, "report", "done", {}, {k: str(v) for k, v in files.items()}, {"script_verified": verified}
        )
        for k, f in files.items():
            self.db.add_artifact(pid, k, f, rid)
        self.mark_done(pid, "reported")
        return files

    def latest_report_files(self, pid: str) -> dict[str, Path]:
        r = self.db.latest_run(pid, "report")
        if not r:
            return {}
        return {k: Path(v) for k, v in r["result"].items() if Path(v).exists()}

    @staticmethod
    def _recommendations(prof: DatasetProfile, am: AutoMLResult | None) -> list[str]:
        recs = []
        hi = [c.name for c in prof.columns if c.pct_missing > 20]
        if hi:
            recs.append(f"Improve data collection for columns with heavy missingness ({', '.join(hi[:5])}).")
        if am:
            if not am.beats_baseline:
                recs.append(
                    "Models do not clearly beat the baseline: collect more informative features or more rows before relying on predictions."
                )
            if not am.clear_winner:
                recs.append(
                    f"Prefer the simpler model ({am.recommended}); differences between top models are within noise."
                )
            if am.config.exclude:
                recs.append(
                    "Confirm that excluded columns would really be unavailable at prediction time, and that remaining features are known before the outcome."
                )
            recs.append("Validate the chosen model on fresh data from a later period before deployment.")
        else:
            recs.append("Confirm a target column and run AutoML Studio to quantify predictive signal.")
        recs.append(
            "Treat all associations as hypotheses; test causal questions with experiments or causal-inference designs."
        )
        return recs

    @staticmethod
    def _conclusion(p: dict[str, Any], prof: DatasetProfile, am: AutoMLResult | None) -> str:
        txt = f"The dataset ({prof.n_rows} rows, {prof.n_cols} columns) was profiled and cleaned with a reproducible, verified script."
        if am:
            pm = am.primary_metric
            best = next(m for m in am.models if m.name == am.recommended)
            txt += (
                f" For the target '{am.config.target}', the recommended model is {am.recommended} with cross-validated {pm.upper()} "
                f"{best.cv[pm]['mean']:.3f} ± {best.cv[pm]['std']:.3f}"
                + ("." if am.beats_baseline else ", which does not clearly beat the baseline.")
            )
        return txt

    # ---- Automatic mode -------------------------------------------------------
    SAFE_AUTO_KINDS = (
        "drop_duplicates",
        "values_to_missing",
        "negatives_to_missing",
        "to_numeric",
        "parse_dates",
        "map_values",
        "normalize_text",
        "drop_columns",
        "drop_missing_rows",
    )

    def run_automatic(
        self, pid: str, exclude: list[str] | None = None, progress: Any = None
    ) -> dict[str, Any]:
        """Run the planned workflow after the user approved the dataset, target and leakage exclusions.

        Auto-approves only conservative cleaning steps (no imputation, no outlier handling, no ambiguous date
        orders, nothing removing >20% of rows); everything skipped is listed for the user to review.
        """
        from core.cleaner import ROW_LOSS_WARN, build_op

        def say(frac: float, msg: str) -> None:
            if progress is not None:
                progress(frac, msg)

        p = self.db.get_project(pid)
        assert p is not None
        if "profiled" not in p["stages_done"]:
            raise ValueError("Confirm the dataset and target first.")
        log: dict[str, Any] = {"approved": [], "skipped": [], "errors": []}
        say(0.05, "Cleaning: applying safe suggestions")
        seen: set[tuple[str, str | None]] = set()
        for _ in range(40):
            df = self.working_frame(pid)
            cand = [
                s
                for s in self.suggestions(pid)
                if (s.kind, s.column) not in seen
                and s.kind in self.SAFE_AUTO_KINDS
                and not (s.kind == "parse_dates" and s.options)
            ]
            for s in self.suggestions(pid):
                if (s.kind, s.column) not in seen and s not in cand:
                    seen.add((s.kind, s.column))
                    log["skipped"].append(s.title)
            if not cand:
                break
            s = cand[0]
            seen.add((s.kind, s.column))
            try:
                op = build_op(df, s)
            except ValueError as e:
                log["errors"].append(f"{s.title}: {e}")
                continue
            after = op.apply(df)
            if len(df) and (len(df) - len(after)) / len(df) > ROW_LOSS_WARN:
                log["skipped"].append(f"{op.title} (would remove more than 20% of rows)")
                continue
            self.approve(pid, op)
            log["approved"].append(op.title)
        self.finish_cleaning(pid)
        say(0.25, "Running EDA")
        self.run_eda(pid)
        say(0.4, "Generating insights")
        self.run_insights(pid)
        target = p.get("target")
        if target:
            from engines.automl import AutoMLConfig, validate_target

            mdf, _ = self.modelling_df(pid)
            if target in mdf.columns:
                chk = validate_target(mdf, target)
                if chk.ok:
                    cfg = AutoMLConfig(
                        target=target,
                        problem_type=chk.problem_type,
                        exclude=exclude or [],
                        seed=self.settings.random_seed,
                        class_weight=chk.imbalanced,
                    )

                    def prog(f: float, m: str) -> bool:
                        say(0.45 + 0.4 * f, m)
                        return True

                    try:
                        self.run_automl(pid, cfg, prog)
                    except ValueError as e:
                        log["errors"].append(f"AutoML: {e}")
                else:
                    log["errors"] += [f"AutoML skipped: {e}" for e in chk.errors]
        say(0.9, "Building report")
        self.build_report(pid)
        self.db.add_run(pid, "automatic", "done", {"exclude": exclude or []}, log, {})
        say(1.0, "Done")
        return log

    def test_llm(self) -> tuple[bool, str]:
        """Send a tiny JSON request through the provider chain and report what happened."""
        if self.llm is None:
            return False, "No LLM provider is configured (or demo mode is on)."
        from pydantic import BaseModel

        class Ping(BaseModel):
            ok: bool

        self.llm.reset_budget()  # type: ignore[attr-defined]
        try:
            _, meta = self.llm.complete_json('Reply with ONLY this JSON: {"ok": true}', "ping", Ping)  # type: ignore[union-attr]
        except Exception as e:
            return False, str(e)[:600]
        return (
            True,
            f"Connected: {meta.get('provider')} ({meta.get('model')}){' [cached]' if meta.get('cached') else ''}.",
        )
