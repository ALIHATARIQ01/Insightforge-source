# Architecture

```
Streamlit views (app/views)  ──>  ProjectService (core/service.py)  ──>  SQLite + per-project files
                                         │
          core: loader → profiler → cleaner (kernels) → exporter      engines: eda → facts → insight(llm, numcheck)
                                                                       engines: automl      reports: charts → pdf
```

**Key design choices**

- *No Streamlit in core/engines/reports*: everything is testable with pytest; the UI is a thin layer.
- *The working dataset is derived, never stored*: `read_frame(original, LoadOptions)` + approved
  `CleaningOp`s. Ops are frozen (statistics computed at approval time) and run through `core/cleaning_kernels.py`,
  whose source is copied into the exported script, so app and script share one implementation.
- *Learned statistics and modelling*: imputation/clipping steps are flagged `learned` and skipped when building
  the modelling frame; the scikit-learn Pipeline re-fits imputation, scaling and encoding on training folds.
- *State machine*: `core/workflow.py` defines stages and prerequisites; stages done are persisted per project
  and invalidated downstream when data or cleaning changes.
- *Evidence chain for text*: `engines/facts.py` → `engines/insight.py` (LLM or templates) → `engines/numcheck.py`.
- *Persistence*: `database/db.py` (tables projects, datasets, cleaning_steps, runs, artifacts, settings;
  migrations tracked with `PRAGMA user_version`). Original uploads are stored read-only and identified by SHA-256.
- *Security*: content-based file validation, zip-bomb limits for XLSX, no pickle/eval/exec of user content,
  sanitized file names, spreadsheet formula neutralisation on export, dataset text treated as untrusted in prompts.
