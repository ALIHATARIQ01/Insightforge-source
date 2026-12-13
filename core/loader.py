"""Safe CSV/XLSX loading with content-based validation and edge-case handling.

Nothing from the file is ever executed: no pickle, eval or exec. XLSX values are read as cached values
(formulas are not evaluated). The original file is never modified; it is identified by its SHA-256.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

from core.config import get_settings
from core.schemas import LoadOptions, LoadReport

OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
ZIP_MAGIC = b"PK\x03\x04"
DELIMITERS = [",", ";", "\t", "|"]
MAX_HEADER_SCAN = 30


class LoaderError(ValueError):
    """User-facing loading error with a clear message."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_filename(name: str) -> str:
    base = Path(name).name
    base = re.sub(r"[^\w.\- ]+", "_", base, flags=re.UNICODE).strip(" .")
    return (base or "upload")[:120]


def sniff_type(head: bytes) -> str:
    """Return 'xlsx' or 'csv' based on content (not extension); raise LoaderError otherwise."""
    if not head:
        raise LoaderError("The file is empty.")
    if head.startswith(OLE_MAGIC):
        raise LoaderError(
            "This looks like a password-protected/encrypted Excel file or a legacy .xls file. "
            "Remove the password and save it as .xlsx or CSV, then upload again."
        )
    if head.startswith(ZIP_MAGIC):
        return "xlsx"
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "csv"
    if b"\x00" in head[:4096]:
        raise LoaderError("The file looks binary, not CSV or XLSX. Only CSV and XLSX files are supported.")
    return "csv"


def check_xlsx_safety(path: Path) -> int:
    """Validate an XLSX container (zip-bomb limits) and return the number of merged-cell ranges."""
    s = get_settings()
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
            if "xl/workbook.xml" not in names:
                raise LoaderError("This ZIP file is not an Excel workbook (.xlsx).")
            total = sum(i.file_size for i in zf.infolist())
            compressed = max(1, sum(i.compress_size for i in zf.infolist()))
            if total > s.max_xlsx_uncompressed_mb * 1024 * 1024:
                raise LoaderError(
                    f"The workbook expands to more than {s.max_xlsx_uncompressed_mb} MB; refusing to open it."
                )
            if total / compressed > s.max_xlsx_ratio and total > 10 * 1024 * 1024:
                raise LoaderError("The workbook has a suspicious compression ratio (possible zip bomb).")
            merged = 0
            for n in names:
                if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"):
                    with zf.open(n) as fh:
                        merged += len(re.findall(rb"<mergeCell ", fh.read()))
            return merged
    except zipfile.BadZipFile as e:
        raise LoaderError("The Excel file is corrupted (invalid ZIP container).") from e


def detect_encoding(raw: bytes) -> str:
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    sample = raw[: 1 << 20]
    try:
        sample.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError as e:
        if e.start >= len(sample) - 4 and len(raw) > len(sample):
            return "utf-8"  # sample cut in the middle of a multi-byte character
    try:
        sample.decode("cp1252")
        return "cp1252"
    except UnicodeDecodeError:
        return "latin-1"


def detect_delimiter(text: str) -> str:
    lines = [ln for ln in text.splitlines()[:50] if ln.strip()]
    if not lines:
        return ","
    try:
        return csv.Sniffer().sniff("\n".join(lines[:20]), delimiters="".join(DELIMITERS)).delimiter
    except csv.Error:
        pass
    best, best_score = ",", -1.0
    for d in DELIMITERS:
        counts = [ln.count(d) for ln in lines]
        modal, freq = Counter(counts).most_common(1)[0]
        score = modal * freq / len(lines) if modal else 0
        if score > best_score:
            best, best_score = d, score
    return best


def detect_header_row(rows: list[list[str]]) -> int:
    """First row whose non-empty width reaches 80% of the typical width of the following rows."""
    widths = [sum(1 for c in r if str(c).strip() not in ("", "None", "nan")) for r in rows]
    if len(widths) < 2:
        return 0
    modal = Counter(w for w in widths if w > 0).most_common(1)
    if not modal:
        return 0
    target = modal[0][0]
    for i, w in enumerate(widths):
        if w >= max(1, 0.8 * target):
            return i
    return 0


def sanitize_columns(raw_names: list[object]) -> tuple[list[str], dict[str, str]]:
    """Make column names non-blank, printable and unique; return names and a {position:original} log."""
    out: list[str] = []
    renamed: dict[str, str] = {}
    seen: Counter[str] = Counter()
    for i, raw in enumerate(raw_names):
        orig = "" if raw is None or (isinstance(raw, float) and pd.isna(raw)) else str(raw)
        name = re.sub(r"[\x00-\x1f\x7f]", " ", orig).strip()
        name = re.sub(r"\s+", " ", name)[:100]
        if not name or re.fullmatch(r"Unnamed: \d+(_level_\d+)?", name):
            name = f"unnamed_{i + 1}"
        base = name
        seen[base] += 1
        if seen[base] > 1:
            k = seen[base]
            while f"{base}_{k}" in seen:
                k += 1
            name = f"{base}_{k}"
            seen[name] += 1
        if name != orig:
            renamed[f"#{i + 1} {orig!r}"] = name
        out.append(name)
    return out, renamed


def _preview_rows(path: Path, opts: LoadOptions) -> list[list[str]]:
    if opts.file_type == "csv":
        with path.open("r", encoding=opts.encoding, errors="replace", newline="") as fh:
            reader = csv.reader(fh, delimiter=opts.delimiter)
            rows: list[list[str]] = []
            for i, r in enumerate(reader):
                if i >= MAX_HEADER_SCAN:
                    break
                rows.append(r)
            return rows
    df = pd.read_excel(
        path, sheet_name=opts.sheet_name or 0, header=None, nrows=MAX_HEADER_SCAN, engine="openpyxl"
    )
    return [[("" if pd.isna(v) else str(v)) for v in row] for row in df.itertuples(index=False)]


def read_frame(path: Path, opts: LoadOptions) -> pd.DataFrame:
    """Deterministic read used by the app AND mirrored by the exported cleaning script."""
    try:
        if opts.file_type == "csv":
            df = pd.read_csv(
                path,
                sep=opts.delimiter,
                encoding=opts.encoding,
                skiprows=opts.header_row,
                header=0,
                low_memory=False,
                on_bad_lines="error",
            )
        else:
            df = pd.read_excel(
                path, sheet_name=opts.sheet_name or 0, header=opts.header_row, engine="openpyxl"
            )
    except pd.errors.EmptyDataError as e:
        raise LoaderError("The file contains no data (not even a header row).") from e
    except pd.errors.ParserError as e:
        raise LoaderError(
            f"The file could not be parsed with delimiter {opts.delimiter!r}. It may be corrupted or use "
            f"an unusual layout. Details: {str(e)[:200]}"
        ) from e
    except UnicodeDecodeError as e:
        raise LoaderError(f"The file is not valid {opts.encoding} text. Try another encoding.") from e
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as e:
        raise LoaderError(f"The file could not be read: {str(e)[:200]}") from e
    if opts.column_names:
        if len(opts.column_names) != df.shape[1]:
            raise LoaderError("Column count changed since inspection; please re-inspect the file.")
        df.columns = opts.column_names
    return df


def inspect_file(
    path: Path,
    *,
    encoding: str | None = None,
    delimiter: str | None = None,
    sheet_name: str | None = None,
    header_row: int | None = None,
) -> tuple[pd.DataFrame, LoadReport]:
    """Detect options (unless given), load the frame and return it with a full report."""
    s = get_settings()
    size = path.stat().st_size
    if size == 0:
        raise LoaderError("The file is empty.")
    if size > s.max_upload_mb * 1024 * 1024:
        raise LoaderError(f"The file is larger than the {s.max_upload_mb} MB limit.")
    with path.open("rb") as fh:
        head = fh.read(1 << 20)
    ftype = sniff_type(head)
    warnings: list[str] = []
    sheets: list[str] = []
    merged = 0
    if ftype == "xlsx":
        merged = check_xlsx_safety(path)
        try:
            with pd.ExcelFile(path, engine="openpyxl") as xf:
                sheets = [str(x) for x in xf.sheet_names]
        except Exception as e:
            raise LoaderError(f"The Excel file could not be opened: {str(e)[:200]}") from e
        if not sheets:
            raise LoaderError("The workbook has no sheets.")
        sheet = sheet_name if sheet_name in sheets else sheets[0]
        opts = LoadOptions(file_type="xlsx", sheet_name=sheet)
        if len(sheets) > 1:
            warnings.append(
                f"The workbook has {len(sheets)} sheets; using '{sheet}'. Choose another sheet if needed."
            )
        if merged:
            warnings.append(
                f"{merged} merged-cell range(s) found. Merged cells keep their value only in the first cell; "
                "check the header row and empty cells."
            )
        warnings.append("Excel formulas are not evaluated: their last saved (cached) values are used.")
    else:
        enc = encoding or detect_encoding(head)
        try:
            text = head.decode(enc if enc != "utf-8-sig" else "utf-8-sig", errors="strict")
        except UnicodeDecodeError:
            text = head.decode(enc, errors="replace")
            warnings.append(f"Some bytes are not valid {enc}; they will be shown as replacement characters.")
        if not text.strip():
            raise LoaderError("The file is empty.")
        opts = LoadOptions(file_type="csv", encoding=enc, delimiter=delimiter or detect_delimiter(text))

    preview = _preview_rows(path, opts)
    suggested = detect_header_row(preview)
    opts.header_row = suggested if header_row is None else max(0, header_row)
    if suggested > 0 and header_row is None:
        warnings.append(
            f"The header seems to be on line {suggested + 1}, not line 1. Lines above it are skipped; "
            "change the header row if this is wrong."
        )
    raw_df = read_frame(path, opts)
    if raw_df.shape[1] == 0:
        raise LoaderError("No columns were found in the file.")
    raw_names = _raw_header(preview, opts.header_row, raw_df.shape[1], list(raw_df.columns))
    names, renamed = sanitize_columns(raw_names)
    opts.column_names = names
    raw_df.columns = names
    if renamed:
        warnings.append(f"{len(renamed)} column name(s) were blank or duplicated and were renamed.")
    n_rows, n_cols = raw_df.shape
    if n_rows == 0:
        warnings.append("The file has a header but no data rows.")
    elif n_rows == 1:
        warnings.append("The file has a single data row; most analyses need many more rows.")
    if n_cols > s.wide_column_warning:
        warnings.append(
            f"The dataset has {n_cols} columns (> {s.wide_column_warning}); charts and models are capped."
        )
    sampled = n_rows > s.max_analysis_rows
    if sampled:
        warnings.append(
            f"{n_rows} rows exceed the analysis cap of {s.max_analysis_rows}; EDA and modelling use a "
            f"random sample of {s.max_analysis_rows} rows (seed {s.random_seed}). Cleaning applies to all rows."
        )
    report = LoadReport(
        options=opts,
        n_rows=n_rows,
        n_cols=n_cols,
        sha256=sha256_file(path),
        size_bytes=size,
        sheets=sheets,
        suggested_header_row=suggested,
        merged_cells=merged,
        renamed_columns=renamed,
        warnings=warnings,
        sampled_for_analysis=sampled,
    )
    return raw_df, report


def _raw_header(
    preview: list[list[str]], header_row: int, n_cols: int, fallback: list[object]
) -> list[object]:
    if header_row < len(preview):
        row: list[object] = list(preview[header_row])
        row = row[:n_cols] + [""] * max(0, n_cols - len(row))
        return row
    return fallback


def analysis_frame(
    df: pd.DataFrame, max_rows: int | None = None, seed: int | None = None
) -> tuple[pd.DataFrame, bool]:
    """Seeded random sample for EDA/ML when the frame exceeds the row cap (documented in the UI)."""
    s = get_settings()
    cap = max_rows or s.max_analysis_rows
    if len(df) <= cap:
        return df, False
    return df.sample(n=cap, random_state=seed if seed is not None else s.random_seed).sort_index(), True


def save_upload(data: bytes, dest_dir: Path, filename: str) -> Path:
    """Persist uploaded bytes (read-only original) under a sanitized name."""
    s = get_settings()
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise LoaderError(f"The file is larger than the {s.max_upload_mb} MB limit.")
    sniff_type(data[:4096])
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / sanitize_filename(filename)
    with io.open(path, "wb") as fh:  # noqa: UP020
        fh.write(data)
    path.chmod(0o444)
    return path
