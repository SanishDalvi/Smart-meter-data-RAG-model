"""Data loading, cleaning, summarization, and chunking for the Energy RAG project.

Processes both:
1. Unstructured text files (.txt) -> cleaned and split into overlapping chunks.
2. Structured CSV datasets (.csv) -> cleaned, summarized, and converted to
   natural-language records for semantic search.

Every chunk is tagged with `[TXT]` or `[CSV]` so downstream prompts and UI views
can clearly cite where each retrieved fact originated.
"""

from __future__ import annotations

import gc
import glob
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

# Character replacements applied before stripping remaining non-ASCII bytes
# so typography like smart quotes and degree symbols stays readable.
ASCII_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u00b0": " deg ",
}

DAILY_REQUIRED_COLS = {"LCLid", "day", "energy_mean", "energy_max", "energy_sum"}


def clean_text(raw_text: str) -> str:
    """Clean raw unstructured text by removing URLs, page numbers, and noise."""
    text = raw_text
    for src, target in ASCII_REPLACEMENTS.items():
        text = text.replace(src, target)

    # Remove URLs (http/https/www)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Remove standalone page number lines such as "Page 4", "- 12 -", or "12"
    text = re.sub(r"(?im)^\s*(?:page\s*)?[-–—]?\s*\d+(?:\s*/\s*\d+)?\s*[-–—]?\s*$", " ", text)
    # Strip any remaining non-ASCII characters
    text = text.encode("ascii", errors="ignore").decode("ascii")
    # Fix missing space after sentence punctuation (e.g., "range.When" -> "range. When")
    text = re.sub(r"([.!?])([A-Za-z])", r"\1 \2", text)
    # Collapse repeated whitespace/newlines into single spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Split cleaned text into overlapping character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size.")
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        # Try not to cut mid-word when we aren't at the end of the text
        if end < text_len:
            last_space = text.rfind(" ", start, end)
            if last_space > start + chunk_size // 2:
                end = last_space

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = end - overlap
        if next_start <= start:
            next_start = start + max(1, chunk_size - overlap)
        elif next_start > 0 and text[next_start - 1] != " ":
            # Snap forward to the next word boundary so chunks never begin mid-word
            next_space = text.find(" ", next_start, end)
            if next_space != -1 and next_space + 1 < end:
                next_start = next_space + 1
        start = next_start

    return chunks


def load_txt_chunks(
    txt_paths: Iterable[Path],
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[str]:
    """Load, clean, chunk, and tag one or more .txt files with `[TXT]`."""
    tagged_chunks: list[str] = []
    for path in sorted(txt_paths):
        raw = path.read_text(encoding="utf-8", errors="ignore")
        cleaned = clean_text(raw)
        for piece in chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap):
            tagged_chunks.append(f"[TXT] ({path.name}) {piece}")
    return tagged_chunks


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop empty/duplicate rows and replace missing values with 'Unknown'."""
    df = df.dropna(how="all").drop_duplicates().copy()
    return df.fillna("Unknown")


def _format_generic_row(row: pd.Series, source_name: str) -> str:
    """Convert any tabular row into a readable `Col: Val | ...` string."""
    parts = [f"{col}: {row[col]}" for col in row.index]
    return f"[CSV] ({source_name}) " + " | ".join(parts)


def _format_daily_meter_row(row: pd.Series, source_name: str) -> str:
    """Format a smart-meter daily record into readable natural language."""
    return (
        f"[CSV] ({source_name}) Smart meter {row['LCLid']} on {row['day']}: "
        f"daily total energy {float(row['energy_sum']):.2f} kWh, "
        f"average reading {float(row['energy_mean']):.3f} kWh, "
        f"median {float(row['energy_median']):.3f} kWh, "
        f"peak {float(row['energy_max']):.3f} kWh, "
        f"min {float(row['energy_min']):.3f} kWh "
        f"(readings: {int(float(row['energy_count']))})."
    )


def _create_summary_schema(conn: sqlite3.Connection) -> None:
    """Create lightweight summary tables (deployable on GitHub/cloud)."""
    conn.execute(
        """
        CREATE TABLE customer_summary (
            LCLid TEXT PRIMARY KEY,
            block TEXT NOT NULL,
            days INTEGER NOT NULL,
            total_kwh REAL NOT NULL,
            avg_daily_kwh REAL NOT NULL,
            min_daily_kwh REAL NOT NULL,
            max_daily_kwh REAL NOT NULL,
            peak_day TEXT NOT NULL,
            source_coverage TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE monthly_summary (
            LCLid TEXT NOT NULL,
            year TEXT NOT NULL,
            month INTEGER NOT NULL,
            block TEXT NOT NULL,
            days INTEGER NOT NULL,
            total_kwh REAL NOT NULL,
            avg_daily_kwh REAL NOT NULL,
            min_daily_kwh REAL NOT NULL,
            max_daily_kwh REAL NOT NULL,
            peak_day TEXT NOT NULL,
            source_coverage TEXT NOT NULL,
            PRIMARY KEY (LCLid, year, month)
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE hourly_profile (
            LCLid TEXT NOT NULL,
            hour INTEGER NOT NULL,
            avg_kwh_per_reading REAL NOT NULL,
            total_kwh REAL NOT NULL,
            readings INTEGER NOT NULL,
            PRIMARY KEY (LCLid, hour)
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE block_summary (
            block TEXT PRIMARY KEY,
            customers INTEGER NOT NULL,
            records INTEGER NOT NULL,
            total_kwh REAL NOT NULL,
            avg_daily_kwh REAL NOT NULL,
            max_daily_kwh REAL NOT NULL,
            peak_meter TEXT NOT NULL,
            peak_day TEXT NOT NULL,
            source_coverage TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE yearly_summary (
            year TEXT PRIMARY KEY,
            records INTEGER NOT NULL,
            total_kwh REAL NOT NULL,
            avg_daily_kwh REAL NOT NULL,
            max_daily_kwh REAL NOT NULL
        );
        """
    )


def _init_sqlite_db(temp_db_path: Path, include_daily_readings: bool = False) -> sqlite3.Connection:
    """Create a fresh temporary SQLite database tuned for fast bulk insertion."""
    if temp_db_path.exists():
        temp_db_path.unlink()
    conn = sqlite3.connect(str(temp_db_path))
    conn.execute("PRAGMA journal_mode = OFF;")
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    _create_summary_schema(conn)
    if include_daily_readings:
        conn.execute(
            """
            CREATE TABLE daily_readings (
                LCLid TEXT NOT NULL,
                day TEXT NOT NULL,
                year TEXT NOT NULL,
                month INTEGER NOT NULL,
                day_of_week TEXT NOT NULL,
                block TEXT NOT NULL,
                energy_median REAL,
                energy_mean REAL,
                energy_max REAL,
                energy_count INTEGER,
                energy_sum REAL,
                energy_min REAL,
                source_coverage TEXT NOT NULL
            );
            """
        )
    return conn


def _parse_daily_csv(csv_path: Path) -> pd.DataFrame | None:
    """Load one daily block CSV and normalize dates to ISO YYYY-MM-DD.

    Daily CSVs follow two exact schemas across blocks:
    - Full-calendar files (first date token > 12): DD-MM-YYYY (all days 1-31).
    - Truncated files (all date tokens <= 12): MM-DD-YYYY (days 01-12 only).
    """
    df = pd.read_csv(csv_path)
    df = df.dropna(how="all").drop_duplicates().copy()
    if df.empty or not DAILY_REQUIRED_COLS.issubset(df.columns):
        return None

    df["LCLid"] = df["LCLid"].fillna("Unknown").astype(str).str.strip()
    raw_day = df["day"].fillna("").astype(str).str.strip()

    parts = raw_day.str.split("-", expand=True)
    p0_vals = pd.to_numeric(parts[0], errors="coerce") if parts.shape[1] >= 2 else pd.Series(dtype=float)
    is_ddmmyyyy = bool(not p0_vals.empty and p0_vals.max() > 12)
    fmt = "%d-%m-%Y" if is_ddmmyyyy else "%m-%d-%Y"
    parsed = pd.to_datetime(raw_day, format=fmt, errors="coerce")
    coverage = "full_daily_csv" if is_ddmmyyyy else "partial_days_1_to_12"

    df = df[parsed.notna()].copy()
    if df.empty:
        return None
    parsed = parsed.loc[df.index]

    numeric_cols = ["energy_median", "energy_mean", "energy_max", "energy_count", "energy_sum", "energy_min"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0) if col in df.columns else 0.0

    df["day"] = parsed.dt.strftime("%Y-%m-%d")
    df["year"] = parsed.dt.strftime("%Y")
    df["month"] = parsed.dt.month.astype(int)
    df["day_of_week"] = parsed.dt.day_name()
    df["block"] = csv_path.name
    df["energy_count"] = df["energy_count"].astype(int)
    df["source_coverage"] = coverage
    return df


def _aggregate_halfhourly_csv(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate one 30-minute CSV into full-calendar daily rows + 24-hour customer profiles."""
    usecols = ["LCLid", "date", "year", "month", "day_of_week", "hour", "energy_kwh_hh"]
    df = pd.read_csv(
        csv_path,
        usecols=usecols,
        dtype={"LCLid": str, "date": str, "day_of_week": str},
    )
    df = df.dropna(subset=["LCLid", "date"]).copy()
    df["LCLid"] = df["LCLid"].str.strip()
    df["energy_kwh_hh"] = pd.to_numeric(df["energy_kwh_hh"], errors="coerce").fillna(0.0)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int).astype(str)
    df["month"] = pd.to_numeric(df["month"], errors="coerce").fillna(0).astype(int)
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce").fillna(0).astype(int)

    daily_df = (
        df.groupby(["LCLid", "date", "year", "month", "day_of_week"], as_index=False)["energy_kwh_hh"]
        .agg(
            energy_sum="sum",
            energy_mean="mean",
            energy_median="median",
            energy_max="max",
            energy_min="min",
            energy_count="count",
        )
        .rename(columns={"date": "day"})
    )
    daily_df["block"] = csv_path.name
    daily_df["energy_count"] = daily_df["energy_count"].astype(int)
    daily_df["source_coverage"] = "full_halfhourly"

    hourly_df = (
        df.groupby(["LCLid", "hour"], as_index=False)["energy_kwh_hh"]
        .agg(total_kwh="sum", readings="count")
    )
    hourly_df["avg_kwh_per_reading"] = hourly_df["total_kwh"] / hourly_df["readings"].clip(lower=1)
    hourly_df["readings"] = hourly_df["readings"].astype(int)

    del df
    gc.collect()
    return daily_df, hourly_df


def process_daily_dataset_dir(
    daily_dir: Path,
    halfhourly_dir: Path | None = None,
    max_rows: int = 0,
    include_household_summaries: bool = True,
    sqlite_path: str | Path | None = None,
    summary_sqlite_path: str | Path | None = None,
    stats_out: dict[str, Any] | None = None,
) -> list[str]:
    """Merge half-hourly (full calendar) + daily CSVs into FAISS chunks & SQLite DBs.

    - For blocks present in `halfhourly_dataset_cleaned` (32 files, ~48.3M rows),
      reconstructs complete calendar days (days 1-31) + 24-hour profiles.
    - For remaining blocks in `cleaned_daily_dataset` (80 files), normalizes
      MM-DD-YYYY dates to ISO YYYY-MM-DD and tags `partial_days_1_to_12`.
    - Writes compact deploy-ready `energy_summary.db` (customer, monthly, hourly,
      block, yearly summaries) and optional full `energy_records.db`.
    """
    daily_map = {Path(p).name: Path(p) for p in glob.glob(str(daily_dir / "*.csv"))} if daily_dir.is_dir() else {}
    hh_map = (
        {Path(p).name: Path(p) for p in glob.glob(str(halfhourly_dir / "*.csv"))}
        if halfhourly_dir is not None and halfhourly_dir.is_dir()
        else {}
    )
    block_names = sorted(set(daily_map.keys()) | set(hh_map.keys()))
    if not block_names:
        return []

    chunks: list[str] = []
    block_stats: list[dict] = []
    yearly_frames: list[pd.DataFrame] = []
    monthly_frames: list[pd.DataFrame] = []
    household_frames: list[pd.DataFrame] = []
    hourly_frames: list[pd.DataFrame] = []
    dow_frames: list[pd.DataFrame] = []

    total_rows = 0
    total_energy_sum = 0.0
    hh_blocks_used = 0
    global_peak_row: dict | None = None
    global_low_row: dict | None = None

    rows_per_file = max(1, max_rows // len(block_names)) if max_rows > 0 else 0
    sampled_row_chunks: list[str] = []

    daily_insert_cols = [
        "LCLid",
        "day",
        "year",
        "month",
        "day_of_week",
        "block",
        "energy_median",
        "energy_mean",
        "energy_max",
        "energy_count",
        "energy_sum",
        "energy_min",
        "source_coverage",
    ]

    final_records_path = Path(sqlite_path) if sqlite_path else None
    temp_records_path = final_records_path.with_suffix(".db.tmp") if final_records_path else None
    records_conn: sqlite3.Connection | None = None
    if temp_records_path is not None:
        temp_records_path.parent.mkdir(parents=True, exist_ok=True)
        records_conn = _init_sqlite_db(temp_records_path, include_daily_readings=True)

    final_summary_path = Path(summary_sqlite_path) if summary_sqlite_path else None
    temp_summary_path = final_summary_path.with_suffix(".db.tmp") if final_summary_path else None
    summary_conn: sqlite3.Connection | None = None
    if temp_summary_path is not None:
        temp_summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_conn = _init_sqlite_db(temp_summary_path, include_daily_readings=False)

    try:
        for block_name in block_names:
            df: pd.DataFrame | None = None
            hh_lclids: set[str] = set()

            if block_name in hh_map:
                hh_daily, hourly_df = _aggregate_halfhourly_csv(hh_map[block_name])
                if not hh_daily.empty:
                    hh_blocks_used += 1
                    hh_lclids = set(hh_daily["LCLid"].unique())
                    df = hh_daily
                if not hourly_df.empty:
                    hourly_frames.append(hourly_df)

            if block_name in daily_map:
                if df is None:
                    daily_df = _parse_daily_csv(daily_map[block_name])
                    if daily_df is None:
                        raw_df = pd.read_csv(daily_map[block_name]).dropna(how="all").drop_duplicates()
                        if not raw_df.empty and rows_per_file > 0:
                            for _, row in _clean_dataframe(raw_df).head(rows_per_file).iterrows():
                                sampled_row_chunks.append(_format_generic_row(row, block_name))
                    else:
                        df = daily_df
                else:
                    # Only parse daily CSV if it contains any LCLid missing from half-hourly
                    daily_lclids = set(pd.read_csv(daily_map[block_name], usecols=["LCLid"])["LCLid"].dropna().astype(str).str.strip())
                    if daily_lclids - hh_lclids:
                        daily_df = _parse_daily_csv(daily_map[block_name])
                        if daily_df is not None:
                            extra_df = daily_df[~daily_df["LCLid"].isin(hh_lclids)]
                            if not extra_df.empty:
                                df = pd.concat([df, extra_df], ignore_index=True)

            if df is None or df.empty:
                continue

            if records_conn is not None:
                records_conn.executemany(
                    "INSERT INTO daily_readings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    df[daily_insert_cols].itertuples(index=False, name=None),
                )

            block_rows = len(df)
            block_meters = df["LCLid"].nunique()
            block_sum_total = float(df["energy_sum"].sum())
            block_avg_daily = float(df["energy_sum"].mean())
            block_avg_reading = float(df["energy_mean"].mean())
            block_cov = str(df["source_coverage"].iloc[0])

            peak_rec = df.loc[df["energy_sum"].idxmax()]
            low_rec = df.loc[df["energy_sum"].idxmin()]

            total_rows += block_rows
            total_energy_sum += block_sum_total

            if global_peak_row is None or float(peak_rec["energy_sum"]) > global_peak_row["energy_sum"]:
                global_peak_row = {
                    "file": block_name,
                    "LCLid": peak_rec["LCLid"],
                    "day": peak_rec["day"],
                    "energy_sum": float(peak_rec["energy_sum"]),
                    "energy_max": float(peak_rec["energy_max"]),
                }

            if global_low_row is None or float(low_rec["energy_sum"]) < global_low_row["energy_sum"]:
                global_low_row = {
                    "file": block_name,
                    "LCLid": low_rec["LCLid"],
                    "day": low_rec["day"],
                    "energy_sum": float(low_rec["energy_sum"]),
                }

            block_stats.append(
                {
                    "block": block_name,
                    "customers": int(block_meters),
                    "records": int(block_rows),
                    "total_kwh": block_sum_total,
                    "avg_daily_kwh": block_avg_daily,
                    "max_daily_kwh": float(peak_rec["energy_sum"]),
                    "peak_meter": str(peak_rec["LCLid"]),
                    "peak_day": str(peak_rec["day"]),
                    "source_coverage": block_cov,
                }
            )

            chunks.append(
                f"[CSV] (Summary - {block_name}) Block summary ({block_cov}): {block_meters} smart meters, "
                f"{block_rows:,} daily records. Average daily household consumption: {block_avg_daily:.2f} kWh "
                f"(mean reading {block_avg_reading:.3f} kWh). Peak single-day usage: "
                f"{float(peak_rec['energy_sum']):.2f} kWh by meter {peak_rec['LCLid']} on {peak_rec['day']}."
            )

            yearly_frames.append(
                df.groupby("year", as_index=False).agg(
                    records=("energy_sum", "count"),
                    total_kwh=("energy_sum", "sum"),
                    max_sum=("energy_sum", "max"),
                )
            )
            dow_frames.append(
                df.groupby("day_of_week", as_index=False).agg(
                    records=("energy_sum", "count"),
                    total_kwh=("energy_sum", "sum"),
                )
            )

            # Monthly per-customer summaries
            m_agg = df.groupby(["LCLid", "year", "month", "source_coverage"], as_index=False).agg(
                days=("energy_sum", "count"),
                total_kwh=("energy_sum", "sum"),
                avg_daily_kwh=("energy_sum", "mean"),
                min_daily_kwh=("energy_sum", "min"),
                max_daily_kwh=("energy_sum", "max"),
            )
            m_peak = (
                df.sort_values("energy_sum", ascending=False)
                .drop_duplicates(["LCLid", "year", "month"])[["LCLid", "year", "month", "day"]]
                .rename(columns={"day": "peak_day"})
            )
            m_agg = m_agg.merge(m_peak, on=["LCLid", "year", "month"], how="left")
            m_agg["block"] = block_name
            monthly_frames.append(m_agg)

            # Customer overall summaries
            hh_agg = df.groupby(["LCLid", "source_coverage"], as_index=False).agg(
                days=("energy_sum", "count"),
                avg_daily_kwh=("energy_sum", "mean"),
                total_kwh=("energy_sum", "sum"),
                min_daily_kwh=("energy_sum", "min"),
                max_daily_kwh=("energy_sum", "max"),
            )
            peak_days_df = (
                df.sort_values("energy_sum", ascending=False)
                .drop_duplicates("LCLid")[["LCLid", "day"]]
                .rename(columns={"day": "peak_day"})
            )
            hh_agg = hh_agg.merge(peak_days_df, on="LCLid", how="left")
            hh_agg["block"] = block_name
            household_frames.append(hh_agg)

            if rows_per_file > 0 and len(sampled_row_chunks) < max_rows:
                remaining = max_rows - len(sampled_row_chunks)
                take_n = min(rows_per_file, remaining, len(df))
                sample_df = df.sample(n=take_n, random_state=42) if len(df) > take_n else df
                for _, row in sample_df.iterrows():
                    sampled_row_chunks.append(_format_daily_meter_row(row, block_name))

            del df

        if total_rows == 0:
            return sampled_row_chunks

        # Deduplicate/merge customer & monthly frames cleanly in case any meter spans blocks
        all_hh_raw = pd.concat(household_frames, ignore_index=True)
        peak_rows_global = (
            all_hh_raw.sort_values("max_daily_kwh", ascending=False)
            .drop_duplicates("LCLid")[["LCLid", "peak_day", "block", "source_coverage"]]
        )
        all_hh = (
            all_hh_raw.groupby("LCLid", as_index=False)
            .agg(
                days=("days", "sum"),
                total_kwh=("total_kwh", "sum"),
                min_daily_kwh=("min_daily_kwh", "min"),
                max_daily_kwh=("max_daily_kwh", "max"),
            )
            .merge(peak_rows_global, on="LCLid", how="left")
        )
        all_hh["avg_daily_kwh"] = all_hh["total_kwh"] / all_hh["days"].clip(lower=1)

        all_monthly_raw = pd.concat(monthly_frames, ignore_index=True)
        m_peak_global = (
            all_monthly_raw.sort_values("max_daily_kwh", ascending=False)
            .drop_duplicates(["LCLid", "year", "month"])[["LCLid", "year", "month", "peak_day", "block", "source_coverage"]]
        )
        all_monthly = (
            all_monthly_raw.groupby(["LCLid", "year", "month"], as_index=False)
            .agg(
                days=("days", "sum"),
                total_kwh=("total_kwh", "sum"),
                min_daily_kwh=("min_daily_kwh", "min"),
                max_daily_kwh=("max_daily_kwh", "max"),
            )
            .merge(m_peak_global, on=["LCLid", "year", "month"], how="left")
        )
        all_monthly["avg_daily_kwh"] = all_monthly["total_kwh"] / all_monthly["days"].clip(lower=1)

        if hourly_frames:
            all_hourly_raw = pd.concat(hourly_frames, ignore_index=True)
            all_hourly = all_hourly_raw.groupby(["LCLid", "hour"], as_index=False).agg(
                total_kwh=("total_kwh", "sum"),
                readings=("readings", "sum"),
            )
            all_hourly["avg_kwh_per_reading"] = all_hourly["total_kwh"] / all_hourly["readings"].clip(lower=1)
        else:
            all_hourly = pd.DataFrame()

        yr_df = pd.concat(yearly_frames, ignore_index=True)
        yr_summary = (
            yr_df.groupby("year", as_index=False)
            .agg(records=("records", "sum"), total_kwh=("total_kwh", "sum"), max_daily_kwh=("max_sum", "max"))
            .sort_values("year")
        )
        yr_summary["avg_daily_kwh"] = yr_summary["total_kwh"] / yr_summary["records"].clip(lower=1)

        # Write summary tables into both summary_conn (deployable) and records_conn (local full)
        cust_cols = ["LCLid", "block", "days", "total_kwh", "avg_daily_kwh", "min_daily_kwh", "max_daily_kwh", "peak_day", "source_coverage"]
        mon_cols = ["LCLid", "year", "month", "block", "days", "total_kwh", "avg_daily_kwh", "min_daily_kwh", "max_daily_kwh", "peak_day", "source_coverage"]
        hr_cols = ["LCLid", "hour", "avg_kwh_per_reading", "total_kwh", "readings"]
        blk_cols = ["block", "customers", "records", "total_kwh", "avg_daily_kwh", "max_daily_kwh", "peak_meter", "peak_day", "source_coverage"]
        yr_cols = ["year", "records", "total_kwh", "avg_daily_kwh", "max_daily_kwh"]

        for target_conn in (c for c in (summary_conn, records_conn) if c is not None):
            target_conn.executemany(
                "INSERT INTO customer_summary VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                all_hh[cust_cols].itertuples(index=False, name=None),
            )
            target_conn.executemany(
                "INSERT INTO monthly_summary VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                all_monthly[mon_cols].itertuples(index=False, name=None),
            )
            if not all_hourly.empty:
                target_conn.executemany(
                    "INSERT INTO hourly_profile VALUES (?, ?, ?, ?, ?)",
                    all_hourly[hr_cols].itertuples(index=False, name=None),
                )
            target_conn.executemany(
                "INSERT INTO block_summary VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                pd.DataFrame(block_stats)[blk_cols].itertuples(index=False, name=None),
            )
            target_conn.executemany(
                "INSERT INTO yearly_summary VALUES (?, ?, ?, ?, ?)",
                yr_summary[yr_cols].itertuples(index=False, name=None),
            )
            target_conn.execute("CREATE INDEX idx_monthly_ym ON monthly_summary(year, month);")
            target_conn.execute("CREATE INDEX idx_monthly_lclid ON monthly_summary(LCLid);")
            target_conn.execute("CREATE INDEX idx_hourly_lclid ON hourly_profile(LCLid);")

        if records_conn is not None:
            records_conn.execute("CREATE INDEX idx_daily_lclid_day ON daily_readings(LCLid, day);")
            records_conn.execute("CREATE INDEX idx_daily_day ON daily_readings(day);")
            records_conn.execute("CREATE INDEX idx_daily_block ON daily_readings(block);")
            records_conn.commit()
        if summary_conn is not None:
            summary_conn.commit()
    finally:
        if records_conn is not None:
            records_conn.close()
        if summary_conn is not None:
            summary_conn.close()

    for tmp_p, fin_p in ((temp_records_path, final_records_path), (temp_summary_path, final_summary_path)):
        if tmp_p is not None and fin_p is not None and tmp_p.exists():
            if total_rows > 0:
                tmp_p.replace(fin_p)
            else:
                tmp_p.unlink()

    unique_meters = len(all_hh)
    overall_avg_daily = total_energy_sum / total_rows

    if stats_out is not None:
        stats_out.update(
            {
                "daily_files": len(block_stats),
                "halfhourly_files": hh_blocks_used,
                "daily_rows": total_rows,
                "unique_customers": unique_meters,
                "monthly_rows": int(len(all_monthly)),
                "hourly_rows": int(len(all_hourly)),
                "sqlite_db": str(final_records_path) if final_records_path and total_rows > 0 else None,
                "summary_db": str(final_summary_path) if final_summary_path and total_rows > 0 else None,
            }
        )

    # 1. Global overview chunk
    overview = (
        f"[CSV] (Dataset Overview) Smart-meter dataset spans {len(block_stats)} block files "
        f"({hh_blocks_used} full-calendar half-hourly blocks + {len(block_stats) - hh_blocks_used} daily-only blocks), "
        f"{unique_meters} unique households (LCLid), and {total_rows:,} daily records. "
        f"Overall average daily consumption is {overall_avg_daily:.2f} kWh per meter "
        f"(total recorded energy: {total_energy_sum:,.2f} kWh)."
    )
    if global_peak_row:
        overview += (
            f" Highest daily usage: {global_peak_row['energy_sum']:.2f} kWh by "
            f"{global_peak_row['LCLid']} on {global_peak_row['day']} ({global_peak_row['file']})."
        )
    if global_low_row:
        overview += (
            f" Lowest daily usage: {global_low_row['energy_sum']:.2f} kWh by "
            f"{global_low_row['LCLid']} on {global_low_row['day']} ({global_low_row['file']})."
        )
    chunks.insert(0, overview)

    # 2. Combined + per-year trend summaries
    yearly_lines = []
    for _, yrow in yr_summary.iterrows():
        avg_kwh = float(yrow["avg_daily_kwh"])
        yearly_lines.append(
            f"{yrow['year']}: {int(yrow['records']):,} records, total {yrow['total_kwh']:,.2f} kWh, "
            f"avg {avg_kwh:.2f} kWh/day, peak {yrow['max_daily_kwh']:.2f} kWh"
        )
        chunks.append(
            f"[CSV] (Yearly Smart-Meter Consumption - {yrow['year']}) In {yrow['year']}, "
            f"across {int(yrow['records']):,} daily smart-meter records, total household electricity "
            f"consumption was {yrow['total_kwh']:,.2f} kWh, average daily consumption was {avg_kwh:.2f} kWh, "
            f"and peak single-day household consumption reached {yrow['max_daily_kwh']:.2f} kWh."
        )
    chunks.insert(
        1,
        "[CSV] (Yearly Smart-Meter Consumption Trends) Annual household electricity consumption trends "
        "across years: " + " | ".join(yearly_lines) + ".",
    )

    # 3. Grid-wide hourly & weekday/weekend insights from half-hourly + daily data
    if not all_hourly.empty:
        grid_hr = all_hourly.groupby("hour", as_index=False).agg(total_kwh=("total_kwh", "sum"), readings=("readings", "sum"))
        grid_hr["avg_kwh"] = grid_hr["total_kwh"] / grid_hr["readings"].clip(lower=1)
        top_hrs = grid_hr.sort_values("avg_kwh", ascending=False).head(4)
        low_hrs = grid_hr.sort_values("avg_kwh", ascending=True).head(3)
        top_hr_str = ", ".join(f"{int(r['hour']):02d}:00 ({r['avg_kwh']:.3f} kWh/30min)" for _, r in top_hrs.iterrows())
        low_hr_str = ", ".join(f"{int(r['hour']):02d}:00 ({r['avg_kwh']:.3f} kWh/30min)" for _, r in low_hrs.iterrows())
        chunks.insert(
            2,
            f"[CSV] (Peak Demand Hours Across Half-Hourly Smart Meters) Across {hh_blocks_used} half-hourly blocks, "
            f"peak electricity demand hours are {top_hr_str}; lowest off-peak hours are {low_hr_str}.",
        )

    if dow_frames:
        dow_df = pd.concat(dow_frames, ignore_index=True).groupby("day_of_week", as_index=False).sum()
        dow_df["avg_kwh"] = dow_df["total_kwh"] / dow_df["records"].clip(lower=1)
        dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        dow_df["ord"] = dow_df["day_of_week"].map({d: i for i, d in enumerate(dow_order)})
        dow_df = dow_df.sort_values("ord")
        dow_str = " | ".join(f"{r['day_of_week']}: {r['avg_kwh']:.2f} kWh/day" for _, r in dow_df.iterrows())
        chunks.insert(
            3,
            f"[CSV] (Day-of-Week Smart-Meter Consumption) Average daily household usage by weekday: {dow_str}.",
        )

    # 4. Top-10 highest and lowest average daily consumers + all 5,558 customer profiles
    top_hh = all_hh.sort_values("avg_daily_kwh", ascending=False).head(10)
    top_desc = "; ".join(
        f"{r['LCLid']} ({r['avg_daily_kwh']:.2f} kWh/day over {int(r['days'])} days, {r['block']})"
        for _, r in top_hh.iterrows()
    )
    peak_note = (
        f" Single-day maximum household usage was {global_peak_row['energy_sum']:.2f} kWh "
        f"by household {global_peak_row['LCLid']} on {global_peak_row['day']} ({global_peak_row['file']})."
        if global_peak_row
        else ""
    )
    chunks.append(
        f"[CSV] (Highest Household Daily Energy Consumption) Top 10 households (LCLid) with the highest "
        f"average daily electricity consumption: {top_desc}.{peak_note}"
    )

    active_hh = all_hh[all_hh["avg_daily_kwh"] > 0].sort_values("avg_daily_kwh", ascending=True).head(10)
    if not active_hh.empty:
        low_desc = "; ".join(
            f"{r['LCLid']} ({r['avg_daily_kwh']:.2f} kWh/day over {int(r['days'])} days, {r['block']})"
            for _, r in active_hh.iterrows()
        )
        chunks.append(
            f"[CSV] (Lowest Household Daily Energy Consumption) Lowest 10 active households (LCLid) by "
            f"average daily electricity consumption: {low_desc}."
        )

    if include_household_summaries:
        for _, hrow in all_hh.iterrows():
            chunks.append(
                f"[CSV] (Customer Profile - {hrow['LCLid']}) Customer {hrow['LCLid']} ({hrow['block']}, "
                f"{hrow['source_coverage']}): recorded {int(hrow['days'])} days, average daily "
                f"{hrow['avg_daily_kwh']:.2f} kWh, total {hrow['total_kwh']:.2f} kWh, "
                f"min day {hrow['min_daily_kwh']:.2f} kWh, peak day {hrow['max_daily_kwh']:.2f} kWh on {hrow['peak_day']}."
            )

    chunks.extend(sampled_row_chunks)
    return chunks


def load_all_chunks(
    data_dir: str | Path = "Data",
    chunk_size: int = 500,
    overlap: int = 100,
    max_rows: int = 0,
    include_household_summaries: bool = True,
    sqlite_path: str | Path | None = None,
    summary_sqlite_path: str | Path | None = None,
) -> tuple[list[str], dict]:
    """Load and merge `[TXT]` and `[CSV]` chunks across daily & half-hourly datasets."""
    base = Path(data_dir)
    if not base.exists():
        raise FileNotFoundError(f"Data directory not found: {base.resolve()}")

    txt_files = list(base.glob("*.txt"))
    txt_chunks = load_txt_chunks(txt_files, chunk_size=chunk_size, overlap=overlap)

    csv_chunks: list[str] = []
    daily_stats: dict[str, Any] = {}
    daily_dir = base / "cleaned_daily_dataset"
    halfhourly_dir = base / "halfhourly_dataset_cleaned"
    if daily_dir.is_dir() or halfhourly_dir.is_dir():
        csv_chunks.extend(
            process_daily_dataset_dir(
                daily_dir,
                halfhourly_dir=halfhourly_dir,
                max_rows=max_rows,
                include_household_summaries=include_household_summaries,
                sqlite_path=sqlite_path,
                summary_sqlite_path=summary_sqlite_path,
                stats_out=daily_stats,
            )
        )

    standalone_limit = max_rows if max_rows > 0 else 2000
    standalone_csvs = sorted(base.glob("*.csv"))
    for csv_path in standalone_csvs:
        df = _clean_dataframe(pd.read_csv(csv_path)).head(standalone_limit)
        for _, row in df.iterrows():
            csv_chunks.append(_format_generic_row(row, csv_path.name))

    all_chunks = txt_chunks + csv_chunks
    stats = {
        "txt_files": len(txt_files),
        "txt_chunks": len(txt_chunks),
        "csv_chunks": len(csv_chunks),
        "total_chunks": len(all_chunks),
        **daily_stats,
    }
    return all_chunks, stats


if __name__ == "__main__":
    chunks, summary = load_all_chunks()
    print("Data processing summary:", summary)
    print("\nSample [TXT] chunk:\n", next((c for c in chunks if c.startswith("[TXT]")), "None"))
    print("\nSample [CSV] chunk:\n", next((c for c in chunks if c.startswith("[CSV]")), "None"))

