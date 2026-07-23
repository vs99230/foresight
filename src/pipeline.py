"""
Project FORESIGHT — Data Pipeline (D1)
=======================================
Client  : NorthBay Living
Author  : Data Scientist (Zidio Internship)

What this does
--------------
  1. Ingest      — load all 4 raw CSVs with schema validation
  2. Validate    — check grain, dtypes, referential integrity
  3. Clean       — fix missing values, duplicates, negatives, label inconsistencies
  4. Merge       — join all tables into one analysis-ready dataset
  5. Features    — lag, rolling stats, calendar & promo signals
  6. Export      — write processed/analysis_ready.parquet + processed/clean_*.csv
  7. Report      — write reports/data_quality_report.txt

Usage
-----
  python src/pipeline.py                        # default paths
  python src/pipeline.py --raw data/raw --out data/processed --report reports

Re-runs end-to-end from raw files. No manual steps.
"""

import argparse
import logging
import sys
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.forecast import run_forecast_workflow

warnings.filterwarnings("ignore")

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("foresight.pipeline")

# ── Expected schema ────────────────────────────────────────────────────────────
SCHEMA = {
    "sales_daily": {
        "date": "datetime64[ns]",
        "sku_id": "object",
        "units_sold": "float64",
        "unit_price": "float64",
        "promo_flag": "int64",
        "revenue": "float64",
    },
    "sku_master": {
        "sku_id": "object",
        "category": "object",
        "subcategory": "object",
        "launch_date": "datetime64[ns]",
        "unit_cost": "float64",
        "list_price": "float64",
    },
    "calendar": {
        "date": "datetime64[ns]",
        "week": "int64",
        "month": "int64",
        "season": "object",
        "is_holiday": "int64",
        "promo_event": "object",
    },
    "inventory_snapshots": {
        "date": "datetime64[ns]",
        "sku_id": "object",
        "on_hand_units": "float64",
        "on_order_units": "float64",
        "lead_time_days": "int64",
        "reorder_point": "int64",
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — INGEST
# ══════════════════════════════════════════════════════════════════════════════

def ingest(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all 4 raw CSVs. Fail fast if any file is missing."""
    log.info("── STEP 1 · Ingest ──────────────────────────────────────────")
    tables = {}
    files = {
        "sales_daily":         "sales_daily.csv",
        "sku_master":          "sku_master.csv",
        "calendar":            "calendar.csv",
        "inventory_snapshots": "inventory_snapshots.csv",
    }
    for name, fname in files.items():
        path = raw_dir / fname
        if not path.exists():
            log.error(f"Missing file: {path}")
            sys.exit(1)
        df = pd.read_csv(path, low_memory=False)
        tables[name] = df
        log.info(f"  Loaded {fname:<30} {len(df):>8,} rows  ×  {df.shape[1]} cols")
    return tables


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — VALIDATE
# ══════════════════════════════════════════════════════════════════════════════

def validate(tables: dict[str, pd.DataFrame], issues: list) -> dict[str, pd.DataFrame]:
    """
    Schema check + grain check + referential integrity.
    Logs every issue found; coerces dtypes where safe.
    """
    log.info("── STEP 2 · Validate ────────────────────────────────────────")

    # ── dtype coercion ──────────────────────────────────────────────────────
    date_cols = {
        "sales_daily":         ["date"],
        "sku_master":          ["launch_date"],
        "calendar":            ["date"],
        "inventory_snapshots": ["date"],
    }
    for tname, cols in date_cols.items():
        for col in cols:
            if col in tables[tname].columns:
                tables[tname][col] = pd.to_datetime(tables[tname][col], errors="coerce")

    numeric_cols = {
        "sales_daily":         ["units_sold", "unit_price", "revenue", "promo_flag"],
        "sku_master":          ["unit_cost", "list_price"],
        "inventory_snapshots": ["on_hand_units", "on_order_units", "lead_time_days", "reorder_point"],
        "calendar":            ["week", "month", "is_holiday"],
    }
    for tname, cols in numeric_cols.items():
        for col in cols:
            if col in tables[tname].columns:
                tables[tname][col] = pd.to_numeric(tables[tname][col], errors="coerce")

    # ── column presence check ───────────────────────────────────────────────
    for tname, expected in SCHEMA.items():
        df = tables[tname]
        missing_cols = set(expected.keys()) - set(df.columns)
        if missing_cols:
            msg = f"{tname}: missing columns {missing_cols}"
            log.warning(f"  ⚠  {msg}")
            issues.append(("SCHEMA", tname, msg))

    # ── grain check ─────────────────────────────────────────────────────────
    grain_checks = {
        "sales_daily":         ["date", "sku_id"],
        "sku_master":          ["sku_id"],
        "calendar":            ["date"],
        "inventory_snapshots": ["date", "sku_id"],
    }
    for tname, keys in grain_checks.items():
        df = tables[tname]
        if not all(k in df.columns for k in keys):
            continue
        dupes = df.duplicated(subset=keys).sum()
        if dupes:
            msg = f"{dupes:,} duplicate grain rows (keys={keys})"
            log.warning(f"  ⚠  {tname}: {msg}")
            issues.append(("GRAIN_DUPE", tname, msg))

    # ── referential integrity ───────────────────────────────────────────────
    valid_skus = set(tables["sku_master"]["sku_id"].dropna().unique())
    valid_dates = set(tables["calendar"]["date"].dropna().unique())

    orphan_skus = set(tables["sales_daily"]["sku_id"]) - valid_skus
    if orphan_skus:
        msg = f"{len(orphan_skus)} SKU(s) in sales_daily not in sku_master"
        log.warning(f"  ⚠  {msg}")
        issues.append(("REF_INTEGRITY", "sales_daily", msg))

    orphan_inv_skus = set(tables["inventory_snapshots"]["sku_id"]) - valid_skus
    if orphan_inv_skus:
        msg = f"{len(orphan_inv_skus)} SKU(s) in inventory_snapshots not in sku_master"
        log.warning(f"  ⚠  {msg}")
        issues.append(("REF_INTEGRITY", "inventory_snapshots", msg))

    log.info(f"  Validation done — {len(issues)} issue(s) flagged")
    return tables


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — CLEAN
# ══════════════════════════════════════════════════════════════════════════════

def clean_sales_daily(df: pd.DataFrame, issues: list) -> pd.DataFrame:
    log.info("  Cleaning sales_daily …")
    n0 = len(df)

    # 3a. Remove exact duplicate rows
    n_dupes = df.duplicated().sum()
    if n_dupes:
        issues.append(("CLEAN", "sales_daily", f"Dropped {n_dupes:,} exact duplicate rows"))
        df = df.drop_duplicates()

    # 3b. Drop rows where both date and sku_id are null (unresolvable)
    n_null_key = df[["date", "sku_id"]].isnull().any(axis=1).sum()
    if n_null_key:
        issues.append(("CLEAN", "sales_daily", f"Dropped {n_null_key:,} rows with null date/sku_id"))
        df = df.dropna(subset=["date", "sku_id"])

    # 3c. Negative units_sold → returns miscoded; set to 0 (logged)
    neg_mask = df["units_sold"] < 0
    n_neg = neg_mask.sum()
    if n_neg:
        issues.append(("CLEAN", "sales_daily",
                        f"Set {n_neg:,} negative units_sold to 0 (returns miscoded as negative)"))
        df.loc[neg_mask, "units_sold"] = 0

    # 3d. Missing units_sold → assume 0 (no sale that day)
    n_null_units = df["units_sold"].isnull().sum()
    if n_null_units:
        issues.append(("CLEAN", "sales_daily",
                        f"Filled {n_null_units:,} null units_sold with 0"))
        df["units_sold"] = df["units_sold"].fillna(0)

    # 3e. Missing unit_price → fill with per-SKU median price
    n_null_price = df["unit_price"].isnull().sum()
    if n_null_price:
        sku_median_price = df.groupby("sku_id")["unit_price"].transform("median")
        global_median = df["unit_price"].median()
        df["unit_price"] = df["unit_price"].fillna(sku_median_price).fillna(global_median)
        issues.append(("CLEAN", "sales_daily",
                        f"Imputed {n_null_price:,} null unit_price with per-SKU median (fallback: global median)"))

    # 3f. Recompute revenue where it looks wrong (missing or inconsistent)
    df["revenue"] = (df["units_sold"] * df["unit_price"]).round(2)

    # 3g. promo_flag: ensure binary 0/1
    df["promo_flag"] = df["promo_flag"].fillna(0).clip(0, 1).astype(int)

    # 3h. Remove grain dupes (keep last — more likely to be the correction)
    n_grain = df.duplicated(subset=["date", "sku_id"]).sum()
    if n_grain:
        issues.append(("CLEAN", "sales_daily",
                        f"Deduplicated {n_grain:,} rows on (date, sku_id) — kept last occurrence"))
        df = df.sort_values(["date", "sku_id"]).drop_duplicates(subset=["date", "sku_id"], keep="last")

    df = df.sort_values(["sku_id", "date"]).reset_index(drop=True)
    log.info(f"    {n0:,} → {len(df):,} rows")
    return df


def clean_sku_master(df: pd.DataFrame, issues: list) -> pd.DataFrame:
    log.info("  Cleaning sku_master …")
    n0 = len(df)

    # 3a. Normalise category labels (title-case, strip whitespace)
    df["category"] = df["category"].str.strip().str.title()
    df["subcategory"] = df["subcategory"].str.strip().str.title()
    n_cat_fixed = (df["category"] != df["category"].str.title()).sum()
    if n_cat_fixed:
        issues.append(("CLEAN", "sku_master",
                        "Normalised inconsistent category/subcategory casing (e.g. 'decor' → 'Decor')"))

    # 3b. Remove duplicate sku_id rows (keep first)
    n_dupes = df.duplicated(subset=["sku_id"]).sum()
    if n_dupes:
        issues.append(("CLEAN", "sku_master",
                        f"Deduplicated {n_dupes:,} rows on sku_id — kept first occurrence"))
        df = df.drop_duplicates(subset=["sku_id"], keep="first")

    # 3c. Missing unit_cost / list_price — fill with category medians
    for col in ["unit_cost", "list_price"]:
        n_null = df[col].isnull().sum()
        if n_null:
            cat_median = df.groupby("category")[col].transform("median")
            df[col] = df[col].fillna(cat_median).fillna(df[col].median())
            issues.append(("CLEAN", "sku_master",
                            f"Imputed {n_null} null {col} with category median"))

    # 3d. Sanity: list_price should be > unit_cost (flag inversions)
    n_inv = (df["list_price"] <= df["unit_cost"]).sum()
    if n_inv:
        issues.append(("CLEAN", "sku_master",
                        f"{n_inv} SKU(s) have list_price ≤ unit_cost — flagged but kept"))

    df = df.reset_index(drop=True)
    log.info(f"    {n0:,} → {len(df):,} rows")
    return df


def clean_calendar(df: pd.DataFrame, issues: list) -> pd.DataFrame:
    log.info("  Cleaning calendar …")

    # Fill empty promo_event with empty string (not NaN) for easy filtering
    df["promo_event"] = df["promo_event"].fillna("").str.strip()

    # Ensure is_holiday is binary
    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)

    # Ensure week/month are int
    df["week"] = df["week"].fillna(0).astype(int)
    df["month"] = df["month"].fillna(0).astype(int)

    # Fill any missing season from month
    season_map = {12:"Winter",1:"Winter",2:"Winter",
                  3:"Spring",4:"Spring",5:"Spring",
                  6:"Summer",7:"Summer",8:"Summer",
                  9:"Autumn",10:"Autumn",11:"Autumn"}
    df["season"] = df["season"].fillna(df["month"].map(season_map))

    n_null_date = df["date"].isnull().sum()
    if n_null_date:
        issues.append(("CLEAN", "calendar", f"Dropped {n_null_date} rows with null date"))
        df = df.dropna(subset=["date"])

    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


def clean_inventory(df: pd.DataFrame, issues: list) -> pd.DataFrame:
    log.info("  Cleaning inventory_snapshots …")
    n0 = len(df)

    # Missing on_order_units → 0 (nothing on order)
    n_null_order = df["on_order_units"].isnull().sum()
    if n_null_order:
        issues.append(("CLEAN", "inventory_snapshots",
                        f"Filled {n_null_order:,} null on_order_units with 0 (nothing on order assumption)"))
        df["on_order_units"] = df["on_order_units"].fillna(0)

    # Clip negatives in stock to 0
    for col in ["on_hand_units", "on_order_units"]:
        n_neg = (df[col] < 0).sum()
        if n_neg:
            issues.append(("CLEAN", "inventory_snapshots",
                            f"Clipped {n_neg} negative {col} to 0"))
            df[col] = df[col].clip(lower=0)

    # Fill missing lead_time and reorder_point with SKU-level or global median
    for col in ["lead_time_days", "reorder_point"]:
        n_null = df[col].isnull().sum()
        if n_null:
            sku_med = df.groupby("sku_id")[col].transform("median")
            df[col] = df[col].fillna(sku_med).fillna(df[col].median())
            issues.append(("CLEAN", "inventory_snapshots",
                            f"Imputed {n_null} null {col} with SKU median"))

    # Remove grain dupes (date, sku_id) — keep last
    n_grain = df.duplicated(subset=["date", "sku_id"]).sum()
    if n_grain:
        issues.append(("CLEAN", "inventory_snapshots",
                        f"Deduplicated {n_grain} rows on (date, sku_id)"))
        df = df.drop_duplicates(subset=["date", "sku_id"], keep="last")

    df = df.sort_values(["sku_id", "date"]).reset_index(drop=True)
    log.info(f"    {n0:,} → {len(df):,} rows")
    return df


def clean(tables: dict[str, pd.DataFrame], issues: list) -> dict[str, pd.DataFrame]:
    log.info("── STEP 3 · Clean ───────────────────────────────────────────")
    tables["sales_daily"]         = clean_sales_daily(tables["sales_daily"], issues)
    tables["sku_master"]          = clean_sku_master(tables["sku_master"], issues)
    tables["calendar"]            = clean_calendar(tables["calendar"], issues)
    tables["inventory_snapshots"] = clean_inventory(tables["inventory_snapshots"], issues)
    log.info(f"  Cleaning done — {len(issues)} total issue(s) recorded")
    return tables


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — MERGE
# ══════════════════════════════════════════════════════════════════════════════

def merge(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Star-schema join:
      sales_daily (fact)
        ← sku_master   on sku_id
        ← calendar     on date
        ← inventory_snapshots on (sku_id, nearest Monday ≤ date)
    """
    log.info("── STEP 4 · Merge ───────────────────────────────────────────")

    sd  = tables["sales_daily"].copy()
    sku = tables["sku_master"].copy()
    cal = tables["calendar"].copy()
    inv = tables["inventory_snapshots"].copy()

    # join sku_master
    df = sd.merge(sku, on="sku_id", how="left")
    log.info(f"  After sku_master join : {len(df):,} rows")

    # join calendar
    df = df.merge(cal, on="date", how="left")
    log.info(f"  After calendar join   : {len(df):,} rows")

    # join inventory — asof merge (most recent snapshot ≤ sale date per SKU)
    inv_sorted = inv.sort_values("date").reset_index(drop=True)
    df_sorted  = df.sort_values("date").reset_index(drop=True)
    df = pd.merge_asof(
        df_sorted,
        inv_sorted[["date","sku_id","on_hand_units","on_order_units",
                    "lead_time_days","reorder_point"]],
        on="date",
        by="sku_id",
        direction="backward",
    )
    log.info(f"  After inventory join  : {len(df):,} rows")

    # Derived column: total available stock
    df["total_available"] = df["on_hand_units"].fillna(0) + df["on_order_units"].fillna(0)

    # Derived column: days of cover = on_hand / recent avg daily demand
    # (placeholder — will be used in risk.py; set 0 here)
    df["days_of_cover"] = np.nan

    df = df.sort_values(["sku_id", "date"]).reset_index(drop=True)
    log.info(f"  Merged dataset        : {df.shape[0]:,} rows  ×  {df.shape[1]} cols")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add features needed by the forecasting model.
    All features are computed from information available BEFORE the target date
    (no data leakage).

    Features added
    ──────────────
    Lag features      : units_sold 7, 14, 21, 28 days ago
    Rolling stats     : 4-week rolling mean/std/min/max of units_sold
    Calendar signals  : day_of_week, is_weekend, week_of_year, month, quarter, season dummies
    Promo signals     : promo_flag, is_holiday, promo_event (encoded)
    SKU signals       : days_since_launch, price_vs_list (discount ratio)
    Trend             : days since first sale (per SKU)
    """
    log.info("── STEP 5 · Feature Engineering ─────────────────────────────")

    df = df.sort_values(["sku_id", "date"]).copy()

    # ── Calendar features ───────────────────────────────────────────────────
    df["day_of_week"]   = df["date"].dt.dayofweek           # 0=Mon … 6=Sun
    df["is_weekend"]    = (df["day_of_week"] >= 5).astype(int)
    df["week_of_year"]  = df["date"].dt.isocalendar().week.astype(int)
    df["month"]         = df["date"].dt.month
    df["quarter"]       = df["date"].dt.quarter
    df["year"]          = df["date"].dt.year

    # Season dummies
    season_dummies = pd.get_dummies(df["season"], prefix="season", dtype=int)
    df = pd.concat([df, season_dummies], axis=1)

    # ── Promo features ──────────────────────────────────────────────────────
    df["has_promo_event"] = (df["promo_event"].fillna("") != "").astype(int)

    # ── SKU-level features ──────────────────────────────────────────────────
    df["days_since_launch"] = (df["date"] - df["launch_date"]).dt.days.clip(lower=0)
    df["price_vs_list"]     = (df["unit_price"] / df["list_price"]).clip(0, 2)  # discount ratio
    df["margin_pct"]        = ((df["unit_price"] - df["unit_cost"]) / df["unit_price"].replace(0, np.nan)).clip(-1, 5)

    # ── Lag features (per SKU — shift avoids leakage) ──────────────────────
    for lag in [7, 14, 21, 28]:
        df[f"lag_{lag}d"] = (
            df.groupby("sku_id")["units_sold"]
              .shift(lag)
        )
    log.info("  Lag features: 7d, 14d, 21d, 28d")

    # ── Rolling window features (window computed on past data only) ─────────
    for window in [7, 14, 28]:
        grp = df.groupby("sku_id")["units_sold"]
        df[f"roll_{window}d_mean"] = grp.transform(
            lambda s: s.shift(1).rolling(window, min_periods=1).mean()
        )
        df[f"roll_{window}d_std"] = grp.transform(
            lambda s: s.shift(1).rolling(window, min_periods=2).std().fillna(0)
        )
    df["roll_28d_max"] = df.groupby("sku_id")["units_sold"].transform(
        lambda s: s.shift(1).rolling(28, min_periods=1).max()
    )
    df["roll_28d_min"] = df.groupby("sku_id")["units_sold"].transform(
        lambda s: s.shift(1).rolling(28, min_periods=1).min()
    )
    log.info("  Rolling features: 7d/14d/28d mean, std; 28d min/max")

    # ── Trend feature ────────────────────────────────────────────────────────
    first_sale = df.groupby("sku_id")["date"].transform("min")
    df["trend_days"] = (df["date"] - first_sale).dt.days

    # ── Weekly aggregated version (for model training) ───────────────────────
    # Keep daily for dashboard; weekly agg will be built in forecast.py

    # ── Days of cover (using 28d rolling mean demand) ────────────────────────
    df["days_of_cover"] = np.where(
        df["roll_28d_mean"] > 0,
        df["on_hand_units"].fillna(0) / df["roll_28d_mean"],
        999  # infinite cover when demand is ~0
    )

    log.info(f"  Feature engineering done — dataset now {df.shape[1]} columns")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — EXPORT
# ══════════════════════════════════════════════════════════════════════════════

def export(df: pd.DataFrame, tables: dict[str, pd.DataFrame], out_dir: Path):
    log.info("── STEP 6 · Export ──────────────────────────────────────────")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Main analysis-ready dataset (parquet = fast + preserves dtypes)
    parquet_path = out_dir / "analysis_ready.parquet"
    try:
        df.to_parquet(parquet_path, index=False)
        log.info(f"  Saved: {parquet_path}  ({parquet_path.stat().st_size / 1024:.0f} KB)")
    except Exception as exc:
        log.warning("  Parquet export unavailable, falling back to CSV: %s", exc)

    # Also save as CSV for easy inspection
    csv_path = out_dir / "analysis_ready.csv"
    df.to_csv(csv_path, index=False)
    log.info(f"  Saved: {csv_path}")

    # Save individual cleaned tables
    for name, tdf in tables.items():
        p = out_dir / f"clean_{name}.csv"
        tdf.to_csv(p, index=False)
        log.info(f"  Saved: {p}  ({len(tdf):,} rows)")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — DATA QUALITY REPORT
# ══════════════════════════════════════════════════════════════════════════════

def generate_report(
    tables_raw: dict[str, pd.DataFrame],
    tables_clean: dict[str, pd.DataFrame],
    df_final: pd.DataFrame,
    issues: list,
    report_dir: Path,
):
    log.info("── STEP 7 · Data Quality Report ─────────────────────────────")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "data_quality_report.txt"

    lines = []
    w = lines.append  # shorthand

    w("=" * 70)
    w("PROJECT FORESIGHT — DATA QUALITY & EDA INSIGHT REPORT")
    w(f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w("Client    : NorthBay Living")
    w("=" * 70)
    w("")

    # ── Section 1: Raw data profile ─────────────────────────────────────────
    w("1. RAW DATA PROFILE")
    w("-" * 50)
    for name, df in tables_raw.items():
        w(f"\n  Table: {name}")
        w(f"    Rows            : {len(df):,}")
        w(f"    Columns         : {df.shape[1]}")
        if "date" in df.columns:
            dates = pd.to_datetime(df["date"], errors="coerce").dropna()
            w(f"    Date range      : {dates.min().date()} → {dates.max().date()}")
        if "sku_id" in df.columns:
            w(f"    Unique SKUs     : {df['sku_id'].nunique():,}")
        w(f"    Missing values  :")
        for col in df.columns:
            n = df[col].isnull().sum()
            if n > 0:
                w(f"      {col:<25} {n:>6,}  ({100*n/len(df):.1f}%)")

    # ── Section 2: Issues found ─────────────────────────────────────────────
    w("")
    w("2. DATA QUALITY ISSUES FOUND & HOW THEY WERE HANDLED")
    w("-" * 50)
    if not issues:
        w("  No issues found.")
    for i, (issue_type, table, msg) in enumerate(issues, 1):
        w(f"\n  Issue {i:02d} [{issue_type}] — {table}")
        w(f"    {msg}")

    # ── Section 3: Clean data profile ───────────────────────────────────────
    w("")
    w("3. CLEAN DATA PROFILE")
    w("-" * 50)
    for name, df in tables_clean.items():
        raw_n = len(tables_raw[name])
        w(f"\n  {name}")
        w(f"    Rows (raw → clean) : {raw_n:,} → {len(df):,}  (Δ {len(df)-raw_n:+,})")
        remaining_nulls = df.isnull().sum().sum()
        w(f"    Remaining nulls    : {remaining_nulls}")

    # ── Section 4: Business insights ────────────────────────────────────────
    w("")
    w("4. BUSINESS INSIGHTS (from EDA on clean data)")
    w("-" * 50)

    sd = tables_clean["sales_daily"]
    sku = tables_clean["sku_master"]
    inv = tables_clean["inventory_snapshots"]

    # Insight 1: Top revenue SKUs
    w("\n  Insight 1 — Top 10 Revenue-Generating SKUs")
    top_skus = (
        sd.groupby("sku_id")["revenue"].sum()
          .sort_values(ascending=False)
          .head(10)
    )
    merged_top = top_skus.reset_index().merge(
        sku[["sku_id", "category", "subcategory"]], on="sku_id", how="left"
    )
    for _, row in merged_top.iterrows():
        w(f"    {row['sku_id']}  {row['category']}/{row['subcategory']:<20}  ₹{row['revenue']:>12,.0f}")

    # Insight 2: Dead stock (zero sales in last 30 days)
    max_date = sd["date"].max()
    last_30 = sd[sd["date"] >= max_date - pd.Timedelta(days=30)]
    active_skus = set(last_30[last_30["units_sold"] > 0]["sku_id"].unique())
    all_skus = set(sd["sku_id"].unique())
    dead_skus = all_skus - active_skus
    w(f"\n  Insight 2 — Dead Stock (0 sales in last 30 days)")
    w(f"    {len(dead_skus):,} out of {len(all_skus):,} SKUs had zero sales in the last 30 days")
    w(f"    These are markdown/clearance candidates.")

    # Insight 3: Stockout risk overview
    latest_inv = inv.sort_values("date").groupby("sku_id").last().reset_index()
    low_stock = latest_inv[latest_inv["on_hand_units"] <= latest_inv["reorder_point"]]
    w(f"\n  Insight 3 — Stockout Risk (current inventory)")
    w(f"    {len(low_stock):,} SKU(s) are AT or BELOW their reorder point right now.")
    w(f"    These need immediate replenishment review.")

    # Insight 4: Promo lift effect
    promo_mean  = sd[sd["promo_flag"] == 1]["units_sold"].mean()
    normal_mean = sd[sd["promo_flag"] == 0]["units_sold"].mean()
    lift = ((promo_mean - normal_mean) / normal_mean * 100) if normal_mean > 0 else 0
    w(f"\n  Insight 4 — Promotional Lift")
    w(f"    Average daily units on promotion : {promo_mean:.1f}")
    w(f"    Average daily units off promotion: {normal_mean:.1f}")
    w(f"    Estimated promo lift             : +{lift:.0f}%")
    w(f"    Promotions must be included as features in the demand model.")

    # Insight 5: Category breakdown
    w(f"\n  Insight 5 — Revenue by Category")
    cat_rev = sd.merge(sku[["sku_id","category"]], on="sku_id", how="left")
    cat_rev = cat_rev.groupby("category")["revenue"].sum().sort_values(ascending=False)
    total_rev = cat_rev.sum()
    for cat, rev in cat_rev.items():
        w(f"    {cat:<20} ₹{rev:>12,.0f}  ({100*rev/total_rev:.1f}%)")

    # ── Section 5: Final dataset summary ────────────────────────────────────
    w("")
    w("5. ANALYSIS-READY DATASET SUMMARY")
    w("-" * 50)
    w(f"  Rows    : {len(df_final):,}")
    w(f"  Columns : {df_final.shape[1]}")
    w(f"  SKUs    : {df_final['sku_id'].nunique():,}")
    date_range = f"{df_final['date'].min().date()} → {df_final['date'].max().date()}"
    w(f"  Dates   : {date_range}")
    w(f"  Nulls   : {df_final.isnull().sum().sum():,}  (in lag/rolling cols at start of series — expected)")
    w("")
    w("  Feature groups in final dataset:")
    w("    Raw fields      : date, sku_id, units_sold, unit_price, revenue, promo_flag")
    w("    SKU attributes  : category, subcategory, launch_date, unit_cost, list_price")
    w("    Calendar        : week, month, season, is_holiday, day_of_week, is_weekend, quarter")
    w("    Inventory       : on_hand_units, on_order_units, lead_time_days, reorder_point, total_available")
    w("    Lag features    : lag_7d, lag_14d, lag_21d, lag_28d")
    w("    Rolling stats   : roll_7d/14d/28d mean + std; roll_28d min/max")
    w("    Derived         : days_since_launch, price_vs_list, margin_pct, days_of_cover, trend_days")

    w("")
    w("=" * 70)
    w("END OF REPORT")
    w("=" * 70)

    report_path.write_text("\n".join(lines), encoding="utf-8")
    log.info(f"  Saved: {report_path}")

    # Print insights to console too
    log.info("  ── Key Insights ──")
    log.info(f"     Dead stock SKUs   : {len(dead_skus):,} / {len(all_skus):,}")
    log.info(f"     Below reorder pt  : {len(low_stock):,} SKU(s)")
    log.info(f"     Promo lift        : +{lift:.0f}%")

    return str(report_path)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(raw_dir: Path, out_dir: Path, report_dir: Path):
    log.info("╔══════════════════════════════════════════════════════════════╗")
    log.info("║        PROJECT FORESIGHT — DATA PIPELINE (D1)               ║")
    log.info("╚══════════════════════════════════════════════════════════════╝")
    log.info(f"  Raw data  : {raw_dir}")
    log.info(f"  Output    : {out_dir}")
    log.info(f"  Reports   : {report_dir}")
    log.info("")

    issues = []  # running log of all data quality issues

    # Step 1: Ingest
    tables = ingest(raw_dir)
    tables_raw = {k: v.copy() for k, v in tables.items()}  # snapshot before cleaning

    # Step 2: Validate
    tables = validate(tables, issues)

    # Step 3: Clean
    tables = clean(tables, issues)

    # Step 4: Merge
    df = merge(tables)

    # Step 5: Feature Engineering
    df = engineer_features(df)

    # Step 6: Export
    export(df, tables, out_dir)

    # Step 7: Data quality report
    generate_report(tables_raw, tables, df, issues, report_dir)

    # Step 8: Forecast workflow
    try:
        forecast_artifacts = run_forecast_workflow(
            data_frame=df,
            output_dir=out_dir / "forecast",
            horizon=4,
        )
        log.info("  Forecast artifacts generated: %s", forecast_artifacts)
    except Exception as exc:
        log.exception("Forecast workflow failed: %s", exc)

    log.info("")
    log.info("╔══════════════════════════════════════════════════════════════╗")
    log.info("║  Pipeline complete ✓                                         ║")
    log.info(f"║  Final dataset : {df.shape[0]:,} rows × {df.shape[1]} cols{' '*(20-len(str(df.shape[1])))}║")
    log.info(f"║  Issues logged : {len(issues)}{' '*(44-len(str(len(issues))))}║")
    log.info("╚══════════════════════════════════════════════════════════════╝")
    return df


def main():
    ap = argparse.ArgumentParser(description="FORESIGHT data pipeline")
    ap.add_argument("--raw",    default="data/raw",       help="Folder with 4 raw CSVs")
    ap.add_argument("--out",    default="data/processed", help="Output folder")
    ap.add_argument("--report", default="reports",        help="Report output folder")
    args = ap.parse_args()

    # Resolve paths relative to project root (one level up from src/)
    script_dir  = Path(__file__).parent
    project_root = script_dir.parent

    raw_dir    = Path(args.raw)    if Path(args.raw).is_absolute()    else project_root / args.raw
    out_dir    = Path(args.out)    if Path(args.out).is_absolute()    else project_root / args.out
    report_dir = Path(args.report) if Path(args.report).is_absolute() else project_root / args.report

    run_pipeline(raw_dir, out_dir, report_dir)


if __name__ == "__main__":
    main()