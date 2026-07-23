"""
Project FORESIGHT — Synthetic data generator for NorthBay Living.

Produces 4 CSVs matching Appendix A schema:
  - sku_master.csv
  - calendar.csv
  - sales_daily.csv
  - inventory_snapshots.csv

Deliberately imperfect (missing values, duplicates, inconsistent labels)
to mimic a real client extract, per brief Section 05.

Usage:
    python generate_data.py --out ../data --seed 42 --n_skus 200 --days 730
"""

import argparse
import numpy as np
import pandas as pd

CATEGORIES = {
    "Furnishings": ["Sofas", "Chairs", "Tables", "Storage"],
    "Decor": ["Wall Art", "Vases", "Rugs", "Lighting"],
    "Small Appliances": ["Kettles", "Blenders", "Heaters", "Fans"],
    "Bedding": ["Sheets", "Pillows", "Blankets"],
    "Kitchen": ["Cookware", "Cutlery", "Storage Containers"],
}

SEASONS = {12: "Winter", 1: "Winter", 2: "Winter",
           3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer",
           9: "Autumn", 10: "Autumn", 11: "Autumn"}

PROMO_EVENTS = ["Diwali Sale", "End of Season Sale", "New Year Sale",
                "Monsoon Clearance", "Republic Day Sale", "Summer Bonanza"]

HOLIDAYS_2024_25 = [
    "01-01", "01-26", "03-08", "03-29", "04-14", "05-01",
    "08-15", "08-19", "10-02", "10-12", "10-31", "11-01",
    "12-25",
]


def build_calendar(start_date, days, rng):
    dates = pd.date_range(start_date, periods=days, freq="D")
    df = pd.DataFrame({"date": dates})
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month
    df["season"] = df["month"].map(SEASONS)
    df["is_holiday"] = df["date"].dt.strftime("%m-%d").isin(HOLIDAYS_2024_25).astype(int)

    # Sprinkle ~10 promo windows of 3-7 days across the timeline
    df["promo_event"] = ""
    n_promos = max(6, days // 90)
    promo_starts = rng.choice(df.index[:-10], size=n_promos, replace=False)
    for start_idx in promo_starts:
        length = rng.integers(3, 8)
        event = rng.choice(PROMO_EVENTS)
        end_idx = min(start_idx + length, len(df) - 1)
        df.loc[start_idx:end_idx, "promo_event"] = event

    return df


def build_sku_master(n_skus, start_date, rng):
    rows = []
    cats = list(CATEGORIES.keys())
    for i in range(1, n_skus + 1):
        sku_id = f"NB-{i:04d}"
        cat = rng.choice(cats)
        subcat = rng.choice(CATEGORIES[cat])
        # Most SKUs predate the data window; some launch mid-window (new SKU = sparse history)
        if rng.random() < 0.12:
            launch_offset = rng.integers(30, 600)
            launch_date = start_date + pd.Timedelta(days=int(launch_offset))
        else:
            launch_date = start_date - pd.Timedelta(days=int(rng.integers(30, 365)))
        unit_cost = round(rng.uniform(150, 4000), 2)
        margin_mult = rng.uniform(1.4, 2.6)
        list_price = round(unit_cost * margin_mult, 2)

        # Inconsistent category labels for ~3% of rows (data-quality issue to clean)
        if rng.random() < 0.03:
            cat = cat.lower() if rng.random() < 0.5 else cat.upper()

        rows.append({
            "sku_id": sku_id,
            "category": cat,
            "subcategory": subcat,
            "launch_date": launch_date.date(),
            "unit_cost": unit_cost,
            "list_price": list_price,
        })
    df = pd.DataFrame(rows)

    # Inject a handful of exact duplicate SKU rows (dupes to dedupe in cleaning)
    dupe_rows = df.sample(n=max(2, n_skus // 50), random_state=rng.integers(0, 10000))
    df = pd.concat([df, dupe_rows], ignore_index=True)
    return df


def simulate_demand(sku_row, calendar_df, rng):
    """Generate a daily units_sold series for one SKU with trend, weekly
    seasonality, category-level seasonality, promo lift, and noise."""
    n = len(calendar_df)
    base = rng.uniform(2, 40)  # base daily demand level varies hugely by SKU
    trend = rng.uniform(-0.0006, 0.0010)  # slow drift over the window

    # weekly seasonality (weekend lift for home/decor, flatter for appliances)
    dow = calendar_df["date"].dt.dayofweek.values
    weekend_lift = 1 + 0.25 * (dow >= 5)

    # category-driven seasonal amplitude (e.g., heaters peak in winter, fans in summer)
    month = calendar_df["month"].values
    season_phase = rng.uniform(0, 2 * np.pi)
    season_amp = rng.uniform(0.1, 0.45)
    seasonal = 1 + season_amp * np.sin(2 * np.pi * month / 12 + season_phase)

    promo_lift = np.where(calendar_df["promo_event"] != "", rng.uniform(1.3, 2.2), 1.0)
    holiday_lift = np.where(calendar_df["is_holiday"] == 1, rng.uniform(1.1, 1.5), 1.0)

    t = np.arange(n)
    mean_demand = base * (1 + trend * t) * weekend_lift * seasonal * promo_lift * holiday_lift
    mean_demand = np.clip(mean_demand, 0.05, None)

    # Pre-launch days => zero demand (SKU didn't exist yet)
    launch_date = pd.Timestamp(sku_row["launch_date"])
    pre_launch = calendar_df["date"] < launch_date

    units = rng.poisson(mean_demand).astype(float)
    units[pre_launch.values] = np.nan  # not yet sold -> NaN, distinct from 0 (no sale)

    return units


def build_sales_daily(sku_master, calendar_df, rng):
    frames = []
    base_skus = sku_master.drop_duplicates(subset="sku_id")
    for _, sku_row in base_skus.iterrows():
        units = simulate_demand(sku_row, calendar_df, rng)
        price_noise = rng.normal(0, 0.02, size=len(calendar_df))
        promo_discount = np.where(calendar_df["promo_event"] != "", rng.uniform(0.15, 0.35), 0.0)
        unit_price = sku_row["list_price"] * (1 - promo_discount) * (1 + price_noise)
        unit_price = np.round(unit_price, 2)

        df = pd.DataFrame({
            "date": calendar_df["date"].values,
            "sku_id": sku_row["sku_id"],
            "units_sold": units,
            "unit_price": unit_price,
            "promo_flag": (calendar_df["promo_event"].values != "").astype(int),
        })
        df["revenue"] = (df["units_sold"].fillna(0) * df["unit_price"]).round(2)
        frames.append(df)

    sales = pd.concat(frames, ignore_index=True)
    sales = sales.dropna(subset=["units_sold"]).reset_index(drop=True)  # drop pre-launch rows

    # Inject data-quality issues:
    # 1. ~0.5% missing unit_price (left as NaN)
    mask = rng.random(len(sales)) < 0.005
    sales.loc[mask, "unit_price"] = np.nan

    # 2. ~0.3% negative units_sold (data entry error -> returns miscoded)
    mask_neg = rng.random(len(sales)) < 0.003
    sales.loc[mask_neg, "units_sold"] = -sales.loc[mask_neg, "units_sold"].abs()

    # 3. duplicate ~0.4% of rows (exact dupes)
    dupes = sales.sample(frac=0.004, random_state=int(rng.integers(0, 10000)))
    sales = pd.concat([sales, dupes], ignore_index=True)

    sales["units_sold"] = sales["units_sold"].astype("Int64")
    return sales


def build_inventory_snapshots(sku_master, calendar_df, sales_daily, rng):
    """Weekly (Monday) inventory snapshots per SKU, loosely tracking
    cumulative sales so on-hand drifts down between replenishments."""
    base_skus = sku_master.drop_duplicates(subset="sku_id")
    mondays = calendar_df.loc[calendar_df["date"].dt.dayofweek == 0, "date"]

    rows = []
    sales_by_sku = sales_daily.groupby("sku_id")
    for _, sku_row in base_skus.iterrows():
        sku_id = sku_row["sku_id"]
        lead_time = int(rng.integers(5, 21))
        reorder_point = int(rng.integers(20, 150))
        on_hand = int(rng.integers(reorder_point, reorder_point * 4))

        try:
            sku_sales = sales_by_sku.get_group(sku_id).set_index("date")["units_sold"]
        except KeyError:
            sku_sales = pd.Series(dtype=float)

        for monday in mondays:
            window = sku_sales.loc[(sku_sales.index >= monday - pd.Timedelta(days=7)) &
                                    (sku_sales.index < monday)]
            weekly_demand = int(window.clip(lower=0).fillna(0).sum())
            on_hand = max(0, on_hand - weekly_demand)

            # Replenishment trigger
            on_order = 0
            if on_hand < reorder_point and rng.random() < 0.4:
                restock = int(rng.integers(reorder_point, reorder_point * 3))
                on_hand += restock
            elif on_hand < reorder_point:
                on_order = int(rng.integers(reorder_point, reorder_point * 2))

            rows.append({
                "date": monday.date(),
                "sku_id": sku_id,
                "on_hand_units": on_hand,
                "on_order_units": on_order,
                "lead_time_days": lead_time,
                "reorder_point": reorder_point,
            })

    df = pd.DataFrame(rows)

    # Inject a few missing on_order_units (left blank in client export)
    mask = rng.random(len(df)) < 0.01
    df.loc[mask, "on_order_units"] = np.nan

    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_skus", type=int, default=200)
    ap.add_argument("--days", type=int, default=730)
    ap.add_argument("--start_date", default="2024-01-01")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    start_date = pd.Timestamp(args.start_date)

    calendar_df = build_calendar(start_date, args.days, rng)
    sku_master = build_sku_master(args.n_skus, start_date, rng)
    sales_daily = build_sales_daily(sku_master, calendar_df, rng)
    inventory_snapshots = build_inventory_snapshots(sku_master, calendar_df, sales_daily, rng)

    import os
    os.makedirs(args.out, exist_ok=True)
    calendar_df.to_csv(f"{args.out}/calendar.csv", index=False)
    sku_master.to_csv(f"{args.out}/sku_master.csv", index=False)
    sales_daily.to_csv(f"{args.out}/sales_daily.csv", index=False)
    inventory_snapshots.to_csv(f"{args.out}/inventory_snapshots.csv", index=False)

    print("Generated:")
    print(f"  calendar.csv            {len(calendar_df):>8,} rows")
    print(f"  sku_master.csv          {len(sku_master):>8,} rows ({sku_master['sku_id'].nunique()} unique SKUs)")
    print(f"  sales_daily.csv         {len(sales_daily):>8,} rows")
    print(f"  inventory_snapshots.csv {len(inventory_snapshots):>8,} rows")


if __name__ == "__main__":
    main()