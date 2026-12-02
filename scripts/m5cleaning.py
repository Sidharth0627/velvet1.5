from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "m5"
CLEANED = ROOT / "data" / "cleaned" / "m5"

CLEANED.mkdir(parents=True, exist_ok=True)

def inspect(df, name):
    print(f"\n--- {name} ---")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Duplicates: {df.duplicated().sum():,}")
    print("Missing values:")
    print(df.isna().sum().loc[lambda x: x > 0])


def remove_duplicates(df, keys):
    df = df.drop_duplicates()

    if df.duplicated(subset=keys).any():
        raise ValueError(f"Conflicting duplicate keys: {keys}")

    return df.copy()

print("\nLoading calendar data...")

calendar = pd.read_csv(RAW / "calendar.csv")

inspect(calendar, "Raw Calendar")

calendar = remove_duplicates(calendar, ["d"])

calendar["date"] = pd.to_datetime(calendar["date"])

calendar["wm_yr_wk"] = calendar["wm_yr_wk"].astype(int)

event_columns = [
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2"
]

calendar[event_columns] = calendar[event_columns].fillna("None")

calendar = calendar.sort_values("date")

calendar.to_csv(
    CLEANED / "calendar_cleaned.csv",
    index=False
)

weekly_calendar = (
    calendar.groupby("wm_yr_wk")
    .agg(
        week_start=("date", "min"),
        week_end=("date", "max"),
        snap_CA_days=("snap_CA", "sum"),
        snap_TX_days=("snap_TX", "sum"),
        snap_WI_days=("snap_WI", "sum")
    )
    .reset_index()
)

calendar["has_event"] = (
    (calendar["event_name_1"] != "None") |
    (calendar["event_name_2"] != "None")
).astype(int)

event_counts = (
    calendar.groupby("wm_yr_wk")["has_event"]
    .sum()
    .reset_index(name="event_days")
)

weekly_calendar = weekly_calendar.merge(
    event_counts,
    on="wm_yr_wk",
    validate="one_to_one"
)

weekly_calendar.to_csv(
    CLEANED / "calendar_weekly.csv",
    index=False
)

print("Calendar cleaning complete.")

print("\nLoading price data...")

prices = pd.read_csv(RAW / "sell_prices.csv")

inspect(prices, "Raw Prices")

prices["sell_price"] = pd.to_numeric(
    prices["sell_price"],
    errors="coerce"
)

before = len(prices)

prices = prices.dropna(
    subset=["item_id", "store_id", "wm_yr_wk", "sell_price"]
)

prices = prices[
    (prices["sell_price"] > 0) &
    np.isfinite(prices["sell_price"])
].copy()

print(f"Invalid price rows removed: {before - len(prices):,}")

prices = remove_duplicates(
    prices,
    ["item_id", "store_id", "wm_yr_wk"]
)

prices["wm_yr_wk"] = prices["wm_yr_wk"].astype(int)

prices = prices.merge(
    weekly_calendar[["wm_yr_wk", "week_start"]],
    on="wm_yr_wk",
    how="left",
    validate="many_to_one"
)

if prices["week_start"].isna().any():
    raise ValueError("Prices contain unmatched calendar weeks.")

prices = prices.sort_values(
    ["item_id", "store_id", "week_start"]
)

prices.to_csv(
    CLEANED / "prices_cleaned.csv",
    index=False
)

print(f"Clean price observations: {len(prices):,}")
print("Price cleaning complete.")

print("\nLoading sales data...")

sales = pd.read_csv(RAW / "sales_train_evaluation.csv")

metadata_columns = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id"
]

day_columns = [
    col for col in sales.columns
    if col.startswith("d_")
]

print(f"Product-store combinations: {len(sales):,}")
print(f"Days of sales history: {len(day_columns):,}")

sales = remove_duplicates(
    sales,
    ["item_id", "store_id"]
)

if sales[metadata_columns].isna().any().any():
    raise ValueError("Missing product or store identifiers.")

if sales[day_columns].isna().any().any():
    raise ValueError("Missing daily sales values.")

if (sales[day_columns] < 0).any().any():
    raise ValueError("Negative sales values found.")

print("Sales validation complete.")

products = sales[
    ["item_id", "dept_id", "cat_id"]
].copy()

products = remove_duplicates(
    products,
    ["item_id"]
)

products.to_csv(
    CLEANED / "products.csv",
    index=False
)

print(f"Unique products: {len(products):,}")

stores = sales[
    ["store_id", "state_id"]
].copy()

stores = remove_duplicates(
    stores,
    ["store_id"]
)

stores.to_csv(
    CLEANED / "stores.csv",
    index=False
)

print(f"Unique stores: {len(stores):,}")

print("\nAggregating daily sales into weekly sales...")

sales_calendar = calendar[
    calendar["d"].isin(day_columns)
]

if len(sales_calendar) != len(day_columns):
    raise ValueError("Some sales days are missing from calendar.")

weekly_sales_path = CLEANED / "sales_weekly.csv"

first_write = True
total_rows = 0

for week, group in sales_calendar.groupby("wm_yr_wk"):

    week_days = group["d"].tolist()

    weekly = sales[
        ["item_id", "store_id"]
    ].copy()

    weekly["wm_yr_wk"] = week
    weekly["week_start"] = group["date"].min()

    weekly["units_sold"] = (
        sales[week_days].sum(axis=1)
    )

    weekly["days_observed"] = len(week_days)

    weekly.to_csv(
        weekly_sales_path,
        mode="w" if first_write else "a",
        header=first_write,
        index=False
    )

    first_write = False
    total_rows += len(weekly)

print(f"Weekly sales observations: {total_rows:,}")
print("Weekly sales aggregation complete.")

print("\n" + "=" * 50)
print("M5 DATA CLEANING COMPLETE")
print("=" * 50)

print(f"Products: {len(products):,}")
print(f"Stores: {len(stores):,}")
print(f"Price observations: {len(prices):,}")
print(f"Calendar weeks: {len(weekly_calendar):,}")
print(f"Weekly sales observations: {total_rows:,}")

print("\nGenerated files:")

for file in sorted(CLEANED.glob("*.csv")):
    size = file.stat().st_size / (1024 ** 2)
    print(f"  {file.name} — {size:.2f} MB")

print(f"\nSaved to: {CLEANED}")