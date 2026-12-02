from pathlib import Path
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "olist"
CLEANED = ROOT / "data" / "cleaned" / "olist"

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


def save(df, filename):
    df.to_csv(CLEANED / filename, index=False)
    print(f"Saved {filename}: {len(df):,} rows")

print("\nLoading Olist datasets...")

products = pd.read_csv(
    RAW / "olist_products_dataset.csv"
)

sellers = pd.read_csv(
    RAW / "olist_sellers_dataset.csv"
)

orders = pd.read_csv(
    RAW / "olist_orders_dataset.csv"
)

items = pd.read_csv(
    RAW / "olist_order_items_dataset.csv"
)

reviews = pd.read_csv(
    RAW / "olist_order_reviews_dataset.csv"
)

customers = pd.read_csv(
    RAW / "olist_customers_dataset.csv"
)

translations = pd.read_csv(
    RAW / "product_category_name_translation.csv"
)

datasets = {
    "Products": products,
    "Sellers": sellers,
    "Orders": orders,
    "Order Items": items,
    "Reviews": reviews,
    "Customers": customers,
    "Category Translations": translations
}

for name, df in datasets.items():
    inspect(df, name)


print("\nCleaning products...")

products = products.dropna(subset=["product_id"])

products = remove_duplicates(
    products,
    ["product_id"]
)

translations = translations.dropna(
    subset=["product_category_name"]
)

translations = remove_duplicates(
    translations,
    ["product_category_name"]
)

products = products.merge(
    translations,
    on="product_category_name",
    how="left",
    validate="many_to_one"
)

products["product_category_name_english"] = (
    products["product_category_name_english"]
    .fillna(products["product_category_name"])
    .fillna("unknown")
)

products = products.rename(
    columns={
        "product_category_name_english": "category"
    }
)

products = products.drop(
    columns=["product_category_name"]
)

numeric_columns = [
    "product_name_lenght",
    "product_description_lenght",
    "product_photos_qty",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm"
]

for col in numeric_columns:
    products[col] = pd.to_numeric(
        products[col],
        errors="coerce"
    )

    products.loc[products[col] < 0, col] = np.nan

products = products.rename(
    columns={
        "product_name_lenght": "product_name_length",
        "product_description_lenght": "product_description_length"
    }
)

save(products, "products.csv")

print("\nCleaning sellers...")

sellers = sellers.dropna(subset=["seller_id"])

sellers = remove_duplicates(
    sellers,
    ["seller_id"]
)

sellers["seller_city"] = (
    sellers["seller_city"]
    .str.strip()
    .str.lower()
)

sellers["seller_state"] = (
    sellers["seller_state"]
    .str.strip()
    .str.upper()
)

sellers["seller_zip_code_prefix"] = (
    sellers["seller_zip_code_prefix"]
    .astype("string")
    .str.zfill(5)
)

save(sellers, "sellers.csv")

print("\nCleaning customers...")

customers = customers.dropna(
    subset=["customer_id"]
)

customers = remove_duplicates(
    customers,
    ["customer_id"]
)

customers["customer_city"] = (
    customers["customer_city"]
    .str.strip()
    .str.lower()
)

customers["customer_state"] = (
    customers["customer_state"]
    .str.strip()
    .str.upper()
)

customers["customer_zip_code_prefix"] = (
    customers["customer_zip_code_prefix"]
    .astype("string")
    .str.zfill(5)
)

save(customers, "customers.csv")

print("\nCleaning orders...")

orders = orders.dropna(
    subset=["order_id", "customer_id"]
)

orders = remove_duplicates(
    orders,
    ["order_id"]
)

date_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]

for col in date_columns:
    orders[col] = pd.to_datetime(
        orders[col],
        errors="coerce"
    )

before = len(orders)

orders = orders[
    orders["order_status"] == "delivered"
].copy()

orders = orders.dropna(
    subset=["order_purchase_timestamp"]
)

orders = orders[
    orders["customer_id"].isin(customers["customer_id"])
].copy()

print(f"Excluded orders: {before - len(orders):,}")

orders["purchase_date"] = (
    orders["order_purchase_timestamp"].dt.normalize()
)

orders["week_start"] = (
    orders["purchase_date"]
    - pd.to_timedelta(
        (orders["purchase_date"].dt.weekday + 2) % 7,
        unit="D"
    )
)

save(orders, "orders_cleaned.csv")

print("\nCleaning order items...")

before = len(items)

items = items.dropna(
    subset=[
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id"
    ]
)

items = remove_duplicates(
    items,
    ["order_id", "order_item_id"]
)

items["price"] = pd.to_numeric(
    items["price"],
    errors="coerce"
)

items["freight_value"] = pd.to_numeric(
    items["freight_value"],
    errors="coerce"
)

items = items.dropna(
    subset=["price", "freight_value"]
)

items = items[
    (items["price"] > 0) &
    (items["freight_value"] >= 0) &
    np.isfinite(items["price"]) &
    np.isfinite(items["freight_value"])
].copy()

items = items[
    items["product_id"].isin(products["product_id"]) &
    items["seller_id"].isin(sellers["seller_id"]) &
    items["order_id"].isin(orders["order_id"])
].copy()

print(f"Excluded item rows: {before - len(items):,}")

items = items.merge(
    orders[["order_id", "purchase_date", "week_start"]],
    on="order_id",
    how="inner",
    validate="many_to_one"
)

items["total_price"] = (
    items["price"] + items["freight_value"]
).round(2)

items["currency"] = "BRL"

items["shipping_limit_date"] = pd.to_datetime(
    items["shipping_limit_date"],
    errors="coerce"
)

items = items.sort_values(
    ["product_id", "seller_id", "purchase_date"]
)

save(items, "order_items_cleaned.csv")

print("\nCleaning reviews...")

reviews = reviews.drop_duplicates()

reviews = reviews.dropna(
    subset=["review_id", "order_id", "review_score"]
)

reviews["review_score"] = pd.to_numeric(
    reviews["review_score"],
    errors="coerce"
)

reviews = reviews[
    reviews["review_score"].isin([1, 2, 3, 4, 5])
].copy()

reviews = reviews[
    reviews["order_id"].isin(orders["order_id"])
].copy()

reviews["review_score"] = (
    reviews["review_score"].astype(int)
)

text_columns = [
    "review_comment_title",
    "review_comment_message"
]

for col in text_columns:
    reviews[col] = (
        reviews[col].astype("string").str.strip()
    )

review_date_columns = [
    "review_creation_date",
    "review_answer_timestamp"
]

for col in review_date_columns:
    reviews[col] = pd.to_datetime(
        reviews[col],
        errors="coerce"
    )

save(reviews, "reviews_cleaned.csv")

print("\nGenerating weekly price observations...")

weekly_prices = (
    items.groupby(
        ["product_id", "seller_id", "week_start"]
    )
    .agg(
        price=("price", "mean"),
        freight=("freight_value", "mean"),
        total_price=("total_price", "mean"),
        min_price=("price", "min"),
        max_price=("price", "max"),
        units_sold=("order_item_id", "size")
    )
    .reset_index()
)

price_columns = [
    "price",
    "freight",
    "total_price",
    "min_price",
    "max_price"
]

weekly_prices[price_columns] = (
    weekly_prices[price_columns].round(2)
)

weekly_prices["currency"] = "BRL"

save(weekly_prices, "prices_weekly.csv")

print("\nChecking arbitrage potential...")

seller_counts = (
    items.groupby("product_id")["seller_id"]
    .nunique()
)

multi_seller_products = seller_counts[
    seller_counts > 1
]

weekly_seller_counts = (
    weekly_prices.groupby(
        ["product_id", "week_start"]
    )["seller_id"]
    .nunique()
)

comparable_weeks = weekly_seller_counts[
    weekly_seller_counts > 1
]

print(
    f"Products with multiple sellers: "
    f"{len(multi_seller_products):,}"
)

print(
    f"Same-product, same-week seller comparisons: "
    f"{len(comparable_weeks):,}"
)

print("\n" + "=" * 50)
print("OLIST DATA CLEANING COMPLETE")
print("=" * 50)

print(f"Products: {len(products):,}")
print(f"Sellers: {len(sellers):,}")
print(f"Customers: {len(customers):,}")
print(f"Delivered orders: {len(orders):,}")
print(f"Order items: {len(items):,}")
print(f"Reviews: {len(reviews):,}")
print(f"Weekly price observations: {len(weekly_prices):,}")
print(f"Multi-seller products: {len(multi_seller_products):,}")
print(f"Comparable product-weeks: {len(comparable_weeks):,}")

print("\nGenerated files:")

for file in sorted(CLEANED.glob("*.csv")):
    size = file.stat().st_size / (1024 ** 2)
    print(f"  {file.name} — {size:.2f} MB")

print(f"\nSaved to: {CLEANED}")