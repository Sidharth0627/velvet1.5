from pathlib import Path
import csv
import psycopg
from psycopg import sql

ROOT = Path(__file__).resolve().parent.parent
M5 = ROOT / "data" / "cleaned" / "m5"
OLIST = ROOT / "data" / "cleaned" / "olist"

DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "price_arbitrage",
    "user": "admin",
    "password": "priceproject"
}

def stage(cur, path, table):
    print(f"Loading {path.parent.name}/{path.name}...")

    with path.open("r", encoding="utf-8", newline="") as f:
        columns = [
            col.lower() for col in next(csv.reader(f))
        ]

    cur.execute(
        sql.SQL("CREATE TEMP TABLE {} ({})").format(
            sql.Identifier(table),
            sql.SQL(", ").join(
                sql.SQL("{} TEXT").format(sql.Identifier(col))
                for col in columns
            )
        )
    )

    with path.open("rb") as f:
        with cur.copy(
            sql.SQL(
                "COPY {} FROM STDIN WITH (FORMAT CSV, HEADER TRUE)"
            ).format(sql.Identifier(table))
        ) as copy:

            while chunk := f.read(1024 * 1024):
                copy.write(chunk)

    print(f"Staging complete: {table}")


def execute(cur, name, query):
    print(f"\nImporting {name}...")
    cur.execute(query)
    print(f"Rows inserted: {cur.rowcount:,}")


def main():

    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:

            stage(cur, M5 / "products.csv", "m5_products")
            stage(cur, M5 / "stores.csv", "m5_stores")
            stage(cur, M5 / "calendar_weekly.csv", "m5_calendar")
            stage(cur, M5 / "prices_cleaned.csv", "m5_prices")
            stage(cur, M5 / "sales_weekly.csv", "m5_sales")

            stage(cur, OLIST / "products.csv", "olist_products")
            stage(cur, OLIST / "sellers.csv", "olist_sellers")
            stage(cur, OLIST / "prices_weekly.csv", "olist_prices")

            execute(cur, "M5 products", """
                INSERT INTO product (
                    product_id, source, original_id,
                    category, department
                )
                SELECT
                    'M5_' || item_id,
                    'M5',
                    item_id,
                    cat_id,
                    dept_id
                FROM m5_products
                ON CONFLICT DO NOTHING;
            """)

            execute(cur, "Olist products", """
                INSERT INTO product (
                    product_id, source, original_id,
                    category, metadata
                )
                SELECT
                    'OLIST_' || product_id,
                    'OLIST',
                    product_id,
                    category,
                    to_jsonb(p) - 'product_id' - 'category'
                FROM olist_products p
                ON CONFLICT DO NOTHING;
            """)

            execute(cur, "M5 stores", """
                INSERT INTO seller_or_store (
                    seller_id, source, original_id, state
                )
                SELECT
                    'M5_' || store_id,
                    'M5',
                    store_id,
                    state_id
                FROM m5_stores
                ON CONFLICT DO NOTHING;
            """)

            execute(cur, "Olist sellers", """
                INSERT INTO seller_or_store (
                    seller_id, source, original_id,
                    city, state, zip_code
                )
                SELECT
                    'OLIST_' || seller_id,
                    'OLIST',
                    seller_id,
                    seller_city,
                    seller_state,
                    seller_zip_code_prefix
                FROM olist_sellers
                ON CONFLICT DO NOTHING;
            """)

            execute(cur, "M5 calendar", """
                INSERT INTO calendar_week (
                    week_start, week_end, wm_yr_wk,
                    event_days, snap_ca_days,
                    snap_tx_days, snap_wi_days
                )
                SELECT
                    week_start::DATE,
                    week_end::DATE,
                    wm_yr_wk::INTEGER,
                    event_days::INTEGER,
                    snap_ca_days::INTEGER,
                    snap_tx_days::INTEGER,
                    snap_wi_days::INTEGER
                FROM m5_calendar
                ON CONFLICT DO NOTHING;
            """)

            execute(cur, "Additional Olist calendar weeks", """
                INSERT INTO calendar_week (
                    week_start, week_end
                )
                SELECT DISTINCT
                    week_start::DATE,
                    week_start::DATE + 6
                FROM olist_prices
                ON CONFLICT DO NOTHING;
            """)

            execute(cur, "M5 prices", """
                INSERT INTO price_observation (
                    product_id, seller_id, week_start,
                    price, freight, currency
                )
                SELECT
                    'M5_' || item_id,
                    'M5_' || store_id,
                    week_start::DATE,
                    sell_price::NUMERIC,
                    0,
                    'USD'
                FROM m5_prices
                ON CONFLICT DO NOTHING;
            """)

            execute(cur, "Olist prices", """
                INSERT INTO price_observation (
                    product_id, seller_id, week_start,
                    price, freight, currency
                )
                SELECT
                    'OLIST_' || product_id,
                    'OLIST_' || seller_id,
                    week_start::DATE,
                    price::NUMERIC,
                    freight::NUMERIC,
                    'BRL'
                FROM olist_prices
                ON CONFLICT DO NOTHING;
            """)

            execute(cur, "M5 weekly sales", """
                INSERT INTO sales_weekly (
                    product_id, seller_id, week_start,
                    units_sold, days_observed
                )
                SELECT
                    'M5_' || item_id,
                    'M5_' || store_id,
                    week_start::DATE,
                    units_sold::INTEGER,
                    days_observed::INTEGER
                FROM m5_sales
                ON CONFLICT DO NOTHING;
            """)

            execute(cur, "Olist weekly sales", """
                INSERT INTO sales_weekly (
                    product_id, seller_id, week_start,
                    units_sold, days_observed
                )
                SELECT
                    'OLIST_' || product_id,
                    'OLIST_' || seller_id,
                    week_start::DATE,
                    units_sold::INTEGER,
                    NULL
                FROM olist_prices
                ON CONFLICT DO NOTHING;
            """)

            print("\nUpdating database statistics...")

            cur.execute("ANALYZE product;")
            cur.execute("ANALYZE seller_or_store;")
            cur.execute("ANALYZE calendar_week;")
            cur.execute("ANALYZE price_observation;")
            cur.execute("ANALYZE sales_weekly;")

            print("\n" + "=" * 50)
            print("POSTGRESQL IMPORT SUMMARY")
            print("=" * 50)

            tables = [
                "product",
                "seller_or_store",
                "calendar_week",
                "price_observation",
                "sales_weekly",
                "dq_results",
                "predictions"
            ]

            for table in tables:
                cur.execute(
                    sql.SQL("SELECT COUNT(*) FROM {}").format(
                        sql.Identifier(table)
                    )
                )

                count = cur.fetchone()[0]
                print(f"{table:<25} {count:>12,}")

        conn.commit()

    print("\nPOSTGRESQL IMPORT COMPLETE")


if __name__ == "__main__":
    main()