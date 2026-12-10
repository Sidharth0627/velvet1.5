"""Read-only connections to the existing local Velvet database."""
import os
from contextlib import contextmanager

import psycopg
from ml.backend_calcs import VelvetEngine


@contextmanager
def engine_connection():
    settings = {
        "host": os.getenv("PGHOST", "127.0.0.1"),
        "port": int(os.getenv("PGPORT", "5432")),
        "dbname": os.getenv("PGDATABASE", "price_arbitrage"),
        "user": os.getenv("PGUSER", "admin"),
        "connect_timeout": 5,
        "autocommit": True,
        "options": "-c statement_timeout=60000",
    }
    if os.getenv("PGPASSWORD"):
        settings["password"] = os.environ["PGPASSWORD"]
    with psycopg.connect(**settings) as conn:
        conn.read_only = True
        yield VelvetEngine(conn)


def prediction_dates():
    with engine_connection() as engine:
        with engine.connection.cursor() as cur:
            cur.execute("""SELECT DISTINCT week_start FROM predictions
                           WHERE model_name='xgboost' AND model_version=%s
                           AND discount_threshold=5 ORDER BY week_start""",
                        (engine.model_version,))
            return [row[0].isoformat() for row in cur.fetchall()]


def price_dates(source):
    with engine_connection() as engine:
        with engine.connection.cursor() as cur:
            cur.execute("""SELECT DISTINCT o.week_start FROM price_observation o
                           JOIN product p ON p.product_id=o.product_id
                           WHERE p.source=%s ORDER BY o.week_start""", (source,))
            return [row[0].isoformat() for row in cur.fetchall()]
