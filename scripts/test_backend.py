from pathlib import Path
import sys
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.backend_calcs import VelvetEngine

with psycopg.connect(
    host="localhost",
    port=5432,
    dbname="price_arbitrage",
    user="admin",
    password="priceproject",
    autocommit=True
) as conn:

    conn.read_only = True
    engine = VelvetEngine(conn)

    product = "M5_FOODS_1_001"
    store = "M5_CA_1"

    print("\nSUPPORTED OPTIONS")
    print(engine.get_supported_options())

    print("\nPRODUCT SEARCH")
    print(engine.get_products(search="FOODS", limit=3))

    print("\nAVAILABLE STORES")
    print(engine.get_stores(product))

    dates = engine.get_prediction_dates(product, store, 4)

    if not dates:
        raise RuntimeError("No saved predictions found")

    as_of = dates[-1]

    for mode in ["basic", "boosted"]:
        for discount in [5, 7.5]:

            result = engine.get_prediction(
                product_id=product,
                seller_id=store,
                as_of=as_of,
                horizon_weeks=4,
                drop_pct=discount,
                mode=mode
            )

            print(f"\n{mode.upper()} — {discount}% DISCOUNT")
            print("Observation date:", as_of)
            print("Mode used:", result["mode_used"])
            print("Current price:", result["current_price"])
            print("Target price:", result["target_price"])
            print("Probability:", result["probability_at_or_below_target"])
            print("Saved 5% probability:", result["saved_5_pct_probability"])
            print("Expected price:", result["expected_end_price"])
            print("Warnings:", result["warnings"])

    print("\nBACKEND TEST COMPLETE")