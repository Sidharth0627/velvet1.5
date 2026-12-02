from pathlib import Path
import pandas as pd
from pymongo import MongoClient, UpdateOne

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data/cleaned/olist/reviews_cleaned.csv"

client = MongoClient(
    "mongodb://localhost:27017/",
    serverSelectionTimeoutMS=5000
)

client.admin.command("ping")

db = client["price_arbitrage"]
collection = db["reviews"]

print("Connected to MongoDB.")

reviews = pd.read_csv(FILE)

reviews = reviews.astype(object).where(
    pd.notna(reviews), None
)

collection.create_index("order_id")
collection.create_index("review_id")
collection.create_index("review_score")

operations = []

for record in reviews.to_dict("records"):

    record["source"] = "OLIST"

    operations.append(
        UpdateOne(
            record,
            {"$set": record},
            upsert=True
        )
    )

    if len(operations) >= 5000:
        collection.bulk_write(operations)
        operations = []

if operations:
    collection.bulk_write(operations)

print("\nMONGODB IMPORT COMPLETE")
print(f"Reviews: {collection.count_documents({}):,}")

client.close()