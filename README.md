# Velvet — Price Arbitrage & Discount Prediction Engine

CS 210 | Rutgers University | Fall 2026
Kavin Suresh and Sidharth Banigandlapati

Velvet combines historical Walmart and Olist pricing data, PostgreSQL,
MongoDB and machine learning in a Streamlit dashboard. It supports Basic,
Boosted and Distributional forecasts, price history, discount opportunities,
cross-seller comparisons and session-only watchlists. Forecasts use
historical Walmart data, not live prices; Olist is comparison-only.

## Requirements

- Python 3.13, Git, Docker Desktop (or Docker Engine with Compose), and a browser.
- PostgreSQL 16 and MongoDB 7 are installed through Docker Compose.
- Python packages are listed in `requirements.txt` (including XGBoost 2.1.4).
- Recommended: 16 GB RAM and 20 GB free storage; training may require more.
- Commands below use Bash/Zsh (Windows users can use WSL2).

## Downloads

| Resource | Link | Destination |
| [Source code](https://github.com/Sidharth0627/velvet1.5) | Private GitHub or CodeBench upload | Project root |
| [Walmart M5](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) | Kaggle | `data/raw/m5/` |
| [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) | Kaggle | `data/raw/olist/` |
| Cleaned datasets (optional) | On report doc | `data/cleaned/` |
| `ml_features.csv.gz` | On report doc | `handoff/` |
| `predictions.csv` | On report doc | `handoff/` |
| Demo video | On report doc | — |

Follow the original dataset access and redistribution rules. M5 may require accepting Kaggle competition rules. If redistribution is not permitted, use the original sources and regenerate the processed files. Source code is submitted directly to CodeBench, so private GitHub access is not required.

## 1. Install the project

Download and extract the submitted project, then open its root directory (the folder containing `docker-compose.yml`) in a terminal. Run all subsequent commands from this directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/raw/{m5,olist} data/cleaned/{m5,olist} handoff reports
```

## 2. Prepare the datasets

Extract the original CSVs directly into these folders, without extra nested archive directories:

- `data/raw/m5/`: `calendar.csv`, `sell_prices.csv`,
  `sales_train_evaluation.csv`, `sales_train_validation.csv`,
  `sample_submission.csv`.
- `data/raw/olist/`: all nine original Olist CSVs, including the product category translation file.

```bash
python scripts/m5cleaning.py
python scripts/olistcleaning.py
```

The scripts write processed CSVs to `data/cleaned/m5/` and `data/cleaned/olist/`. If approved pre-cleaned data is supplied, extract it into these two folders and skip the cleaning commands.

## 3. Set up Docker and the databases

Start Docker Desktop. PostgreSQL uses container `price_postgres`, host `127.0.0.1`, port `5432`, database `price_arbitrage`, and local role `admin`. MongoDB uses container `price_mongodb` and port `27017`.

Configure a private local database password. Before a fresh setup, ensure the PostgreSQL service in `docker-compose.yml` uses `POSTGRES_PASSWORD: ${PGPASSWORD:?Set PGPASSWORD locally}` and the loader scripts use matching environment variables. Check the existing loader configuration and configure MongoDB authentication locally if enabled. Never commit passwords or authenticated connection URLs.

```bash
export PGHOST=127.0.0.1 PGPORT=5432 PGDATABASE=price_arbitrage PGUSER=admin
printf 'Local PostgreSQL password: '
read -r -s PGPASSWORD
printf '\n'
export PGPASSWORD
docker compose up -d
docker compose ps
docker exec price_postgres pg_isready -U "$PGUSER" -d "$PGDATABASE"
```

Docker Compose automatically reads the configuration in the project root and creates the services and persistent volumes. For an existing database, use its original local password.
After PostgreSQL is ready, run the following **once for a fresh database**:

```bash
docker exec -i price_postgres psql -U admin -d price_arbitrage -v ON_ERROR_STOP=1 < sql/schema.sql
python scripts/load_postgres.py
python scripts/load_mongodb.py
docker exec -i price_postgres psql -U admin -d price_arbitrage -v ON_ERROR_STOP=1 < sql/features.sql
docker exec -i price_postgres psql -U admin -d price_arbitrage -v ON_ERROR_STOP=1 < sql/indexes.sql
docker exec -i price_postgres psql -U admin -d price_arbitrage -v ON_ERROR_STOP=1 < sql/data_quality.sql
```

To access PostgreSQL directly, run:

`docker exec -it price_postgres psql -U admin -d price_arbitrage`

Use `\dt` to list tables and `\q` to exit. The schema uses yearly price partitions, indexes and the materialized view `mv_price_features`; MongoDB stores Olist reviews.

## 4. Install model artifacts

Place `predictions.csv` in `handoff/`. Check the `predictions` table
count first; run the import only if it is empty:

```bash
docker exec -i price_postgres psql -U admin -d price_arbitrage -c "SELECT COUNT(*) FROM predictions;"
docker exec -i price_postgres psql -U admin -d price_arbitrage -v ON_ERROR_STOP=1 -c "COPY predictions (product_id, seller_id, week_start, horizon_weeks, discount_threshold, drop_probability, actual_drop, model_name, model_version) FROM STDIN WITH (FORMAT CSV, HEADER TRUE);" < handoff/predictions.csv
```

Extract `forecast_models.zip` so the files are arranged exactly as follows:

```text
handoff/
├── predictions.csv
├── ml_features.csv.gz
└── forecast_models/
    ├── features.sqlite3
    ├── metadata.json
    ├── path_library.npz
    └── path_model.json
```

For notebooks, download the feature export and decompress it using
`gzip -dc handoff/ml_features.csv.gz > handoff/ml_features.csv`.

Alternatively, regenerate it:

```bash
docker exec -i price_postgres psql -U admin -d price_arbitrage -v ON_ERROR_STOP=1 -c "COPY (SELECT * FROM mv_price_features) TO STDOUT WITH CSV HEADER" > handoff/ml_features.csv
```

Expected counts: 6,918,985 price records, 8,554,084 sales records, 6,841,121 feature rows, 4,146,214 predictions and 96,361 MongoDB reviews.

The full feature CSV is not required for dashboard use with the supplied model artifacts.

## 5. Run the dashboard

With Docker running, the virtual environment active and the connection variables set:

```bash
python -m streamlit run dashboard/app.py
```

Open http://localhost:8501.

No retraining is required. Distributional mode requires a matching 2016 observation. For a quick test, select `FOODS_1_001`, store `CA_1`, May 21, 2016, four weeks and a 5% discount.
Expected probabilities: Basic 0.61%, Boosted 0.43%, Distributional 0.52%.

## 6. Reproduce the analysis and benchmarks

Run `python -m jupyter lab`. Start with `analysis/data_checks.ipynb` and `analysis/eda.ipynb`, then follow the notebooks in `ml/notebooks/`: feature engineering, model training, evaluation, experiments, predictions, flexible forecast checks and distributional forecasting.

Follow each notebook's input paths and artifact requirements. Training is optional for the dashboard demo.
Run the database benchmark using:

```bash
python scripts/benchmark_database.py
```

It saves query plans and timings to `reports/database_benchmark.json`.

Original median speedups: indexing 907.29×, partition pruning 5.29×, materialized retrieval 896.89×. These are workload-specific results.

## 7. Shutdown and submission

Press Ctrl+C to stop Streamlit, then run `docker compose stop` to stop the databases without deleting their data.

To resume, activate the environment, set the connection variables, run `docker compose up -d` and launch Streamlit again.

Do not use `docker compose down -v` unless intentionally deleting database data.

The CodeBench submission includes Python scripts, notebooks, SQL files, Docker configuration, requirements, report and external resource links.

If CodeBench does not support Docker or Streamlit, download the source and use the local setup above. CodeBench compatibility and a clean installation have not been independently verified; check loader settings and notebook-specific dependencies if needed.

## Contributions and AI use

Kavin: ETL, database design, SQL features, benchmarking, dashboard
and integration.

Sidharth: EDA, feature validation, model training, evaluation
and forecasting backend.