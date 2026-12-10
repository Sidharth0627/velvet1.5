
# Train a supervised distribution over 12-week price trajectories
# Dashboard only reads the published bundle

from pathlib import Path
import json
import sqlite3
import tempfile
import os

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize_scalar

KEYS = ["product_id", "seller_id", "week_start"]
CATEGORICALS = ["category", "department", "state"]
NUMERIC = [
    "price", "price_change_pct", "volatility_4", "volatility_13",
    "volatility_52", "drops_last_52", "weeks_since_last_drop",
    "cross_store_difference_pct", "previous_week_sales", "rolling_sales_4",
    "rolling_sales_13", "month", "week_number", "event_days", "snap_days"
]
RATIO_SOURCES = {"ratio_max52": "max_price_52", "ratio_avg13": "rolling_avg_13",
                 "ratio_avg4": "rolling_avg_4"}
HORIZON = 12
VERSION = "distributional-v1"


def load_features(path):

    columns = KEYS + CATEGORICALS + NUMERIC + list(RATIO_SOURCES.values())
    dtypes = {column: "float32" for column in NUMERIC + list(RATIO_SOURCES.values())}

    for column in ["product_id", "seller_id"] + CATEGORICALS:
        dtypes[column] = "category"
    frame = pd.read_csv(path, usecols=columns, dtype=dtypes, parse_dates=["week_start"])
    frame = frame.sort_values(KEYS).reset_index(drop=True)

    if frame.duplicated(KEYS).any() or frame[KEYS].isna().any().any():
        raise ValueError("Missing or duplicate observation keys")
    cents = np.rint(frame["price"].to_numpy(dtype=np.float64) * 100)

    if not np.isfinite(cents).all() or (cents < 1).any():
        raise ValueError("Expected positive finite cent prices")
    frame["price"] = (cents / 100).astype(np.float32)

    for name, source in RATIO_SOURCES.items():
        frame[name] = frame["price"] / frame[source].where(frame[source] > 0)
    for name in ["volatility_4", "volatility_13", "volatility_52", "cross_store_difference_pct"]:
        frame[name] = frame[name].mask(frame[name].abs() < 1e-9, 0)

    return frame


def eligible_positions(frame):

    dates = frame["week_start"].to_numpy(dtype="datetime64[D]")
    product = frame["product_id"].cat.codes.to_numpy()
    seller = frame["seller_id"].cat.codes.to_numpy()

    boundaries = np.ones(len(frame), dtype=bool)
    boundaries[1:] = ((product[1:] != product[:-1]) | (seller[1:] != seller[:-1])
                      | (np.diff(dates) != np.timedelta64(7, "D")))
    runs = np.cumsum(boundaries)

    positions = np.arange(max(0, len(frame) - HORIZON))
    positions = positions[runs[positions] == runs[positions + HORIZON]]
    years = frame["week_start"].dt.year.to_numpy()
    start_year = years[positions]
    end_year = years[positions + HORIZON]

    # Purge at split boundaries
    return {
        "train": positions[(start_year <= 2014) & (end_year <= 2014)],
        "validation": positions[(start_year == 2015) & (end_year == 2015)],
        "test": positions[(start_year == 2016) & (end_year == 2016)]
    }


def sampled_positions(positions, size, rng):
    return np.sort(rng.choice(positions, size=min(size, len(positions)), replace=False))


def price_paths(frame, positions):
    cents = np.rint(frame["price"].to_numpy(dtype=np.float64) * 100).astype(np.int64)
    future_indices = positions[:, None] + np.arange(1, HORIZON + 1)

    return cents[future_indices] / cents[positions, None]


def movement_classes(paths):

    """
    17 possible regimes: flat, early/late drops, rises, and mixed paths
    The four severity bands are <5%, 5-<10%, 10-<20%, and >=20%
    Mixed paths have both a price above and a price below the starting price
    """

    minimum = paths.min(axis=1)
    maximum = paths.max(axis=1)
    down = minimum < 1
    up = maximum > 1

    drop_band = np.searchsorted([0.05, 0.10, 0.20], 1 - minimum + 1e-10, side="right")
    rise_band = np.searchsorted([0.05, 0.10, 0.20], maximum - 1 + 1e-10, side="right")
    late_drop = paths[:, :4].min(axis=1) >= 1

    labels = np.zeros(len(paths), dtype=np.int32)
    only_down = down & ~up
    only_up = up & ~down
    mixed = up & down

    labels[only_down] = 1 + 2 * drop_band[only_down] + late_drop[only_down].astype(int)
    labels[only_up] = 9 + rise_band[only_up]
    labels[mixed] = 13 + drop_band[mixed]

    return labels


def feature_spec(frame, train_positions):

    categories = {}

    for column in CATEGORICALS:
        categories[column] = sorted(frame.iloc[train_positions][column].dropna().unique().tolist())
    columns = NUMERIC + list(RATIO_SOURCES)

    for column, values in categories.items():
        for value in values:
            columns.append(f"{column}={value}")

    return {"categories": categories, "columns": columns}


def feature_matrix(frame, positions, spec):

    selected = frame.iloc[positions]
    matrix = np.empty((len(positions), len(spec["columns"])), dtype=np.float32)
    numeric_columns = NUMERIC + list(RATIO_SOURCES)
    matrix[:, :len(numeric_columns)] = selected[numeric_columns].to_numpy(dtype=np.float32)
    offset = len(numeric_columns)

    for column, values in spec["categories"].items():
        for value in values:
            matrix[:, offset] = selected[column].eq(value).to_numpy(dtype=np.float32)
            offset += 1

    matrix[~np.isfinite(matrix)] = np.nan

    return matrix


def temperature_scale(probabilities, temperature):

    logits = np.log(np.clip(probabilities, 1e-15, 1)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)

    return weights / weights.sum(axis=1, keepdims=True)


def fit_temperature(probabilities, labels):

    def loss(temperature):
        calibrated = temperature_scale(probabilities, temperature)
        return float(-np.log(np.clip(calibrated[np.arange(len(labels)), labels], 1e-15, 1)).mean())
    
    result = minimize_scalar(loss, bounds=(0.5, 3.0), method="bounded")
    
    if result.success and loss(result.x) < loss(1.0):
        return float(result.x)
    
    return 1.0


def write_snapshot(path, frame, spec):

    """
    An indexed, read-only-at-runtime snapshot of 2016 features, with no labels
    """

    positions = np.flatnonzero(frame["week_start"].dt.year.to_numpy() == 2016)
    if not len(positions):
        raise ValueError("No 2016 observations for the deployment snapshot")
    
    with sqlite3.connect(path) as connection:
        connection.execute("""CREATE TABLE features (
            product_id TEXT NOT NULL, seller_id TEXT NOT NULL, week_start TEXT NOT NULL,
            current_cents INTEGER NOT NULL, vector BLOB NOT NULL,
            PRIMARY KEY (product_id, seller_id, week_start)) WITHOUT ROWID""")
        
        for start in range(0, len(positions), 25000):
            batch = positions[start:start + 25000]
            matrix = feature_matrix(frame, batch, spec)
            keys = frame.iloc[batch][KEYS + ["price"]]
            records = []

            for index, row in enumerate(keys.itertuples(index=False)):
                vector = matrix[index].astype("<f4", copy=False).tobytes()
                records.append((str(row.product_id), str(row.seller_id), row.week_start.date().isoformat(),
                                int(round(float(row.price) * 100)), vector))
            connection.executemany("INSERT INTO features VALUES (?, ?, ?, ?, ?)", records)
    
    return len(positions)


def train_bundle(frame, destination, train_size=600000, validation_size=100000,
                 paths_per_class=192, rounds=120, seed=42, threads=6):
    
    """
    Train once and publish only after all artifact writes succeed
    """

    destination = Path(destination)

    if destination.exists():
        raise FileExistsError(f"Bundle already exists: {destination}. Move it aside before rebuilding")
    
    destination.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    splits = eligible_positions(frame)
    
    for name, positions in splits.items():
        print(f"{name}: {len(positions):,} complete 12-week windows", flush=True)
        if not len(positions):
            raise ValueError(f"No eligible {name} observations")
        
    train = sampled_positions(splits["train"], train_size, rng)
    validation = sampled_positions(splits["validation"], validation_size, rng)
    training_paths = price_paths(frame, train)
    training_classes = movement_classes(training_paths)
    class_codes, labels = np.unique(training_classes, return_inverse=True)

    if len(class_codes) < 2:
        raise ValueError("Training sample contains fewer than two movement classes")
    
    validation_classes = movement_classes(price_paths(frame, validation))
    known = np.isin(validation_classes, class_codes)
    known_validation = validation[known]
    validation_labels = np.searchsorted(class_codes, validation_classes[known])

    if not len(known_validation):
        raise ValueError("No validation classes represented in training")
    
    spec = feature_spec(frame, train)
    train_matrix = xgb.DMatrix(feature_matrix(frame, train, spec), label=labels)
    validation_matrix = xgb.DMatrix(feature_matrix(frame, known_validation, spec), label=validation_labels)
    
    print(f"Training {len(class_codes)} path classes on {len(train):,} observations", flush=True)
    
    model = xgb.train({"objective": "multi:softprob", "num_class": len(class_codes),
                       "eval_metric": "mlogloss", "tree_method": "hist", "max_depth": 5,
                       "eta": 0.12, "subsample": 0.85, "colsample_bytree": 0.85,
                       "min_child_weight": 10, "seed": seed, "nthread": threads},
                      train_matrix, num_boost_round=rounds, evals=[(validation_matrix, "validation")],
                      early_stopping_rounds=15, verbose_eval=10)
    
    model = model[:model.best_iteration + 1]
    raw = model.predict(validation_matrix)
    temperature = fit_temperature(raw, validation_labels)
    calibrated = temperature_scale(raw, temperature)

    # The library is a random sample of observed paths within each class
    # It is drawn only from training years, and the classifier learns class masses
    library = []
    path_classes = []
    class_counts = []

    for index, code in enumerate(class_codes):
        candidates = np.flatnonzero(training_classes == code)
        chosen = sampled_positions(candidates, paths_per_class, rng)
        library.append(training_paths[chosen])
        path_classes.extend([index] * len(chosen))
        class_counts.append(int(len(candidates)))

    metadata = {"version": VERSION, "horizon": HORIZON, "feature_spec": spec,
                "class_codes": class_codes.tolist(), "training_class_counts": class_counts,
                "temperature": temperature, "train_rows": len(train),
                "validation_rows": len(validation), "validation_unseen_class_rows": int((~known).sum()),
                "validation_log_loss_raw": float(-np.log(np.clip(raw[np.arange(len(raw)), validation_labels], 1e-15, 1)).mean()),
                "validation_log_loss_calibrated": float(-np.log(np.clip(calibrated[np.arange(len(raw)), validation_labels], 1e-15, 1)).mean()),
                "boosting_rounds": model.num_boosted_rounds(), "seed": seed,
                "xgboost_version": xgb.__version__, "training_end": "2014-12-31",
                "calibration_end": "2015-12-31"}
    
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="distributional-build-") as temp:
        staging = Path(temp) / "bundle"
        staging.mkdir()
        model.save_model(str(staging / "path_model.json"))
        np.savez_compressed(staging / "path_library.npz", paths=np.concatenate(library),
                            classes=np.asarray(path_classes, dtype=np.int32))
        print("Writing indexed 2016 feature snapshot", flush=True)
        metadata["snapshot_rows"] = write_snapshot(staging / "features.sqlite3", frame, spec)
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2))
        os.replace(staging, destination)
        
    return metadata
