# imports

import numpy as np
import pandas as pd
import sklearn

from pathlib import Path
import gc
import json
import time
import uuid
import joblib

from .baselines import baseline_scores
from .config import GROUPS, HORIZONS, KEYS, SEED, THRESHOLD
from .data import split_masks
from .evaluate import evaluate
from .preprocessing import make_preprocessor, model_frame, transform


BASELINES = ("seasonal_naive", "drop_rate_baseline")
LEARNERS = ("xgboost", "logistic_regression", "random_forest")
SPLITS = ("train", "validation", "test")

# feature engineering functions

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = path.with_suffix(path.suffix + ".tmp")
    temporary_file.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temporary_file.replace(path)


def new_build(root, source, rf_fraction=0.2):

    """Create unique folder for each feature engineering run"""

    if not 0 < rf_fraction <= 1:
        raise ValueError("rf_fraction must be between 0 and 1")

    source = Path(source).resolve()
    build_id = uuid.uuid4().hex[:12]
    build = Path(root) / "handoff" / "ml_pipeline" / build_id
    build.mkdir(parents = True)

    config = {
        "build_id": build_id,
        "source": str(source),
        "source_bytes": source.stat().st_size,
        "source_mtime_ns": source.stat().st_mtime_ns,
        "horizons": list(HORIZONS),
        "threshold": THRESHOLD,
        "rf_fraction": rf_fraction,
        "seed": SEED
    }
    write_json(build / "build.json", config)

    return build

def current_build(root):

    """Find the last completed feature build"""

    pointer = Path(root) / "handoff" / "ml_pipeline" / "current.json"
    if not pointer.exists():
        raise FileNotFoundError("Run feature_engineering.ipynb first")

    build_id = json.loads(pointer.read_text())["build_id"]
    build = pointer.parent / build_id
    if not (build / "manifest.json").exists():
        raise RuntimeError("Feature build incomplete")
    
    return build

def save_history(df, build):

    """Keep prices and labels for the later price movement analysis"""

    label_columns = [f"y_h{h}" for h in HORIZONS]
    columns = KEYS + ["price"] + label_columns
    df[columns].to_pickle(Path(build) / "price_history.pkl")

def _save_matrix(df, indices, name, prep, dest, batch_size=200_000):
    
    # batches for better memory usage

    n_features = len(prep.get_feature_names_out())
    matrix = np.lib.format.open_memmap(
        dest, mode="w+", dtype=np.float32,
        shape=(len(indices), n_features),
    )

    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]
        frame = model_frame(df.iloc[batch_indices], name)
        batch = transform(prep, frame)

        # none of the models should receive infinity
        has_infinity = np.isinf(batch).any()
        has_missing = np.isnan(batch).any()
        if has_infinity or (name != "xgboost" and has_missing):
            raise ValueError(f"Invalid matrix values: {name}, {dest}")

        matrix[start:start + len(batch)] = batch

    matrix.flush()
    del matrix

def _save_split_data(df, folder, horizon, indices):

    """Save shared labels, row IDs, metadata, and baseline scores"""

    baseline_predictions = baseline_scores(df, horizon)
    historical = df.loc[df.week_start < "2015-01-01"]
    changed = historical.groupby(KEYS[:2], observed=True).price.nunique().gt(1)
    summary = []

    for split, rows in indices.items():
        labels = df.iloc[rows][f"y_h{horizon}"].to_numpy(dtype=np.int8)

        if len(np.unique(labels)) != 2:
            raise ValueError(f"{split} has only one class at h={horizon}")

        np.save(folder / f"y_{split}.npy", labels)
        np.save(folder / f"rows_{split}.npy", rows)

        summary.append({
            "horizon": horizon,
            "split": split,
            "rows": len(labels),
            "positives": int(labels.sum()),
            "rate": float(labels.mean()),
        })

        if split == "train":
            continue

        metadata_columns = KEYS + ["category", "department", "state", "month"]
        metadata = df.iloc[rows][metadata_columns].copy().reset_index(drop=True)

        series = pd.MultiIndex.from_frame(metadata[KEYS[:2]])
        metadata["changed_before_2015"] = (
            changed.reindex(series).fillna(False).to_numpy(dtype=bool)
        )
        metadata.to_pickle(folder / f"metadata_{split}.pkl")

        for model_name, scores in baseline_predictions.items():
            np.save(folder / f"{model_name}_{split}.npy", scores[rows])

    return summary

def _training_positions(n_rows, name, rf_fraction):

    if name != "random_forest":
        return np.arange(n_rows)

    rng = np.random.default_rng(SEED)
    sample_size = max(1, int(n_rows * rf_fraction))
    return np.sort(rng.choice(n_rows, sample_size, replace=False))

def _save_model_features(df, folder, horizon, name, indices, rf_fraction):

    model_folder = folder / name
    model_folder.mkdir(exist_ok=True)

    train_rows = indices["train"]
    positions = _training_positions(len(train_rows), name, rf_fraction)
    np.save(model_folder / "train_positions.npy", positions)
    train_rows = train_rows[positions]

    # Fit preprocessing on training data and reuse it for every split

    training_frame = model_frame(df.iloc[train_rows], name)
    preprocessor = make_preprocessor(name)
    preprocessor.fit(training_frame)
    del training_frame

    joblib.dump(preprocessor, model_folder / "preprocessor.joblib")
    feature_names = list(preprocessor.get_feature_names_out())
    write_json(model_folder / "columns.json", feature_names)

    for split in SPLITS:
        rows = train_rows if split == "train" else indices[split]
        path = model_folder / f"X_{split}.npy"
        _save_matrix(df, rows, name, preprocessor, path)
        print(
            f"h={horizon} {name:20} {split:10} "
            f"X=({len(rows):,}, {len(feature_names)})",
            flush=True,
        )

def save_horizon(df, build, h):
    
    build = Path(build)
    folder = build / f"h{h}"
    folder.mkdir(exist_ok=True)
    config = json.loads((build / "build.json").read_text())

    masks = split_masks(df, h)
    indices = {
        split: np.flatnonzero(mask.to_numpy())
        for split, mask in masks.items()
    }
    summary = _save_split_data(df, folder, h, indices)

    for name in LEARNERS:
        _save_model_features(df, folder, h, name, indices, config["rf_fraction"])
        gc.collect()

    write_json(folder / "summary.json", summary)

    return summary

def publish_build(root, build):

    """Make available to other notebooks"""

    build = Path(build)
    summary = []

    for h in HORIZONS:
        folder = build / f"h{h}"
        summary.extend(json.loads((folder / "summary.json").read_text()))
        for name in LEARNERS:
            for split in SPLITS:
                path = folder / name / f"X_{split}.npy"
                if not path.exists():
                    raise FileNotFoundError(path)

    if not (build / "price_history.pkl").exists():
        raise FileNotFoundError(build / "price_history.pkl")

    write_json(build / "manifest.json", {"build_id": build.name, "splits": summary})
    pointer = Path(root) / "handoff" / "ml_pipeline" / "current.json"
    write_json(pointer, {"build_id": build.name})

    return pd.DataFrame(summary)

def read_matrix(build, h, name, split):

    path = Path(build) / f"h{h}" / name / f"X_{split}.npy"

    return np.load(path, mmap_mode="r")

def read_y(build, h, split, name = None):
    folder = Path(build) / f"h{h}"
    labels = np.load(folder / f"y_{split}.npy")

    if split == "train" and name is not None:
        positions = np.load(folder / name / "train_positions.npy")
        labels = labels[positions]

    return labels

# model training functions
# fit from saved feature matrices

def run_dir(build, name, h, excluded_group = None):
    suffix = excluded_group or "full"
    return Path(build) / "runs" / f"{name}_h{h}_{suffix}"

def group_indices(names, group):

    """Find transformed columns of a feature group for ablation"""

    raw_columns = GROUPS[group]
    indices = []

    for i, name in enumerate(names):
        kind, raw_name = name.split("__", 1)
        raw_name = raw_name.removeprefix("missingindicator_")

        for column in raw_columns:
            exact_match = raw_name == column
            one_hot_match = kind == "categorical" and raw_name.startswith(column + "_")

            if exact_match or one_hot_match:
                indices.append(i)
                break

    return indices

def _make_model(name, jobs, trees, rf_trees):

    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=trees,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="aucpr",
            early_stopping_rounds=50,
            n_jobs=jobs,
            random_state=SEED,
        )

    if name == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(max_iter=500, random_state=SEED)

    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=rf_trees,
            max_depth=15,
            min_samples_leaf=50,
            n_jobs=jobs,
            random_state=SEED,
            verbose=1,
        )

    raise ValueError(f"Unknown model: {name}")

def _fit_model(build, name, h, validation_labels, jobs, trees, rf_trees, excluded_group):

    columns_file = Path(build) / f"h{h}" / name / "columns.json"
    feature_names = json.loads(columns_file.read_text())
    selected_columns = list(range(len(feature_names)))

    if excluded_group is not None:
        removed = set(group_indices(feature_names, excluded_group))
        if not removed:
            raise ValueError(f"No features for {excluded_group}")
        selected_columns = [i for i in selected_columns if i not in removed]

    def load_features(split):
        matrix = read_matrix(build, h, name, split)
        if excluded_group is not None:
            matrix = np.ascontiguousarray(matrix[:, selected_columns])
        return matrix

    X_train = load_features("train")
    y_train = read_y(build, h, "train", name)
    X_val = load_features("validation")
    selected_names = [feature_names[i] for i in selected_columns]

    model = _make_model(name, jobs, trees, rf_trees)
    print(f"Training {name} h={h}: {X_train.shape}", flush=True)
    fit_info = {"training_rows": len(y_train), "features": selected_names}

    if name == "xgboost":
        model.fit(X_train, y_train, eval_set=[(X_val, validation_labels)], verbose=25)
        fit_info["best_iteration"] = int(model.best_iteration)

        # Gain includes all fitted trees
        gain = model.get_booster().get_score(importance_type="gain")
        fit_info["gain"] = {
            selected_names[int(column[1:])]: float(value)
            for column, value in gain.items()
        }
    else:
        model.fit(X_train, y_train)
        if name == "logistic_regression":
            fit_info["iterations"] = model.n_iter_.tolist()

    del X_train, y_train
    validation_scores = model.predict_proba(X_val)[:, 1]
    del X_val

    test_scores = model.predict_proba(load_features("test"))[:, 1]

    return model, selected_columns, fit_info, validation_scores, test_scores

def train_saved(build, name, h, jobs=10, trees=1000, rf_trees=200, excluded_group=None, force=False):

    """Run a single model/horizon experiment or reuse its saved results"""

    build = Path(build)
    folder = run_dir(build, name, h, excluded_group)
    folder.mkdir(parents=True, exist_ok=True)
    settings = {
        "jobs": jobs,
        "trees": trees if name == "xgboost" else None,
        "rf_trees": rf_trees if name == "random_forest" else None,
    }

    metrics_file = folder / "metrics.json"

    if metrics_file.exists() and not force:
        previous = json.loads(metrics_file.read_text())

        if previous["settings"] != settings:
            raise ValueError("Settings changed: pass force=True to replace this run.")
        
        print("Reusing completed run:", folder.name)

        return previous

    # metrics file also marks run as complete, so remove before refitting
    if metrics_file.exists():
        metrics_file.unlink()

    start_time = time.perf_counter()
    y_val = read_y(build, h, "validation")
    y_test = read_y(build, h, "test")

    if name in BASELINES:
        if excluded_group is not None:
            raise ValueError("No ablation for baselines")
        
        model, selected_columns, fit_info = None, None, {}
        validation_scores = np.load(build / f"h{h}" / f"{name}_validation.npy")
        test_scores = np.load(build / f"h{h}" / f"{name}_test.npy")
    else:
        model, selected_columns, fit_info, validation_scores, test_scores = _fit_model(
            build, name, h, y_val, jobs, trees, rf_trees, excluded_group
        )

    results, calibrator = evaluate(y_val, validation_scores, y_test, test_scores)

    for split, scores in [("validation", validation_scores), ("test", test_scores)]:
        np.savez_compressed(
            folder / f"{split}.npz",
            raw=scores,
            calibrated=calibrator.predict(scores),
        )

    model_bundle = {
        "estimator": model,
        "calibrator": calibrator,
        "selected_columns": selected_columns,
        "model": name,
        "horizon": h,
        "build_id": build.name,
    }
    joblib.dump(model_bundle, folder / "model.joblib")

    report = {
        "model": name,
        "horizon": h,
        "excluded_group": excluded_group,
        "build_id": build.name,
        "settings": settings,
        "fit": fit_info,
        "metrics": results,
        "elapsed_seconds": time.perf_counter() - start_time,
    }
    write_json(metrics_file, report)
    gc.collect()

    return report

# model evaluation functions

def results_table(build, full_only=True):

    records = []

    for path in sorted((Path(build) / "runs").glob("*/metrics.json")):
        run = json.loads(path.read_text())

        if full_only and run["excluded_group"] is not None:
            continue

        for score_type, splits in run["metrics"].items():
            for split, metrics in splits.items():
                records.append({
                    "model": run["model"],
                    "horizon": run["horizon"],
                    "excluded_group": run["excluded_group"],
                    "score": score_type,
                    "split": split,
                    **metrics,
                })
    return pd.DataFrame(records)

def scores_for(build, name, h, split="test", kind="raw", excluded_group=None):
    folder = run_dir(build, name, h, excluded_group)
    if not (folder / "metrics.json").exists():
        raise FileNotFoundError(f"Incomplete run: {folder}")
    with np.load(folder / f"{split}.npz") as saved_scores:
        return saved_scores[kind]

def pick_models(build, h):

    table = results_table(build)
    if table.empty:
        raise ValueError(f"No completed models at h={h}")
    
    rows = table.query('horizon == @h and split == "validation" and score == "raw"')

    if rows.empty:
        raise ValueError(f"No completed models at h={h}")
    
    return rows.sort_values(
        ["average_precision", "model"], ascending=[False, True]
    ).reset_index(drop=True)

# prediction functions

def _prediction_rows(build, horizon, name, version):

    metadata = pd.read_pickle(build / f"h{horizon}" / "metadata_test.pkl")
    labels = read_y(build, horizon, "test")
    probabilities = scores_for(build, name, horizon, kind="calibrated")

    if not len(metadata) == len(labels) == len(probabilities):
        raise ValueError("Prediction, label and metadata counts differ")
    
    if metadata[KEYS].duplicated().any() or metadata[KEYS].isna().any().any():
        raise ValueError("Duplicate or missing observation keys")
    
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Invalid drop probabilities")
    
    if not (metadata.week_start.dt.year == 2016).all():
        raise ValueError("Expected 2016 test observations only")
    
    if not set(np.unique(labels)) <= {0, 1}:
        raise ValueError("Expected binary labels")

    predictions = metadata[KEYS].copy()
    predictions["week_start"] = predictions.week_start.dt.strftime("%Y-%m-%d")
    predictions["horizon_weeks"] = horizon
    predictions["discount_threshold"] = round(100 * THRESHOLD)
    predictions["drop_probability"] = probabilities
    predictions["actual_drop"] = np.where(labels == 1, "true", "false")
    predictions["model_name"] = name
    predictions["model_version"] = version

    summary = {
        "horizon": horizon,
        "model": name,
        "rows": len(predictions),
        "positive_rate": float(labels.mean())
    }

    return predictions, summary

def export_predictions(root, build, selection, version=""):

    """Export labelled test predictions"""

    build = Path(build)
    path = Path(root) / "handoff" / "predictions.csv"
    temporary_file = path.with_suffix(".csv.tmp")

    columns = KEYS + [
        "horizon_weeks", "discount_threshold", "drop_probability",
        "actual_drop", "model_name", "model_version",
    ]
    summaries = []
    seen = set()
    count = 0

    for horizon, names in selection.items():

        for name in names:
            if (horizon, name) in seen:
                raise ValueError("Duplicate model/horizon")
            seen.add((horizon, name))

            predictions, summary = _prediction_rows(build, horizon, name, version)
            predictions[columns].to_csv(
                temporary_file,
                index=False,
                mode="a" if count else "w",
                header=(count == 0),
                float_format="%.6f",
            )
            count += len(predictions)
            summaries.append(summary)

    if not count:
        raise ValueError("No rows selected")

    temporary_file.replace(path)

    return path, pd.DataFrame(summaries)
