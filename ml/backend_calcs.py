
# Dashboard interface for the historical M5 dataset price forecasts

# The dashboard supplies a psycopg connection
# No training, credentials, or notebook artifacts are needed at dashboard runtime
# the existing XGBoost predictions must be imported into PostgreSQL to enable boosted mode

import numpy as np
import pandas as pd
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from numbers import Integral


MAX_HORIZON = 12
ANCHOR_HORIZONS = (1, 2, 4)
MODEL_VERSION = "v1"
MODES = ("basic", "boosted")
HISTORY_WEEKS = 156
PEER_PRODUCTS = 20
MIN_PATHS = 20
KEYS = ["product_id", "seller_id", "week_start"]

FORECAST_WARNING = (
    "These are historical weekly-price estimates, not live retail prices or guarantees. "
    "Unseen discounts, promotions and other market changes may occur. "
    "The flexible-price forecast is exploratory and is not independently calibrated."
)


def _horizon(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("horizon_weeks must be a whole number of weeks")
    if not 1 <= value <= MAX_HORIZON:
        raise ValueError(f"horizon_weeks must be between 1 and {MAX_HORIZON}")
    return int(value)


def _date(value):
    result = pd.Timestamp(value)
    if pd.isna(result):
        raise ValueError("A valid observation date is required")
    return result.date()


def _number(value, name, minimum=0, maximum=None):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not np.isfinite(result) or result < minimum:
        raise ValueError(f"Invalid {name}: {value}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must not exceed {maximum}")
    return result


def _cents(value):
    return int((Decimal(str(value)) * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _weighted_quantile(values, weights, probability):
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    cumulative_weights = np.cumsum(weights[order])
    index = np.searchsorted(cumulative_weights, probability, side="left")
    index = min(index, len(sorted_values) - 1)
    return float(sorted_values[index])


def _probability(event, weights):
    return float(np.clip(weights[event].sum(), 0, 1))


def _historical_paths(history, product_id, seller_id, as_of, horizon_weeks):

    # Returns adjacent, completed relative price paths and their source groups

    as_of = pd.Timestamp(as_of)
    earliest = as_of - pd.Timedelta(weeks=HISTORY_WEEKS)
    history = history.copy()
    history["week_start"] = pd.to_datetime(history["week_start"])
    history = history.loc[
        (history["week_start"] <= as_of) & (history["week_start"] >= earliest)
    ].sort_values(KEYS)

    if history.duplicated(KEYS).any():
        raise ValueError("Duplicate weekly price observations")

    all_paths = []
    source_groups = []

    for (item, store), series in history.groupby(KEYS[:2], observed=True, sort=False):
        if len(series) <= horizon_weeks:
            continue

        prices = series["price"].to_numpy(dtype=float)
        dates = series["week_start"].to_numpy(dtype="datetime64[D]")
        price_windows = np.lib.stride_tricks.sliding_window_view(prices, horizon_weeks + 1)
        date_windows = np.lib.stride_tricks.sliding_window_view(dates, horizon_weeks + 1)

        valid_dates = (np.diff(date_windows, axis=1) == np.timedelta64(7, "D")).all(axis=1)
        valid_prices = (np.isfinite(price_windows) & (price_windows > 0)).all(axis=1)
        windows = price_windows[valid_dates & valid_prices]
        if not len(windows):
            continue

        relative_paths = windows[:, 1:] / windows[:, :1]
        all_paths.append(relative_paths)

        if item == product_id and store == seller_id:
            group = "same_store"
        elif item == product_id:
            group = "other_stores"
        else:
            group = "department_peers"
        source_groups.extend([group] * len(relative_paths))

    if not all_paths:
        raise ValueError("Not enough completed, adjacent historical price windows")

    return np.concatenate(all_paths), np.asarray(source_groups)


def _historical_weights(groups):

    # Gives the selected product/store the most weight
    # Pooling with related series gives some support to rare discounts and short price histories

    group_weights = {"same_store": 0.50, "other_stores": 0.30, "department_peers": 0.20}
    weights = np.zeros(len(groups), dtype=float)
    counts = {}

    for group, share in group_weights.items():
        selected = groups == group
        count = int(selected.sum())
        counts[group] = count

        if count:
            weights[selected] = share / count

    weights /= weights.sum()

    return weights, counts


def _boost_weights(paths, weights, current_cents, anchor_probability, anchor_horizon):

    anchor_minimum = paths[:, :anchor_horizon].min(axis=1)
    drop = anchor_minimum * 100 <= current_cents * 95
    historical_probability = _probability(drop, weights)

    if historical_probability == 0 or historical_probability == 1:
        return None, historical_probability

    adjusted_weights = weights.copy()
    adjusted_weights[drop] *= anchor_probability / historical_probability
    adjusted_weights[~drop] *= (1 - anchor_probability) / (1 - historical_probability)
    adjusted_weights /= adjusted_weights.sum()

    return adjusted_weights, historical_probability


def _price_statistics(paths, weights, current_cents, target_price, price_range):

    terminal_prices = paths[:, -1]
    minimum_prices = paths.min(axis=1)
    maximum_prices = paths.max(axis=1)
    returns = (terminal_prices / current_cents - 1) * 100
    mean_return = float(np.sum(returns * weights))
    volatility = float(np.sqrt(np.sum(weights * (returns - mean_return) ** 2)))

    movement = {
        "rise": _probability(terminal_prices > current_cents, weights),
        "drop": _probability(terminal_prices < current_cents, weights),
        "stay": _probability(terminal_prices == current_cents, weights)
    }

    result = {
        "direction_probabilities": movement,
        "most_likely_direction": max(movement, key=movement.get),
        "expected_change_pct": mean_return,
        "terminal_return_volatility_pct": volatility,
        "expected_end_price": float(np.sum(terminal_prices * weights) / 100),
        "end_price_range_80": [
            _weighted_quantile(terminal_prices, weights, 0.10) / 100,
            _weighted_quantile(terminal_prices, weights, 0.90) / 100
        ],
        "minimum_price_range_80": [
            _weighted_quantile(minimum_prices, weights, 0.10) / 100,
            _weighted_quantile(minimum_prices, weights, 0.90) / 100
        ],
        "probability_any_drop": _probability(minimum_prices < current_cents, weights),
        "probability_any_rise": _probability(maximum_prices > current_cents, weights),
        "probability_drop_at_least_5_pct": _probability(minimum_prices * 100 <= current_cents * 95, weights)
    }

    if target_price is not None:

        # Compare integer-cent observations to the unrounded target
        # A price of 9.51 does not satisfy an ideal price of 9.505

        target_cents = float(Decimal(str(target_price)) * 100)
        result["probability_at_or_below_target"] = _probability(minimum_prices <= target_cents, weights)
        result["probability_end_at_or_below_target"] = _probability(terminal_prices <= target_cents, weights)

    if price_range is not None:
        lower = float(Decimal(str(price_range[0])) * 100)
        upper = float(Decimal(str(price_range[1])) * 100)
        inside_range = (paths >= lower) & (paths <= upper)
        result["probability_in_range"] = _probability(inside_range.any(axis=1), weights)
        result["probability_end_in_range"] = _probability(inside_range[:, -1], weights)
        result["probability_drop_into_range"] = _probability(
            (inside_range & (paths < current_cents)).any(axis=1), weights
        )
    return result


def forecast_price_paths(history, product_id, seller_id, as_of, horizon_weeks=4,
                         drop_pct=None, ideal_price=None, price_range=None,
                         alert_probability=0.15, mode="boosted", anchor=None,
                         intent="buy"):
    
    """
    Compute a flexible forecast from weekly historical prices

    History contains product_id, seller_id, week_start and price
    Include other stores for the same product and optional same-department peers
    Anchor is an optional saved XGBoost score for this exact product/store/date
    All probabilities are fractions between 0 and 1, and drop_pct is a percent between 0 and 100
    """
    horizon_weeks = _horizon(horizon_weeks)
    as_of = _date(as_of)

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if intent not in ("buy", "sell"):
        raise ValueError("intent must be 'buy' or 'sell'")
    alert_probability = _number(alert_probability, "alert_probability", maximum=1)
    if drop_pct is not None and ideal_price is not None:
        raise ValueError("Choose either drop_pct or ideal_price, not both")
    
    if price_range is not None:
        if len(price_range) != 2:
            raise ValueError("price_range must contain a lower and upper price")
        
        lower = _number(price_range[0], "lower price")
        upper = _number(price_range[1], "upper price")

        if lower > upper:
            raise ValueError("The lower price must not exceed the upper price")
        price_range = (lower, upper)

    dates = pd.to_datetime(history["week_start"]).dt.date
    selected = history.loc[
        (history["product_id"] == product_id)
        & (history["seller_id"] == seller_id)
        & (dates == as_of)
    ]
    if len(selected) != 1:
        raise ValueError("Expected one current price for the selected product/store/date")
    current_price = _number(selected["price"].iloc[0], "current price", minimum=0.01)
    current_cents = _cents(current_price)
    current_price = current_cents / 100

    target_price = None

    if drop_pct is not None:
        drop_pct = _number(drop_pct, "drop_pct", maximum=100)
        # Round down to the highest cent price that actually meets the discount.
        target = Decimal(current_cents) * (1 - Decimal(str(drop_pct)) / 100)
        target_price = int(target) / 100
    elif ideal_price is not None:
        target_price = _number(ideal_price, "ideal_price")

    relative_paths, groups = _historical_paths(history, product_id, seller_id, as_of, horizon_weeks)

    if len(relative_paths) < MIN_PATHS:
        raise ValueError(f"Fewer than {MIN_PATHS} usable historical windows; no forecast")

    # Apply historical relative moves to the current price and round to cents

    paths = np.maximum(1, np.floor(relative_paths * current_cents + 0.5)).astype(np.int64)
    basic_weights, counts = _historical_weights(groups)
    basic = _price_statistics(paths, basic_weights, current_cents, target_price, price_range)
    weights = basic_weights
    mode_used = "basic"
    messages = [FORECAST_WARNING, "Historical windows overlap and are not independent samples"]
    anchor_info = None

    if counts["same_store"] < MIN_PATHS:
        messages.append("Limited history for this store. The forecast relies on pooled observations")

    if mode == "boosted":
        if anchor is None:
            messages.append("No matching saved XGBoost score. Using basic historical mode")
        else:
            anchor_horizon = _horizon(anchor["horizon_weeks"])
            if anchor_horizon not in ANCHOR_HORIZONS or anchor_horizon > horizon_weeks:
                raise ValueError("Invalid XGBoost anchor horizon")
            probability = _number(anchor["drop_probability"], "anchor probability", maximum=1)
            adjusted_weights, historical_probability = _boost_weights(
                paths, basic_weights, current_cents, probability, anchor_horizon
            )
            anchor_info = {
                "horizon_weeks": anchor_horizon,
                "drop_probability": probability,
                "historical_probability": historical_probability,
                "model_name": "xgboost",
                "model_version": anchor.get("model_version", MODEL_VERSION),
                "applied": adjusted_weights is not None
            }
            if adjusted_weights is None:
                messages.append("Historical paths lack both anchor outcome classes. Using basic mode. The saved XGBoost probability is reported separately")
            else:
                weights = adjusted_weights
                mode_used = "boosted"
                if anchor_horizon != horizon_weeks:
                    messages.append(f"XGBoost anchors only the first {anchor_horizon} weeks. The remaining weeks use historical paths")

    statistics = _price_statistics(paths, weights, current_cents, target_price, price_range)
    probability_key = "probability_at_or_below_target"
    if target_price is None and price_range is not None:
        probability_key = "probability_in_range"
    elif target_price is None:
        probability_key = "probability_any_drop" if intent == "buy" else "probability_any_rise"
    alert_score = statistics[probability_key]
    alert_triggered = alert_score >= alert_probability

    # This is a comparison between two model estimates and is not a confidence interval
    sensitivity_range = None
    if mode_used == "boosted":
        sensitivity_range = sorted([basic[probability_key], alert_score])
    if alert_score in (0, 1):
        messages.append("An empirical probability of 0 or 1 does not establish impossibility or certainty")

    target_met = target_price is not None and current_price <= target_price
    range_met = price_range is not None and price_range[0] <= current_price <= price_range[1]
    if intent == "sell":
        if target_price is not None or price_range is not None:
            messages.append("Price targets describe purchase-price opportunities. Sell suggestions use direction probabilities only")
        if statistics["direction_probabilities"]["drop"] >= alert_probability and statistics["expected_change_pct"] < 0:
            suggestion = "consider_selling"
        else:
            suggestion = "monitor"
    elif target_met or (target_price is None and range_met):
        suggestion = "consider_buying"
    elif alert_triggered:
        suggestion = "consider_waiting"
    else:
        suggestion = "monitor"

    result = {
        "product_id": str(product_id),
        "seller_id": str(seller_id),
        "week_start": as_of.isoformat(),
        "forecast_end": (as_of + pd.Timedelta(weeks=horizon_weeks)).isoformat(),
        "horizon_weeks": horizon_weeks,
        "current_price": current_price,
        "currency": "USD",
        "drop_pct": drop_pct,
        "target_price": target_price,
        "price_range": list(price_range) if price_range is not None else None,
        "target_already_met": bool(target_met),
        "range_already_met": bool(range_met),
        "requested_mode": mode,
        "mode_used": mode_used,
        "anchor": anchor_info,
        "saved_5_pct_probability": (
            anchor_info["drop_probability"]
            if anchor_info is not None and anchor_info["horizon_weeks"] == horizon_weeks
            else None
        ),
        "historical_windows": len(paths),
        "historical_window_counts": counts,
        "alert_event": probability_key,
        "alert_probability": alert_probability,
        "alert_score": alert_score,
        "alert_triggered": bool(alert_triggered),
        "model_sensitivity_range": sensitivity_range,
        "intent": intent,
        "suggestion": suggestion,
        "warnings": messages
    }
    result.update(statistics)
    return result


class VelvetEngine:
    """
    Read-only PostgreSQL interface
    The caller owns the connection
    """

    def __init__(self, connection, model_version=MODEL_VERSION):
        self.connection = connection
        self.model_version = model_version

    def _query(self, sql, parameters=()):
        with self.connection.cursor() as cursor:
            cursor.execute(sql, parameters)
            columns = [column[0] for column in cursor.description]
            return pd.DataFrame(cursor.fetchall(), columns=columns)

    def get_supported_options(self):
        return {
            "horizon_weeks": list(range(1, MAX_HORIZON + 1)),
            "drop_pct_range": [0, 100],
            "modes": list(MODES),
            "xgboost_anchor_horizons": list(ANCHOR_HORIZONS),
            "xgboost_anchor_discount_pct": 5,
            "model_version": self.model_version,
            "prediction_source": "M5 historical weekly prices",
            "probability_units": "fraction",
            "warning": FORECAST_WARNING
        }

    def get_products(self, search="", category=None, source="M5", limit=100):
        if source not in ("M5", "OLIST"):
            raise ValueError("Unknown source")
        limit = int(_number(limit, "limit", minimum=1, maximum=5000))
        sql = """
            SELECT product_id, original_id, category, department, source
            FROM product
            WHERE source = %s AND (LOWER(product_id) LIKE %s OR LOWER(original_id) LIKE %s)
        """
        pattern = f"%{search.lower()}%"
        parameters = [source, pattern, pattern]
        if category is not None:
            sql += " AND category = %s"
            parameters.append(category)
        sql += " ORDER BY product_id LIMIT %s"
        parameters.append(limit)
        return self._query(sql, parameters).to_dict("records")

    def get_product_details(self, product_id):
        rows = self._query("""
            SELECT product_id, original_id, category, department, source
            FROM product WHERE product_id = %s
        """, (product_id,))
        if rows.empty:
            raise ValueError(f"Unknown product: {product_id}")
        return rows.iloc[0].to_dict()

    def get_stores(self, product_id=None, source="M5"):
        sql = """
            SELECT seller_id, original_id, city, state, source
            FROM seller_or_store s WHERE s.source = %s
        """
        parameters = [source]
        if product_id is not None:
            sql += """ AND EXISTS (
                SELECT 1 FROM price_observation p
                WHERE p.seller_id = s.seller_id AND p.product_id = %s
            )"""
            parameters.append(product_id)
        sql += " ORDER BY seller_id"
        return self._query(sql, parameters).to_dict("records")

    def get_available_dates(self, product_id, seller_id):
        rows = self._query("""
            SELECT week_start FROM price_observation
            WHERE product_id = %s AND seller_id = %s ORDER BY week_start
        """, (product_id, seller_id))
        return [_date(value).isoformat() for value in rows["week_start"]]

    def get_prediction_dates(self, product_id, seller_id, horizon_weeks):
        horizon_weeks = _horizon(horizon_weeks)
        anchor_horizon = max(h for h in ANCHOR_HORIZONS if h <= horizon_weeks)
        rows = self._query("""
            SELECT week_start FROM predictions
            WHERE product_id = %s AND seller_id = %s AND horizon_weeks = %s
              AND discount_threshold = 5 AND model_name = 'xgboost' AND model_version = %s
            ORDER BY week_start
        """, (product_id, seller_id, anchor_horizon, self.model_version))
        return [_date(value).isoformat() for value in rows["week_start"]]

    def _default_date(self, product_id, seller_id, horizon_weeks, mode):
        if mode == "boosted":
            dates = self.get_prediction_dates(product_id, seller_id, horizon_weeks)
            if dates:
                return _date(dates[-1])
        dates = self.get_available_dates(product_id, seller_id)
        if not dates:
            raise ValueError("No price observations for the selected product/store")
        return _date(dates[-1])

    def get_price_history(self, product_id, seller_id, end_date=None, weeks=52):
        weeks = int(_number(weeks, "weeks", minimum=1, maximum=520))
        if end_date is None:
            end_date = self._default_date(product_id, seller_id, 1, "basic")
        end_date = _date(end_date)
        start_date = end_date - pd.Timedelta(weeks=weeks - 1)
        rows = self._query("""
            SELECT week_start, price, freight, total_price, currency FROM price_observation
            WHERE product_id = %s AND seller_id = %s AND week_start BETWEEN %s AND %s
            ORDER BY week_start
        """, (product_id, seller_id, start_date, end_date))
        records = []
        for row in rows.itertuples(index=False):
            records.append({
                "week_start": _date(row.week_start).isoformat(),
                "price": float(row.price),
                "freight": float(row.freight),
                "total_price": float(row.total_price),
                "currency": row.currency
            })
        return records

    def get_saved_prediction(self, product_id, seller_id, as_of, horizon_weeks,
                             reveal_actual=False):
        if horizon_weeks not in ANCHOR_HORIZONS:
            raise ValueError("Saved XGBoost predictions support 1, 2 and 4 weeks")
        rows = self._query("""
            SELECT drop_probability, actual_drop, model_version FROM predictions
            WHERE product_id = %s AND seller_id = %s AND week_start = %s
              AND horizon_weeks = %s AND discount_threshold = 5
              AND model_name = 'xgboost' AND model_version = %s
        """, (product_id, seller_id, _date(as_of), horizon_weeks, self.model_version))
        if rows.empty:
            return None
        if len(rows) != 1:
            raise ValueError("Duplicate saved prediction")
        row = rows.iloc[0]
        result = {
            "horizon_weeks": horizon_weeks,
            "discount_threshold_pct": 5,
            "drop_probability": float(row["drop_probability"]),
            "model_name": "xgboost",
            "model_version": row["model_version"]
        }
        if reveal_actual:
            result["actual_drop"] = None if pd.isna(row["actual_drop"]) else bool(row["actual_drop"])
        return result

    def _forecast_history(self, product, as_of):

        # Selects a bounded cohort from the same M5 department
        # Only prices at or before as_of are returned
        # No future labels are read

        product_ids = [product["product_id"]]
        if product["department"] is not None:
            peers = self._query("""
                SELECT product_id FROM product
                WHERE source = 'M5' AND department = %s AND product_id <> %s
                ORDER BY product_id LIMIT %s
            """, (product["department"], product["product_id"], PEER_PRODUCTS))
            product_ids.extend(peers["product_id"].tolist())

        placeholders = ", ".join(["%s"] * len(product_ids))
        start_date = as_of - pd.Timedelta(weeks=HISTORY_WEEKS)
        sql = f"""
            SELECT product_id, seller_id, week_start, price
            FROM price_observation
            WHERE product_id IN ({placeholders}) AND currency = 'USD'
              AND week_start BETWEEN %s AND %s
            ORDER BY product_id, seller_id, week_start
        """
        return self._query(sql, [*product_ids, start_date, as_of])

    def get_prediction(self, product_id, seller_id, horizon_weeks=4, as_of=None,
                       drop_pct=None, ideal_price=None, price_range=None,
                       alert_probability=0.15, mode="boosted", intent="buy"):
        
        horizon_weeks = _horizon(horizon_weeks)

        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        product = self.get_product_details(product_id)

        if product["source"] != "M5":
            raise ValueError("Price forecasting is supported for M5 only; Olist supports price comparisons")
        
        if as_of is None:
            as_of = self._default_date(product_id, seller_id, horizon_weeks, mode)

        as_of = _date(as_of)

        history = self._forecast_history(product, as_of)
        anchor = None

        if mode == "boosted":

            # Prefer the longest available saved horizon within the requested window

            for anchor_horizon in reversed(ANCHOR_HORIZONS):
                if anchor_horizon > horizon_weeks:
                    continue
                anchor = self.get_saved_prediction(product_id, seller_id, as_of, anchor_horizon)
                if anchor is not None:
                    break

        result = forecast_price_paths(
            history, product_id, seller_id, as_of, horizon_weeks,
            drop_pct=drop_pct, ideal_price=ideal_price, price_range=price_range,
            alert_probability=alert_probability, mode=mode, anchor=anchor, intent=intent
        )
        result["product"] = product

        return result

    def get_predictions(self, watchlist, **defaults):

        """
        Return results for request dictionaries
        Per-item settings override defaults
        """

        results = []

        for request in watchlist:
            settings = defaults.copy()
            settings.update(request)
            try:
                results.append(self.get_prediction(**settings))
            except ValueError as error:
                results.append({"request": request, "error": str(error)})

        return results

    def get_discount_alerts(self, watchlist, **defaults):
        forecasts = self.get_predictions(watchlist, **defaults)
        alerts = [forecast for forecast in forecasts if forecast.get("alert_triggered")]

        return sorted(alerts, key=lambda forecast: forecast["alert_score"], reverse=True)

    def compare_stores(self, product_id, as_of=None, horizon_weeks=None):

        product = self.get_product_details(product_id)
        if as_of is None:
            dates = self._query("""
                SELECT MAX(week_start) AS week_start FROM price_observation WHERE product_id = %s
            """, (product_id,))
            as_of = dates.iloc[0]["week_start"]

        as_of = _date(as_of)
        rows = self._query("""
            SELECT p.seller_id, s.state, s.city, p.price, p.freight, p.total_price, p.currency
            FROM price_observation p JOIN seller_or_store s ON s.seller_id = p.seller_id
            WHERE p.product_id = %s AND p.week_start = %s ORDER BY p.total_price, p.seller_id
        """, (product_id, as_of))

        if rows.empty:
            return {"product": product, "week_start": as_of.isoformat(), "stores": [], "price_gap": None}
        
        for column in ["price", "freight", "total_price"]:
            rows[column] = rows[column].astype(float)

        if rows["currency"].nunique() != 1:
            raise ValueError("Cannot compare prices in different currencies")
        
        lowest = float(rows["total_price"].min())
        highest = float(rows["total_price"].max())
        rows["difference_from_cheapest"] = (rows["total_price"] - lowest).round(2)
        stores = rows.to_dict("records")

        if horizon_weeks is not None and horizon_weeks in ANCHOR_HORIZONS and product["source"] == "M5":
            for store in stores:
                saved = self.get_saved_prediction(product_id, store["seller_id"], as_of, horizon_weeks)
                store["saved_5_pct_probability"] = saved["drop_probability"] if saved is not None else None
        return {
            "product": product,
            "week_start": as_of.isoformat(),
            "stores": stores,
            "price_gap": round(highest - lowest, 2),
            "currency": rows.iloc[0]["currency"]
        }

    def get_opportunities(self, as_of, horizon_weeks=4, category=None, seller_id=None, limit=20):

        """ Fast catalog leaderboard for the existing 5% XGBoost model only """

        if horizon_weeks not in ANCHOR_HORIZONS:
            raise ValueError("Catalog leaderboard supports the saved 1, 2 and 4-week models")
        limit = int(_number(limit, "limit", minimum=1, maximum=1000))

        sql = """
            SELECT p.product_id, p.seller_id, p.drop_probability, o.price, r.category
            FROM predictions p JOIN price_observation o
              ON (p.product_id, p.seller_id, p.week_start) = (o.product_id, o.seller_id, o.week_start)
            JOIN product r ON r.product_id = p.product_id
            WHERE p.week_start = %s AND p.horizon_weeks = %s AND p.discount_threshold = 5
              AND p.model_name = 'xgboost' AND p.model_version = %s
        """
        parameters = [_date(as_of), horizon_weeks, self.model_version]

        if category is not None:
            sql += " AND r.category = %s"
            parameters.append(category)

        if seller_id is not None:
            sql += " AND p.seller_id = %s"
            parameters.append(seller_id)
        sql += " ORDER BY p.drop_probability DESC, p.product_id, p.seller_id LIMIT %s"
        parameters.append(limit)
        rows = self._query(sql, parameters)
        rows["price"] = rows["price"].astype(float)

        return rows.to_dict("records")

    def get_arbitrage_opportunities(self, as_of, source="M5", minimum_gap=0, limit=20):

        """ Rank same-product, same-week price gaps including freight """

        if source not in ("M5", "OLIST"):
            raise ValueError("Unknown source")
        
        minimum_gap = _number(minimum_gap, "minimum_gap")
        limit = int(_number(limit, "limit", minimum=1, maximum=1000))

        rows = self._query("""
            SELECT o.product_id, o.currency, MIN(o.total_price) AS lowest_price,
                   MAX(o.total_price) AS highest_price,
                   MAX(o.total_price) - MIN(o.total_price) AS price_gap,
                   COUNT(*) AS sellers
            FROM price_observation o JOIN product p ON p.product_id = o.product_id
            WHERE o.week_start = %s AND p.source = %s
            GROUP BY o.product_id, o.currency
            HAVING COUNT(*) >= 2 AND MAX(o.total_price) - MIN(o.total_price) >= %s
            ORDER BY price_gap DESC, o.product_id LIMIT %s
        """, (_date(as_of), source, minimum_gap, limit))

        for column in ["lowest_price", "highest_price", "price_gap"]:
            rows[column] = rows[column].astype(float)

        return rows.to_dict("records")

    def get_dashboard_data(self, product_id, seller_id, history_weeks=26, **settings):

        forecast = self.get_prediction(product_id, seller_id, **settings)
        as_of = forecast["week_start"]

        return {
            "forecast": forecast,
            "price_history": self.get_price_history(product_id, seller_id, as_of, history_weeks),
            "store_comparison": self.compare_stores(product_id, as_of, forecast["horizon_weeks"])
        }

    def reveal_outcome(self, product_id, seller_id, as_of, horizon_weeks,
                       target_price=None, price_range=None):
        
        """Historical replay only, never called by get_prediction"""

        horizon_weeks = _horizon(horizon_weeks)
        as_of = _date(as_of)
        end_date = as_of + pd.Timedelta(weeks=horizon_weeks)
        history = self.get_price_history(product_id, seller_id, end_date, horizon_weeks + 1)
        expected = [(as_of + pd.Timedelta(weeks=week)).isoformat() for week in range(horizon_weeks + 1)]

        if [row["week_start"] for row in history] != expected:
            return {"available": False, "reason": "Complete future window is not observed"}
        
        current_price = history[0]["price"]
        prices = [row["price"] for row in history[1:]]
        result = {"available": True, "future_prices": history[1:], "minimum_price": min(prices), "end_price": prices[-1]}
        result["actual_drop_5_pct"] = _cents(min(prices)) * 100 <= _cents(current_price) * 95

        if target_price is not None:
            result["target_reached"] = min(prices) <= _number(target_price, "target_price")

        if price_range is not None:
            lower, upper = price_range
            result["range_reached"] = any(lower <= price <= upper for price in prices)

        return result


if __name__ == "__main__":
    print("Import BackendCalcs in the dashboard and pass an existing PostgreSQL connection")
    print("For example: engine = BackendCalcs(connection)")
