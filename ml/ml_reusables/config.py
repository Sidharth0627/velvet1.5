from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HORIZONS = (1, 2, 4)
THRESHOLD = 0.05

KEYS = ['product_id', 'seller_id', 'week_start']
CATEGORICAL = ['category', 'department', 'state']
WEEK_START_MEANING = 'prediction_origin'

SEED = 42

GROUPS = {
    'price_history': ['price', 'previous_price', 'price_change_pct', 'price_drop'] + [f'{p}_{w}' for p in ('rolling_avg','max_price') for w in (4,8,13,52)] + ['ratio_max52','ratio_avg13','ratio_avg4'],
    'volatility': [f'volatility_{w}' for w in (4,8,13,52)],
    'drop_history': ['drops_last_52','weeks_since_last_drop'],
    'calendar': ['month','week_number','event_days','snap_days'],
    'cross_store': ['cross_store_avg','cross_store_price_difference','cross_store_difference_pct'],
    'demand': ['previous_week_sales','rolling_sales_4','rolling_sales_13'],
    'product_location': CATEGORICAL,
}
FEATURES = [c for cols in GROUPS.values() for c in cols]
