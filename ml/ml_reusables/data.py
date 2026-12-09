import numpy as np
import pandas as pd
import argparse
from .config import ROOT, KEYS, CATEGORICAL, FEATURES, HORIZONS, THRESHOLD

def load_data(path = None):

    candidates = [ROOT/'handoff/ml_features.csv.gz', ROOT/'notebooks/data/ml_features.csv']
    path = path or next((p for p in candidates if p.exists()), None)

    if path is None:
        raise FileNotFoundError('Provide --path to ml_features.csv or .csv.gz')
    
    derived = {'ratio_max52','ratio_avg13','ratio_avg4'}
    columns = KEYS + [c for c in FEATURES if c not in derived]

    types = {c: 'float32' for c in columns if c not in KEYS+CATEGORICAL and c != 'price'}
    types.update({c:'category' for c in KEYS[:2]+CATEGORICAL})

    df = pd.read_csv(path, usecols=columns, dtype=types, parse_dates=['week_start'])
    df = df.sort_values(KEYS, ignore_index=True)

    if df[KEYS].isna().any().any() or df.duplicated(KEYS).any():
        raise ValueError('Missing or duplicate observation keys')
    
    if not np.isfinite(df.price).all() or (df.price <= 0).any():
        raise ValueError('Invalid prices')
    
    return df

def add_labels(df):

    cents = (df.price * 100).round().astype('int64')
    group = cents.groupby([df.product_id, df.seller_id], observed=True, sort=False)
    dates = df.groupby(KEYS[:2], observed=True, sort=False).week_start
    low = np.full(len(df), np.inf)
    valid = np.ones(len(df), dtype=bool)

    for h in range(1, max(HORIZONS)+1):
        future = group.shift(-h).to_numpy()
        valid &= (dates.shift(-h) == df.week_start + pd.Timedelta(weeks=h)).to_numpy()
        low = np.minimum(low, future)

        if h in HORIZONS:
            y = pd.array(low * 100 <= cents.to_numpy() * round(100*(1-THRESHOLD)), dtype='Int8')
            y[~valid] = pd.NA
            df[f'y_h{h}'] = y

    return df

def prepare_features(df):

    for name, denom in [('ratio_max52','max_price_52'),('ratio_avg13','rolling_avg_13'),('ratio_avg4','rolling_avg_4')]:
        df[name] = (df.price / df[denom].where(df[denom]>0)).astype('float32')

    for c in [c for c in FEATURES if c.startswith('volatility_')] + ['cross_store_difference_pct']:
        df[c] = df[c].mask(df[c].abs()<1e-9, 0)

    return df

def split_masks(df, h):

    date = df.week_start
    end = date + pd.Timedelta(weeks=h)
    valid = df[f'y_h{h}'].notna()

    return {
        'train': valid & (date < '2015-01-01') & (end < '2015-01-01'),
        'validation': valid & (date >= '2015-01-01') & (end < '2016-01-01'),
        'test': valid & (date >= '2016-01-01') & (date < '2017-01-01'),
    }

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--path')
    args = parser.parse_args()
    df = prepare_features(add_labels(load_data(args.path)))

    print('Rows:', len(df))

    for h in HORIZONS:
        print(f'\nHorizon {h}: labelled={df[f"y_h{h}"].count():,}')
        
        for name, mask in split_masks(df,h).items():
            y = df.loc[mask, f'y_h{h}']
            print(f'{name:12} n={len(y):,} positives={y.sum():,} rate={y.mean():.4%}')

if __name__ == '__main__':
    main()
