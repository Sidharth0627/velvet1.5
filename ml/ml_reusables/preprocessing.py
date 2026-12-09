import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import FEATURES, CATEGORICAL, GROUPS

LR_FEATURES = ['ratio_max52', 'ratio_avg13', 'ratio_avg4', 'volatility_13',
               'drops_last_52', 'weeks_since_last_drop', 'price_change_pct',
               'cross_store_difference_pct'] + GROUPS['demand'] + GROUPS['calendar'] + CATEGORICAL


def feature_columns(model, excluded_group=None):
    if model not in ('logistic_regression', 'random_forest', 'xgboost'):
        raise ValueError(f'Unknown model: {model}')
    
    cols = LR_FEATURES if model == 'logistic_regression' else FEATURES
    excluded = set(GROUPS[excluded_group]) if excluded_group else set()

    return [c for c in cols if c not in excluded]


def make_preprocessor(model, excluded_group=None):

    cols = feature_columns(model, excluded_group)
    cats = [c for c in cols if c in CATEGORICAL]
    numeric = [c for c in cols if c not in cats and c != 'weeks_since_last_drop']
    transformers = []

    if model == 'xgboost':
        if numeric: 
            transformers.append(('numeric', 'passthrough', numeric))
        if 'weeks_since_last_drop' in cols:
            transformers.append(('drop_age', 'passthrough', ['weeks_since_last_drop']))
    else:
        steps = [('impute', SimpleImputer(strategy='median', keep_empty_features=True))]

        if model == 'logistic_regression': 
            steps.append(('scale', StandardScaler()))
        if numeric:
            transformers.append(('numeric', Pipeline(steps), numeric))
            transformers.append(('missing', MissingIndicator(features='all'), numeric))
        if 'weeks_since_last_drop' in cols:
            age = [('impute', SimpleImputer(strategy='constant', fill_value=104))]

            if model == 'logistic_regression': 
                age.append(('scale', StandardScaler()))

            transformers.append(('drop_age', Pipeline(age), ['weeks_since_last_drop']))
            transformers.append(('no_drop_yet', MissingIndicator(features='all'), ['weeks_since_last_drop']))
    if cats:
        transformers.append(('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32), cats))

    return ColumnTransformer(transformers, remainder='drop', sparse_threshold=0)


def model_frame(df, model, excluded_group=None):

    """Select only allowed features and preserve original dataframe and nulls"""

    cols = feature_columns(model, excluded_group)
    out = df.loc[:, cols].copy()

    for c in cols:
        if c not in CATEGORICAL:
            out[c] = out[c].astype('float32').replace([np.inf, -np.inf], np.nan)

    if model != 'xgboost' and 'weeks_since_last_drop' in out:
        out['weeks_since_last_drop'] = out['weeks_since_last_drop'].clip(upper=104)
        
    return out


def transform(preprocessor, frame):
    return np.asarray(preprocessor.transform(frame), dtype=np.float32)
