import numpy as np
import pandas as pd
from .config import KEYS
from .data import split_masks

def baseline_scores(df, h):

    label = f'y_h{h}'
    train = split_masks(df,h)['train']
    base = float(df.loc[train,label].mean())

    # Date-key join: exactly 52 weeks earlier

    historical = df[KEYS+[label]].copy()
    historical['week_start'] += pd.Timedelta(weeks=52)
    seasonal = df[KEYS].merge(historical, on=KEYS, how='left', validate='one_to_one')[label]
    
    return {'seasonal_naive': seasonal.astype('Float32').fillna(base).to_numpy(dtype='float32'),
            'drop_rate_baseline': (df.drops_last_52/52).clip(0,1).fillna(base).to_numpy(dtype='float32')}
