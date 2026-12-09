from pathlib import Path
import numpy as np
import pandas as pd
import argparse
import gc
import json
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from .config import ROOT, HORIZONS, KEYS, SEED, THRESHOLD, GROUPS
from .data import load_data, add_labels, prepare_features, split_masks
from .baselines import baseline_scores
from .preprocessing import make_preprocessor, model_frame, transform
from .evaluate import evaluate

BASELINES = ('seasonal_naive','drop_rate_baseline')
MODELS = BASELINES + ('xgboost','logistic_regression','random_forest')

def fit_model(df, masks, h, name, args):

    ys = {s:df.loc[m,f'y_h{h}'].to_numpy(dtype=np.int8) for s,m in masks.items()}
    if name in BASELINES:
        scores = baseline_scores(df,h)[name]
        return ys, scores[masks['validation'].to_numpy()], scores[masks['test'].to_numpy()], None
    
    train_idx = np.flatnonzero(masks['train'].to_numpy())
    if name == 'random_forest':
        rng = np.random.default_rng(SEED)
        train_idx = np.sort(rng.choice(train_idx, max(1,int(len(train_idx)*args.rf_fraction)), replace=False))

    train = model_frame(df.iloc[train_idx],name,args.exclude_group)
    prep = make_preprocessor(name,args.exclude_group)
    prep.fit(train)
    x_train = transform(prep,train)
    del train
    y_train = df.iloc[train_idx][f'y_h{h}'].to_numpy(dtype=np.int8)
    x_val = transform(prep,model_frame(df.loc[masks['validation']],name,args.exclude_group))
    print(f'  fitting {name} on {len(y_train):,} rows, {x_train.shape[1]} columns',flush=True)

    if name == 'xgboost':
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=args.trees, max_depth=6, learning_rate=.05,
                              subsample=.8,colsample_bytree=.8,tree_method='hist',
                              eval_metric='aucpr',early_stopping_rounds=50,n_jobs=args.jobs,random_state=SEED)
        model.fit(x_train,y_train,eval_set=[(x_val,ys['validation'])],verbose=25)
    elif name == 'random_forest':
        model = RandomForestClassifier(n_estimators=args.rf_trees,max_depth=15,min_samples_leaf=50,
                                       n_jobs=args.jobs,random_state=SEED,verbose=1)
        model.fit(x_train,y_train)
    else:
        model = LogisticRegression(max_iter=500,random_state=SEED)
        model.fit(x_train,y_train)
    del x_train
    v = model.predict_proba(x_val)[:,1]
    del x_val
    t = model.predict_proba(transform(prep,model_frame(df.loc[masks['test']],name,args.exclude_group)))[:,1]
    info = {'training_rows':len(y_train),'features':list(prep.get_feature_names_out())}

    if name == 'xgboost':
        info['best_iteration'] = int(model.best_iteration)
        info['gain'] = {str(k):float(v) for k,v in model.get_booster().get_score(importance_type='gain').items()}
    if args.save_models:
        import joblib
        dest = ROOT/'handoff/models'; dest.mkdir(parents=True,exist_ok=True)
        joblib.dump((prep,model),dest/f'{name}_h{h}_{args.exclude_group or "full"}.joblib')

    return ys,v,t,info

def run(args):
    df = prepare_features(add_labels(load_data(args.path)))
    tables = ROOT/'reports/tables'; tables.mkdir(parents=True,exist_ok=True)
    out = ROOT/'handoff/model_runs'; out.mkdir(parents=True,exist_ok=True)

    for h in args.horizons:
        masks = split_masks(df,h)

        for name in args.models:
            print(f'\n{name}, horizon={h}',flush=True)

            ys,v,t,info = fit_model(df,masks,h,name,args)
            result,cal = evaluate(ys['validation'],v,ys['test'],t)

            tag = f'{name}_h{h}_{args.exclude_group or "full"}'
            payload = {'model':name,'horizon':h,'excluded_group':args.exclude_group,'fit':info,'metrics':result}
            (tables/f'{tag}.json').write_text(json.dumps(payload,indent=2))

            # Save scores for later graphs, calibration, export
            for split,p in [('validation',v),('test',t)]:
                rows = df.loc[masks[split],KEYS].copy()
                rows['actual_drop'] = ys[split]
                rows['raw_probability'] = p
                rows['drop_probability'] = cal.predict(p)
                rows.to_csv(out/f'{tag}_{split}.csv.gz',index=False)

            for kind in result:
                for split,m in result[kind].items():
                    print(f'  {kind:10} {split:10} AP={m["average_precision"]:.6f} base={m["base_rate"]:.6f} F1={m["f1"]:.4f} Brier={m["brier"]:.6f}',flush=True)
            
            gc.collect()

def main():
    p = argparse.ArgumentParser()

    p.add_argument('--path'); p.add_argument('--horizons',nargs='+',type=int,choices=HORIZONS,default=[4])
    p.add_argument('--models',nargs='+',choices=MODELS,default=list(BASELINES)+['xgboost'])
    p.add_argument('--jobs',type=int,default=10); p.add_argument('--trees',type=int,default=1000)
    p.add_argument('--rf-trees',type=int,default=200); p.add_argument('--rf-fraction',type=float,default=.2)
    p.add_argument('--exclude-group',choices=list(GROUPS)); p.add_argument('--save-models',action='store_true')

    args = p.parse_args()

    if not 0 < args.rf_fraction <= 1:
        p.error('--rf-fraction must be in (0,1]')

    run(args)

if __name__ == '__main__':
    main()
