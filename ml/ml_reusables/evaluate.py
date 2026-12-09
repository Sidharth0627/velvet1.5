import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             precision_recall_curve, precision_score, recall_score, f1_score)

def best_cutoff(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f = 2*precision[:-1]*recall[:-1] / np.maximum(precision[:-1]+recall[:-1], 1e-15)

    return float(thresholds[np.argmax(f)])

def metrics(y, p, cutoff):
    pred = p >= cutoff

    return dict(n=len(y), positives=int(y.sum()), base_rate=float(y.mean()),
                average_precision=float(average_precision_score(y,p)),
                roc_auc=float(roc_auc_score(y,p)), brier=float(brier_score_loss(y,p)),
                precision=float(precision_score(y,pred,zero_division=0)),
                recall=float(recall_score(y,pred,zero_division=0)),
                f1=float(f1_score(y,pred,zero_division=0)), cutoff=cutoff)

def evaluate(y_val, p_val, y_test, p_test):
    calibrator = IsotonicRegression(out_of_bounds='clip').fit(p_val,y_val)
    result = {}

    for name, v, t in [('raw',p_val,p_test),('calibrated',calibrator.predict(p_val),calibrator.predict(p_test))]:
        cutoff = best_cutoff(y_val,v)
        result[name] = {'validation':metrics(y_val,v,cutoff),'test':metrics(y_test,t,cutoff)}
        
    return result, calibrator
