import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score

def bootstrap_metric(y_true,y_pred,y_prob,metric_fn,n_bootstrap=500,seed=42):
    rng=np.random.default_rng(seed); y_true=np.asarray(y_true); y_pred=np.asarray(y_pred); y_prob=np.asarray(y_prob); n=len(y_true); vals=[]
    for _ in range(n_bootstrap):
        idx=rng.integers(0,n,n)
        try: vals.append(metric_fn(y_true[idx],y_pred[idx],y_prob[idx]))
        except Exception: pass
    return (np.percentile(vals,2.5),np.percentile(vals,97.5)) if vals else (np.nan,np.nan)

def create_bootstrap_table(results,y_true,n_bootstrap=500,seed=42):
    fns={"Accuracy":lambda y,p,r:accuracy_score(y,p),"Precision":lambda y,p,r:precision_score(y,p,zero_division=0),"Recall":lambda y,p,r:recall_score(y,p,zero_division=0),"F1":lambda y,p,r:f1_score(y,p,zero_division=0),"ROC_AUC":lambda y,p,r:roc_auc_score(y,r),"PR_AUC":lambda y,p,r:average_precision_score(y,r)}; rows=[]
    for name,v in results.items():
        for metric,fn in fns.items():
            lo,hi=bootstrap_metric(y_true,v["prediction"],v["probability"],fn,n_bootstrap,seed); rows.append({"Model":name,"Metric":metric,"Bootstrap_95CI_Lower":lo,"Bootstrap_95CI_Upper":hi})
    return pd.DataFrame(rows)
