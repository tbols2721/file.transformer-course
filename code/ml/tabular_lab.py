"""Frozen development protocol; paired test CIs describe fixed fitted models."""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]


def candidates():
    linear=make_pipeline(StandardScaler(), LogisticRegression(C=1.,max_iter=2000,random_state=0))
    tree=DecisionTreeClassifier(max_depth=3,min_samples_leaf=5,random_state=0)
    forest=RandomForestClassifier(n_estimators=100,min_samples_leaf=2,random_state=0,n_jobs=1)
    boost=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,l2_regularization=1.,early_stopping=False,random_state=0)
    stack=StackingClassifier(estimators=[('linear',clone(linear)),('boost',clone(boost))],
        final_estimator=LogisticRegression(C=1.,max_iter=2000),
        cv=StratifiedKFold(3,shuffle=True,random_state=1),n_jobs=1)
    return dict(linear=linear,tree=tree,forest=forest,boosting=boost,stacking=stack)


def bootstrap(y, probabilities, repeats=1000):
    """Same stratified resamples for all candidates; pointwise conditional CIs."""
    rng=np.random.default_rng(0); groups=[np.flatnonzero(y==c) for c in [0,1]]
    samples={name:[] for name in probabilities}
    for _ in range(repeats):
        idx=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        for name,p in probabilities.items():
            samples[name].append(roc_auc_score(y[idx],p[idx]))
    return {k:np.array(v) for k,v in samples.items()}


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    data=load_breast_cancer(); X=data.data; y=1-data.target  # positive = malignant
    dev,test=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=0)
    cv=StratifiedKFold(5,shuffle=True,random_state=0)
    models=candidates(); rows=[]; fitted={}
    for name,m in models.items():
        start=time.perf_counter()
        scores=cross_val_score(m,X[dev],y[dev],cv=cv,scoring='roc_auc',n_jobs=1)
        fitted[name]=clone(m).fit(X[dev],y[dev])
        rows.append({'model':name,'cv_auc_mean':float(scores.mean()),'cv_auc_folds':scores.tolist(),
                     'fit_and_cv_seconds':time.perf_counter()-start})
    winner=max(rows,key=lambda r:r['cv_auc_mean'])['model']
    protocol={'positive':'malignant','selection_metric':'development five-fold mean ROC AUC',
              'winner_before_test':winner,'dev_ids':dev.tolist(),'test_ids':test.tolist(),
              'configurations':{n:str(m) for n,m in models.items()},'sklearn':sklearn.__version__,
              'data_sha256':hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest(),
              'data_array_bytes':X.nbytes+y.nbytes,'source':data.DESCR}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    # Every candidate and the selection rule are fixed before the first test prediction.
    probs={n:m.predict_proba(X[test])[:,1] for n,m in fitted.items()}
    boots=bootstrap(y[test],probs)
    for row in rows:
        name=row['model']; p=probs[name]
        row.update(test_auc=float(roc_auc_score(y[test],p)),test_accuracy=float(accuracy_score(y[test],p>=.5)),
                   test_log_loss=float(log_loss(y[test],p)),auc_ci=np.quantile(boots[name],[.025,.975]).tolist(),
                   auc_difference_vs_linear=float(roc_auc_score(y[test],p)-roc_auc_score(y[test],probs['linear'])),
                   difference_ci=np.quantile(boots[name]-boots['linear'],[.025,.975]).tolist())
    np.savez_compressed(out/'predictions.npz',y=y[test],test_ids=test,**probs)
    result={'winner_before_test':winner,'n_dev':len(dev),'n_test':len(test),'rows':rows,
            'ci_scope':'1000 paired class-stratified test bootstraps; fixed fits, fixed class counts; pointwise, not simultaneous'}
    (out/'leaderboard.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['| Model | Dev CV AUC | Test AUC | 95% test bootstrap CI | Accuracy | Fit + CV seconds |',
           '|---|---:|---:|---|---:|---:|']
    for r in sorted(rows,key=lambda r:-r['cv_auc_mean']):
        lines.append(f"| {r['model']} | {r['cv_auc_mean']:.4f} | {r['test_auc']:.4f} | [{r['auc_ci'][0]:.4f}, {r['auc_ci'][1]:.4f}] | {r['test_accuracy']:.4f} | {r['fit_and_cv_seconds']:.3f} |")
    table='\n'.join(lines)+'\n'; (out/'leaderboard.md').write_text(table)
    print(table); print('Selected before test:',winner)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=ROOT/'work/day0/ml1/tabular')
    run(p.parse_args().out)
