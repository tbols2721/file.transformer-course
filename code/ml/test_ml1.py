"""CPU mathematical oracles, sklearn cross-checks, and chapter replay."""
import contextlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
import pytest
from numpy.testing import assert_allclose

pytest.importorskip("sklearn")  # scikit-learn is in requirements.txt; skip cleanly if absent
from sklearn.linear_model import Lasso, Ridge
import ml1
from tabular_lab import bootstrap, candidates

EXPECTED = {
'risk':[1,5/3], 'splits':[2*np.sqrt(6),6/np.sqrt(14)],
'least_squares':[7/6,.5,1/18], 'projection_qr':[7/6,.5,0,0],
'gradient_descent':[38/27,256/2187], 'ridge':[5/3,1/3,2/9],
'lasso':[2,0,0,2.58], 'bias_variance':[1,1,3],
'logistic':[np.log(2),0,-.5], 'glm':[1,1,-4,np.exp(.1),np.exp(.2)],
'knn':[1,0,1,np.sqrt(.1),.1**.05],
'naive_bayes':[2/3,1/3,1/3,2/3,2/3,1/3], 'impurity':[.5,1,.5],
'trees':[1.5,0,1,1,2], 'bagging':[1.75,2],
'adaboost':[np.log(3)/2,1/6,1/6,1/6,.5],
'boosting':[-2,0,2,1,2.5,2.5,8/3,7/6], 'svm':[2,1,1,2,2,.5],
'dual_kernels':[.5,0,.25,.75,5], 'gp':[.8,.8,1.05],
'kmeans':[0,0,1,1,1,9,8,4], 'em':[1/(1+np.exp(-2)),1/(1+np.exp(2)),1/(1+np.exp(2)),1/(1+np.exp(-2)),2/(1+np.exp(2)),2/(1+np.exp(-2))],
'pca':[2,0,4/3,0,0], 'manifold':[.8*np.log(1.6)+.2*np.log(.4),.5*np.log(.625)+.5*np.log(2.5)],
'features':[2*np.sqrt(6),0,0], 'cv':[.2,.19,.02/np.sqrt(3),.01/np.sqrt(3)],
'metrics':[2/3,2/3,2/3,.75,5/6], 'calibration':[.19,.25],
'imbalance':[2/13,.99,.1], 'interpretability':[3,4,8],
'classical_deep':[-.1,0,-.2,-.1,2,1], 'lab':[.75,.3006360524426366,.9544139373553638],
}


@pytest.mark.parametrize('name',ml1.EXAMPLES)
def test_every_item_numeric_oracle(name):
    output=ml1.run_item(name)
    values=[float(v) for v in re.findall(r'(?<![A-Za-z])[-+]?\d*\.?\d+(?:e[-+]?\d+)?',output)]
    assert_allclose(values,EXPECTED[name],atol=5.1e-7,rtol=1e-8)
    if name=='cv':
        assert '[False  True]' in output
    if name=='features':
        assert "['blue' 'red']" in output


def test_qr_geometry_and_sklearn_agree():
    rng=np.random.default_rng(3); X=np.c_[np.ones(30),rng.normal(size=(30,4))]; y=rng.normal(size=30)
    w=ml1.qr_fit(X,y)
    assert_allclose(X.T@(y-X@w),0,atol=1e-12)
    assert_allclose(w,np.linalg.lstsq(X,y,rcond=None)[0],atol=1e-12)
    with pytest.raises(ValueError): ml1.qr_fit(np.ones((4,2)),np.ones(4))
    with pytest.raises(ValueError): ml1.qr_fit(X,y[:-1])


def test_ridge_intercept_and_augmented_solution():
    rng=np.random.default_rng(0); F=rng.normal(size=(30,4)); X=np.c_[np.ones(30),F]; y=3+F[:,0]+rng.normal(size=30)
    w=ml1.ridge_fit(X,y,2.)
    reference=Ridge(alpha=2.).fit(F,y)
    assert_allclose(w,np.r_[reference.intercept_,reference.coef_],atol=1e-12)
    assert_allclose(np.sum(y-X@w),0,atol=1e-12)
    with pytest.raises(ValueError): ml1.ridge_fit(X,y,-1)


def test_lasso_kkt_and_sklearn():
    rng=np.random.default_rng(0); X=rng.normal(size=(60,5)); X-=X.mean(axis=0)
    y=X@np.array([1,0,0,-2,0])+rng.normal(size=60)*.1; y-=y.mean()
    w=ml1.lasso_cd(X,y,.1)
    sk=Lasso(alpha=.1,fit_intercept=False,tol=1e-12,max_iter=10000).fit(X,y)
    assert_allclose(w,sk.coef_,atol=1e-9)
    g=X.T@(X@w-y)/len(y)
    assert np.all(abs(g[w==0])<=.1+1e-10)
    assert_allclose(g[w!=0],-.1*np.sign(w[w!=0]),atol=1e-10)


def test_logistic_gradient_and_extreme_logits():
    X=np.array([[1.,2.],[1.,-1.],[1.,.3]]); y=np.array([0.,1.,1.]); w=np.array([.2,-.4])
    loss,grad=ml1.logistic_loss_grad(X,y,w)
    eps=1e-6
    numeric=np.array([(ml1.logistic_loss_grad(X,y,w+eps*e)[0]-ml1.logistic_loss_grad(X,y,w-eps*e)[0])/(2*eps) for e in np.eye(2)])
    assert_allclose(grad,numeric,atol=1e-9)
    loss,g=ml1.logistic_loss_grad(X,y,np.array([1000.,1000.]))
    assert np.isfinite(loss) and np.isfinite(g).all()


def test_kmeans_monotonic_and_permutation_invariance():
    X=np.array([[0.,0.],[1.,0.],[8.,1.],[10.,0.]])
    centers,labels,history=ml1.kmeans_numpy(X,X[[0,2]])
    assert np.all(np.diff(history)<=1e-12)
    perm=np.array([3,1,0,2])
    centers2,labels2,_=ml1.kmeans_numpy(X[perm],X[[0,2]])
    assert_allclose(centers,centers2)
    assert_allclose(labels[perm],labels2)


def test_text_lab_matches_library():
    r=ml1.text_lab()
    assert r['max_difference_sklearn']<1e-12
    assert_allclose(r['probability_class1'],[27/28,.1,.5])


def test_paired_bootstrap_identical_models_zero_difference():
    y=np.array([0,0,1,1]); p=np.array([.1,.6,.4,.9])
    r=bootstrap(y,{'a':p,'b':p.copy()},repeats=20)
    assert_allclose(r['a']-r['b'],0)


def test_pipeline_scaler_owns_training_statistics():
    model=candidates()['linear']; X=np.array([[0.],[1.],[2.],[3.]]); y=np.array([0,0,1,1])
    model.fit(X,y); scaler=model.named_steps['standardscaler']; before=scaler.mean_.copy()
    model.predict_proba([[100.]])
    assert_allclose(scaler.mean_,before)
    assert_allclose(before,[1.5])


def test_saved_lab_selection_and_split_contract():
    base=(ml1.ROOT/'runs/ml/ml1')/'tabular'
    protocol=json.loads((base/'protocol.json').read_text()); result=json.loads((base/'leaderboard.json').read_text())
    assert not set(protocol['dev_ids']) & set(protocol['test_ids'])
    assert len(set(protocol['dev_ids'])|set(protocol['test_ids']))==569
    winner=max(result['rows'],key=lambda r:r['cv_auc_mean'])['model']
    assert winner==protocol['winner_before_test']==result['winner_before_test']
    predictions=np.load(base/'predictions.npz')
    assert len(predictions['y'])==result['n_test']
    for row in result['rows']:
        assert 0<=row['auc_ci'][0]<=row['auc_ci'][1]<=1


def test_chapter_embedded_checks_are_exact_and_replay():
    chapter=(ml1.ROOT/'tutorial/00_classical_ml_foundations.md').read_text()
    snippets=re.findall(r'```python\n(.*?)\n```\n\n\*\*\[run here\]\*\*\n\n```text\n(.*?)\n```',chapter,re.S)
    assert len(snippets)==len(ml1.EXAMPLES)
    for (snippet,expected),(name,source) in zip(snippets,ml1.EXAMPLES.items()):
        assert snippet==source
        assert ml1.run_item(name)==expected
    for label in ['Definition.','Why it exists / intuition.','Worked example, by hand.','In Python.','Common mistakes.','Where you will use this.','Exercises.']:
        assert chapter.count('**'+label+'**')==len(ml1.EXAMPLES)
    assert chapter.count('<details><summary>Solutions</summary>')==len(ml1.EXAMPLES)
    assert not re.search(r'<!-- python:',chapter)


def test_cli_from_external_directory(tmp_path):
    r=subprocess.run([sys.executable,str(Path(ml1.__file__)),'--item','ridge'],cwd=tmp_path,capture_output=True,text=True,check=True)
    assert '[ridge]' in r.stdout and '0.222222' in r.stdout


def test_textbook_contract_and_saved_experiment_evidence():
    chapter=(ml1.ROOT/'tutorial/00_classical_ml_foundations.md').read_text()
    assert len(re.findall(r'^\d\. ★',chapter,re.M))==128
    for name in ml1.EXAMPLES:
        assert f'<a id="{name}"></a>' in chapter
    assert len(re.findall(r'!\[',chapter))==2
    assert chapter.splitlines()[-1].startswith('Next: ')
    evidence=json.loads(((ml1.ROOT/'runs/ml/ml1')/'experiments.json').read_text())
    assert len(evidence['curse'])==20
    for seed in range(5):
        rows=[r for r in evidence['curse'] if r['seed']==seed]
        assert rows[0]['accuracy']>rows[-1]['accuracy']
        assert rows[0]['nearest_farthest']<rows[-1]['nearest_farthest']
    assert all(abs(v)<1e-10 for v in json.loads(((ml1.ROOT/'runs/ml/ml1')/'replay/agreement.json').read_text()).values())
