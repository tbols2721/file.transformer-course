"""CPU Classical ML examples and experiments. Run from any directory."""
from pathlib import Path
import argparse
import contextlib
import hashlib
import io
import json
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'work/day0/ml1'
FIG = ROOT / 'tutorial/figures/ml'
EXAMPLES = {
'risk': '''import numpy as np
y = np.array([0., 2., 1., 3., 2., 4.])  # (6,)
g = np.repeat([1., 2., 3.], 2)  # (6,)
print(np.mean((g-y)**2), np.mean((2-y)**2))''',
'splits': '''import numpy as np
train = np.array([0., 2., 4.])  # (3,)
query = 10.
print(round((query-train.mean())/train.std(), 6))
pooled = np.append(train, query)  # (4,)
print(round((query-pooled.mean())/pooled.std(), 6))''',
'least_squares': '''import numpy as np
X = np.column_stack([np.ones(3), np.arange(3)])  # (3,2)
y = np.array([1., 2., 2.])  # (3,)
w = np.linalg.solve(X.T@X, X.T@y)  # (2,)
print(np.round(w, 6), round(np.mean((y-X@w)**2), 6))''',
'projection_qr': '''import numpy as np
X = np.column_stack([np.ones(3), np.arange(3)])  # (3,2)
y = np.array([1., 2., 2.])  # (3,)
Q, R = np.linalg.qr(X, mode="reduced")  # (3,2), (2,2)
w = np.linalg.solve(R, Q.T@y)  # (2,)
print(np.round(w, 6), np.round(X.T@(y-X@w), 6))''',
'gradient_descent': '''import numpy as np
x = np.array([-1., 0., 1.])  # (3,)
y = 2*x  # (3,)
w = 0.
for _ in range(3):
    w -= .5*np.mean(x*(x*w-y))
print(round(w, 6), round(np.mean((x*w-y)**2)/2, 6))''',
'ridge': '''import numpy as np
X = np.column_stack([np.ones(3), [-1., 0., 1.]])  # (3,2)
y = np.array([1., 2., 2.])  # (3,)
w = np.linalg.solve(X.T@X + np.diag([0., 1.]), X.T@y)  # (2,)
print(np.round(w, 6), round(np.sum((y-X@w)**2), 6))''',
'lasso': '''import numpy as np
z = np.array([3., -.4, 0.])  # (3,)
w = np.sign(z)*np.maximum(np.abs(z)-1., 0.)  # (3,)
print(w)
print(.5*np.sum((w-z)**2)+np.abs(w).sum())''',
'bias_variance': '''import numpy as np
fits = np.array([1., 3.])  # (2,)
truth, noise = 3., 1.
bias2 = (fits.mean()-truth)**2
variance = np.mean((fits-fits.mean())**2)
print(bias2, variance, bias2+variance+noise)''',
'logistic': '''import numpy as np
X = np.array([[1., 0.], [1., 2.]])  # (2,2)
y = np.array([0., 1.]); w = np.zeros(2)  # (2,), (2,)
z = X@w; p = 1/(1+np.exp(-z))  # (2,), (2,)
print(round(np.mean(np.logaddexp(0,z)-y*z), 6))
print(X.T@(p-y)/len(y))''',
'glm': '''import numpy as np
x = np.array([1., 2.]); y = np.array([1., 3.])  # (2,), (2,)
w = 0.; mu = np.exp(x*w)  # (2,)
print(mu, np.sum(x*(mu-y)))
print(np.exp(x*.1))''',
'knn': '''import numpy as np
X = np.array([0., 2., 5.]); y = np.array([0., 2., 10.])  # (3,)
indices = np.argsort(np.abs(X-1.5))[:2]  # (2,)
print(indices, y[indices].mean())
print(round(.1**(1/2), 6), round(.1**(1/20), 6))''',
'naive_bayes': '''import numpy as np
counts = np.array([[3., 1.], [1., 3.]])  # (2 classes,2 words)
theta = (counts+1)/(counts.sum(axis=1, keepdims=True)+2)  # (2,2)
x = np.array([2., 1.])  # (2,)
s = np.log(.5)+np.log(theta)@x  # (2,)
p = np.exp(s-s.max()); p /= p.sum()  # (2,)
print(np.round(theta, 6)); print(np.round(p, 6))''',
'impurity': '''import numpy as np
p = np.array([.5, .5]); left = np.array([1., 0.])  # (2,)
gini = lambda v: 1-np.sum(v*v)
entropy = lambda v: -np.sum(v[v>0]*np.log2(v[v>0]))
print(gini(p), entropy(p), gini(p)-gini(left))''',
'trees': '''import numpy as np
from sklearn.tree import DecisionTreeClassifier
X = np.arange(4.).reshape(-1,1); y = np.array([0,0,1,1])  # (4,1), (4,)
m = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X,y)
print(m.tree_.threshold[0], m.predict([[.2], [2.8]]))
print(m.get_depth(), m.get_n_leaves())''',
'bagging': '''import numpy as np
variance, rho, B = 4., .25, 4
print(rho*variance+(1-rho)*variance/B)
pred = np.array([1., 2., 3., 2.])  # (4,)
print(pred.mean())''',
'adaboost': '''import numpy as np
y = np.array([1., 1., -1., -1.]); h = np.array([1., 1., -1., 1.])  # (4,)
w = np.full(4, .25); error = w[y != h].sum()  # (4,)
a = .5*np.log((1-error)/error)
w *= np.exp(-a*y*h); w /= w.sum()
print(round(a, 6), np.round(w, 6))''',
'boosting': '''import numpy as np
y = np.array([0., 2., 4.]); F = np.full(3, 2.)  # (3,)
r = y-F  # (3,)
h = np.array([-2., 1., 1.])  # (3,)
updated = F+.5*h  # (3,)
print(r, updated)
print(round(np.mean((y-F)**2),6), round(np.mean((y-updated)**2),6))''',
'svm': '''import numpy as np
x = np.array([-2., -1., 1., 2.]); y = np.sign(x)  # (4,)
w, b = 1., 0.
print(y*(w*x+b))
print(2/abs(w), .5*w*w)''',
'dual_kernels': '''import numpy as np
x = np.array([-1., 1.]); y = np.array([-1., 1.])  # (2,)
a = np.array([.5, .5]); K = np.outer(x,x)  # (2,), (2,2)
print(a.sum()-.5*(a*y)@K@(a*y), np.dot(a,y))
s = np.array([0., np.log(3.)]); weights = np.exp(s)/np.exp(s).sum()  # (2,)
print(weights, weights@np.array([2., 6.]))''',
'gp': '''import numpy as np
K = np.array([[1.]]); k = np.array([.5]); y = np.array([2.])  # (1,1), (1,), (1,)
C = K+.25*np.eye(1)  # (1,1)
mean = k@np.linalg.solve(C,y)
variance = 1-k@np.linalg.solve(C,k)
print(mean, variance, variance+.25)''',
'kmeans': '''import numpy as np
x = np.array([0., 2., 8., 10.]); centers = np.array([0., 8.])  # (4,), (2,)
z = np.argmin((x[:,None]-centers)**2, axis=1)  # (4,)
new = np.array([x[z==j].mean() for j in range(2)])  # (2,)
print(z, new)
print(np.sum((x-centers[z])**2), np.sum((x-new[z])**2))''',
'em': '''import numpy as np
x = np.array([0., 2.]); mu = np.array([0., 2.])  # (2,), (2,)
r = np.exp(-.5*(x[:,None]-mu)**2)  # (2,2)
r /= r.sum(axis=1, keepdims=True)
new_mu = (r.T@x)/r.sum(axis=0)  # (2,)
print(np.round(r,6)); print(np.round(new_mu,6))''',
'pca': '''import numpy as np
X = np.array([[-1., -1.], [0., 0.], [1., 1.]])  # (3,2), centered
U, s, Vt = np.linalg.svd(X, full_matrices=False)
print(np.round(s,6), np.round(s*s/len(X),6))
print(round(np.sum((X-(X@Vt[:1].T)@Vt[:1])**2),6))''',
'manifold': '''import numpy as np
p = np.array([.8,.2]); q = np.array([.5,.5])  # (2,)
print(round(np.sum(p*np.log(p/q)),6))
print(round(np.sum(q*np.log(q/p)),6))''',
'features': '''import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
s = StandardScaler().fit([[0.],[2.],[4.]])
e = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit([["red"],["blue"]])
print(np.round(s.transform([[10.]]),6))
print(e.categories_[0], e.transform([["green"]]))''',
'cv': '''import numpy as np
losses = np.array([[.20,.22,.18],[.19,.20,.18]])  # (2 models,3 folds)
means = losses.mean(axis=1); se = losses.std(axis=1,ddof=1)/np.sqrt(3)  # (2,)
best = means.argmin(); eligible = means <= means[best]+se[best]  # (2,)
print(np.round(means,6), np.round(se,6), eligible)''',
'metrics': '''import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
TP, FP, FN = 2, 1, 1
print(round(TP/(TP+FP),6), round(TP/(TP+FN),6), round(2*TP/(2*TP+FP+FN),6))
y = np.array([1,0,1,0]); score = np.array([.9,.8,.7,.1])  # (4,)
print(roc_auc_score(y,score), round(average_precision_score(y,score),6))''',
'calibration': '''import numpy as np
p = np.array([.8,.8,.2,.2]); y = np.array([1.,0.,0.,0.])  # (4,)
brier = np.mean((p-y)**2)
ece = .5*abs(.8-.5)+.5*abs(.2-0.)
print(round(brier,6), round(ece,6))''',
'imbalance': '''import numpy as np
prior, tpr, fpr = .01, .9, .05
precision = prior*tpr/(prior*tpr+(1-prior)*fpr)
print(round(precision,6), 1-prior)
Cfp, Cfn = 1., 9.
print(Cfp/(Cfp+Cfn))''',
'interpretability': '''import numpy as np
v = {():1., (0,):3., (1,):4., (0,1):8.}
phi0 = .5*((v[(0,)]-v[()])+(v[(0,1)]-v[(1,)]))
phi1 = .5*((v[(1,)]-v[()])+(v[(0,1)]-v[(0,)]))
print(phi0, phi1, v[()]+phi0+phi1)''',
'classical_deep': '''import numpy as np
loss = np.array([[.1,.2,.3],[.2,.2,.5]])  # (2 models,3 paired tasks)
d = loss[0]-loss[1]  # (3,)
print(np.round(d,6), round(d.mean(),6))
print(np.sum(d<0), np.sum(d==0))''',
'lab': '''import numpy as np
correct = np.array([1.,1.,1.,0.])  # (4,)
p = correct.mean(); z = 1.96; n = len(correct)
center = (p+z*z/(2*n))/(1+z*z/n)
half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
print(p, round(center-half,6), round(center+half,6))''',
}


def run_item(name):
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        exec(compile(EXAMPLES[name], f'<ml1:{name}>', 'exec'), {})
    return stream.getvalue().strip()


def qr_fit(X, y):
    """Full-column-rank least squares; explicit rank rejection."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.ndim != 2 or y.shape != (len(X),) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('finite matrix and matching vector required')
    if np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError('full column rank required')
    Q, R = np.linalg.qr(X, mode='reduced')
    return np.linalg.solve(R, Q.T @ y)


def ridge_fit(X, y, alpha):
    if alpha < 0:
        raise ValueError('nonnegative penalty required')
    D = np.eye(X.shape[1]); D[0, 0] = 0  # intercept is column zero
    return qr_fit(np.vstack([X, np.sqrt(alpha)*D]), np.r_[y, np.zeros(X.shape[1])])


def lasso_cd(X, y, alpha=0.1, steps=1000):
    """Minimize ||y-Xw||²/(2n)+alpha||w||_1; centered data, no intercept."""
    w = np.zeros(X.shape[1]); n = len(y)
    for _ in range(steps):
        old = w.copy()
        for j in range(len(w)):
            r = y-X@w+X[:,j]*w[j]
            a = X[:,j]@X[:,j]/n
            c = X[:,j]@r/n
            w[j] = np.sign(c)*max(abs(c)-alpha,0)/a if a else 0
        if np.max(abs(w-old)) < 1e-12:
            break
    return w


def logistic_loss_grad(X, y, w):
    z = X@w
    p = np.exp(-np.logaddexp(0, -z))
    return np.mean(np.logaddexp(0,z)-y*z), X.T@(p-y)/len(y)


def kmeans_numpy(X, centers, steps=30):
    centers = np.array(centers, float, copy=True); history = []
    for _ in range(steps):
        d = ((X[:,None,:]-centers[None,:,:])**2).sum(axis=2)
        labels = d.argmin(axis=1)
        history.append(float(d[np.arange(len(X)),labels].sum()))
        new = np.array([X[labels==k].mean(axis=0) if np.any(labels==k) else centers[k]
                        for k in range(len(centers))])
        if np.allclose(new, centers, atol=1e-12, rtol=0):
            break
        centers = new
    return centers, labels, np.array(history)


def text_lab():
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.naive_bayes import MultinomialNB
    train = ['win prize', 'win cash', 'prize cash', 'team meeting', 'team project', 'meeting project']
    y = np.array([1,1,1,0,0,0])
    vectorizer = CountVectorizer().fit(train)
    X = vectorizer.transform(train).toarray()
    counts = np.array([X[y==c].sum(axis=0) for c in [0,1]])
    theta = (counts+1)/(counts.sum(axis=1,keepdims=True)+X.shape[1])
    queries = ['win prize cash', 'team meeting', 'unknown']
    Q = vectorizer.transform(queries).toarray()
    scores = Q@np.log(theta).T+np.log([.5,.5])
    probs = np.exp(scores-scores.max(axis=1,keepdims=True)); probs /= probs.sum(axis=1,keepdims=True)
    sk = MultinomialNB().fit(X,y).predict_proba(Q)
    return {'vocabulary':vectorizer.get_feature_names_out().tolist(), 'queries':queries,
            'probability_class1':probs[:,1].tolist(), 'max_difference_sklearn':float(np.max(abs(probs-sk)))}


def nested_selection():
    """Inner ridge search and untouched outer regression folds, with owned scaling."""
    from sklearn.datasets import load_diabetes
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = load_diabetes(return_X_y=True, scaled=False)
    inner = KFold(3, shuffle=True, random_state=1)
    outer = KFold(3, shuffle=True, random_state=2)
    search = GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                          {'ridge__alpha': [.1, 1., 10., 100.]},
                          cv=inner, scoring='neg_mean_squared_error')
    mse = -cross_val_score(search, X, y, cv=outer,
                           scoring='neg_mean_squared_error', n_jobs=1)
    return {'outer_mse': mse.tolist(), 'mean_outer_mse': float(mse.mean())}


def experiments(embedding_path=None):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LinearRegression
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture
    from sklearn.metrics import silhouette_score
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    result = {'text_lab':text_lab()}
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600,8)); X = np.column_stack([np.ones(600),x]); y = X@np.arange(9)+rng.normal(size=600)*.1
    start=time.perf_counter(); w=qr_fit(X,y); elapsed=time.perf_counter()-start
    sk=LinearRegression().fit(x,y)
    result['regression']={'rows':600,'features':8,'qr_seconds':elapsed,'mse':float(np.mean((X@w-y)**2)),
                          'sklearn_max_prediction_difference':float(np.max(abs(X@w-sk.predict(x))))}
    curse=[]
    for seed in range(5):
        rng=np.random.default_rng(seed)
        signal=rng.normal(size=(1000,2)); labels=(signal[:,0]+signal[:,1]>0).astype(int)
        noise=rng.normal(size=(1000,98))
        for d in [2,10,50,100]:
            features=np.column_stack([signal,noise[:,:d-2]])
            m=KNeighborsClassifier(n_neighbors=5).fit(features[:700],labels[:700])
            dist=np.linalg.norm(features[700:750,None,:]-features[None,:700,:],axis=2)
            curse.append({'seed':seed,'dimension':d,'accuracy':float(m.score(features[700:],labels[700:])),
                          'nearest_farthest':float(np.mean(dist.min(axis=1)/dist.max(axis=1)))})
    result['curse']=curse
    fig, axes=plt.subplots(1,2,figsize=(9,3.4))
    for ax,key in zip(axes,['accuracy','nearest_farthest']):
        for seed in range(5):
            rows=[r for r in curse if r['seed']==seed]
            ax.plot([r['dimension'] for r in rows],[r[key] for r in rows],marker='o',alpha=.65)
        ax.set(xlabel='Dimensions (two carry signal)',ylabel=key.replace('_',' '))
    fig.tight_layout(); fig.savefig(FIG/'ml1_curse.png'); plt.close(fig)
    if embedding_path:
        path=Path(embedding_path).expanduser()
        with np.load(path) as archive:
            raw = archive['emb']
            if 'indices' in archive:
                # The retained sample is already normalized and in its measured order.
                indices = archive['indices']
                E = raw.astype(float)
            else:
                indices=np.random.default_rng(0).choice(len(raw),min(400,len(raw)),replace=False)
                E=raw[indices].astype(float); E/=np.linalg.norm(E,axis=1,keepdims=True)
        np.savez_compressed(OUT/'embedding_sample.npz',emb=E,indices=indices)
        Z=PCA(n_components=12,random_state=0).fit_transform(E)
        km=KMeans(n_clusters=6,n_init=10,random_state=0).fit(Z)
        gm=GaussianMixture(n_components=6,covariance_type='diag',reg_covar=1e-4,random_state=0,n_init=2).fit(Z)
        views={'PCA':Z[:,:2], 't-SNE':TSNE(n_components=2,perplexity=25,random_state=0,max_iter=500).fit_transform(Z)}
        import umap
        views['UMAP']=umap.UMAP(n_neighbors=15,random_state=0,n_jobs=1).fit_transform(Z)
        fig,axs=plt.subplots(1,3,figsize=(12,3.5))
        for ax,(name,V) in zip(axs,views.items()):
            ax.scatter(V[:,0],V[:,1],c=km.labels_,s=10,cmap='tab10'); ax.set_title(name); ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout(); fig.savefig(FIG/'ml1_embeddings.png'); plt.close(fig)
        result['embeddings']={'source':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'source_shape':list(raw.shape),'sample_shape':list(E.shape),'kmeans_silhouette_12d':float(silhouette_score(Z,km.labels_)),
            'gmm_silhouette_12d':float(silhouette_score(Z,gm.predict(Z))), 'gmm_converged':bool(gm.converged_),
            'kmeans_inertia':float(km.inertia_), 'gmm_mean_log_density':float(gm.score(Z))}
    (OUT/'experiments.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(); p.add_argument('--item',choices=['all']+list(EXAMPLES),default='all')
    p.add_argument('--experiments',action='store_true'); p.add_argument('--embeddings',type=Path)
    p.add_argument('--selection', action='store_true')
    args=p.parse_args()
    if args.selection:
        print(json.dumps(nested_selection(), indent=2))
    elif args.experiments:
        print(json.dumps(experiments(args.embeddings),indent=2))
    else:
        for name in EXAMPLES if args.item=='all' else [args.item]:
            print(f'[{name}]\n{run_item(name)}')

if __name__ == '__main__':
    main()
