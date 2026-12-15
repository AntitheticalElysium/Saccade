"""Weighted ROC-AUC and threshold-grouped AP; no optional sklearn dependency."""
import numpy as np

def binary_metrics(labels,scores,sample_weight=None):
    y=np.asarray(labels,dtype=bool).reshape(-1);s=np.asarray(scores,dtype=np.float64).reshape(-1)
    w=np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight,dtype=np.float64).reshape(-1)
    assert len(y)==len(s)==len(w) and np.isfinite(s).all() and np.isfinite(w).all() and (w>=0).all()
    order=np.argsort(-s,kind='stable');s,y,w=s[order],y[order],w[order]
    end=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    tp=np.cumsum(w*y)[end];fp=np.cumsum(w*(~y))[end];P=tp[-1];N=fp[-1]
    if P==0 or N==0:return dict(AUROC=None,AP=None)
    recall=tp/P;precision=tp/(tp+fp)
    AP=float((np.diff(np.r_[0.,recall])*precision).sum())
    tpr=np.r_[0.,recall];fpr=np.r_[0.,fp/N]
    AUC=float((np.diff(fpr)*(tpr[1:]+tpr[:-1])*.5).sum())
    return dict(AUROC=AUC,AP=AP)

def roc_auc_score(labels,scores,sample_weight=None):return binary_metrics(labels,scores,sample_weight)['AUROC']
def average_precision_score(labels,scores,sample_weight=None):return binary_metrics(labels,scores,sample_weight)['AP']

def checks():
    a=binary_metrics([1,0,1,0],[.5,.5,.5,.5],[1,2,3,4]);assert abs(a['AUROC']-.5)<1e-12 and abs(a['AP']-.4)<1e-12
    a=binary_metrics([0,0,1,1],[0,1,2,3]);assert a==dict(AUROC=1.,AP=1.)
    a=binary_metrics([1,1,0,0],[0,1,2,3]);assert abs(a['AUROC'])<1e-12 and abs(a['AP']-5/12)<1e-12
    a=binary_metrics([1,0,1],[1,1,0]);assert abs(a['AP']-7/12)<1e-12
    g=np.random.default_rng(22);y=g.integers(2,size=31).astype(bool);s=g.integers(5,size=31);w=g.integers(1,5,size=31).astype(float)
    pos=s[y,None];neg=s[None,~y];pair=w[y,None]*w[None,~y]
    expected=(pair*((pos>neg)+.5*(pos==neg))).sum()/pair.sum();a=binary_metrics(y,s,w)
    assert abs(a['AUROC']-expected)<1e-12
    perm=g.permutation(len(y));b=binary_metrics(y[perm],s[perm],w[perm]);assert a==b
    assert binary_metrics([0,0],[1,2])==dict(AUROC=None,AP=None)
    return dict(tie_groups=True,weighted_pairwise_AUC=True,AP_known_values=True,permutation_invariance=True,missing_class_explicit=True)
