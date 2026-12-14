"""Labelled support scope for fixed pairwise linear readouts."""
import itertools
import numpy as np

PAIRS=list(itertools.combinations(range(5),2))


def ridge_predictions(features, train_indices, targets, center, regularizer=1.):
    z=np.asarray(features,np.float64)-center
    x=z[train_indices]
    beta=np.linalg.solve(x@x.T+regularizer*np.eye(len(x)),targets)
    return z@x.T@beta


def combine(margins):
    scores=np.zeros((len(margins),5))
    for column,(a,b) in enumerate(PAIRS):
        scores[:,a]+=margins[:,column]/5
        scores[:,b]-=margins[:,column]/5
    return scores


def multiclass(features, regularizer=1.):
    center=features[:25].mean(0); targets=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    return ridge_predictions(features,np.arange(25),targets,center,regularizer)+.2


def evaluate(features, check=False):
    features=np.asarray(features,np.float64);local=[];neutral=[];diag=[]
    ys=np.repeat(np.arange(5),5)
    for a,b in PAIRS:
        ids=np.flatnonzero((ys==a)|(ys==b));other=np.flatnonzero((ys!=a)&(ys!=b))
        center=features[ids].mean(0); targets=np.where(ys[ids]==a,1.,-1.)
        lhs=ridge_predictions(features,ids,targets,center)
        alltargets=np.zeros(25);alltargets[ids]=targets
        rhs=ridge_predictions(features,np.arange(25),alltargets,center)
        if check:
            teacher=alltargets.copy();teacher[other]=lhs[other]
            np.testing.assert_allclose(ridge_predictions(features,np.arange(25),teacher,center),lhs,atol=1e-10,rtol=0)
        local.append(lhs);neutral.append(rhs)
        diag.append(dict(a=a,b=b,nonparticipant_local_margin_RMS=float(np.sqrt(np.mean(lhs[other]**2))),
                         support_boundary_change_RMS=float(np.sqrt(np.mean((lhs[:25]-rhs[:25])**2)))))
    local=np.stack(local,axis=1);neutral=np.stack(neutral,axis=1)
    return dict(local=combine(local),neutral=combine(neutral),standard=multiclass(features),stronger=multiclass(features,2.5),
                local_margins=local,neutral_margins=neutral),diag
