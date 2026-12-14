"""Fixed support-only calibration, two-bin audit permissions and outcome accounting."""
import math
import numpy as np


def fold_indices(fold):
    assert 0 <= fold < 5
    held = np.arange(5)*5 + fold
    train = np.setdiff1d(np.arange(25), held)
    assert len(train)==20 and not set(train)&set(held)
    return train, held


def margin(scores):
    x = np.asarray(scores, np.float64)
    assert x.ndim==2 and x.shape[1]==5 and np.isfinite(x).all()
    top = np.sort(x,axis=1)[:,-2:]
    return top[:,1]-top[:,0]


def quantiles(reference, values, leave_self=False):
    r, v = np.asarray(reference,float),np.asarray(values,float)
    lt=(r[None,:]<v[:,None]).sum(1).astype(float)
    eq=(r[None,:]==v[:,None]).sum(1).astype(float)
    if leave_self:
        np.testing.assert_array_equal(r,v)
        assert len(r)>1
        return (lt+.5*(eq-1))/(len(r)-1)
    return (lt+.5*eq)/len(r)


def correction_probability(corrections, harms):
    """Exact integer-parameter Beta(C+1,H+1) probability p>1/2."""
    c,h=int(corrections),int(harms)
    assert c>=0 and h>=0
    n=c+h+1
    return sum(math.comb(n,j) for j in range(c+1))/2**n


def audit_record(joint_oof, frozen_oof, support_labels):
    j,b=np.asarray(joint_oof,float),np.asarray(frozen_oof,float)
    y=np.asarray(support_labels,int)
    assert j.shape==b.shape==(25,5) and y.shape==(25,)
    jm,bm=margin(j),margin(b)
    jq,bq=quantiles(jm,jm,True),quantiles(bm,bm,True)
    jp,bp=j.argmax(1),b.argmax(1)
    different=jp!=bp
    outcome=(bp==y).astype(int)-(jp==y).astype(int)
    return {"J_reference":jm,"B_reference":bm,"J_quantile":jq,"B_quantile":bq,
            "bins":(bq>jq).astype(int),"different":different,"outcome":outcome,
            "J_predictions":jp,"B_predictions":bp}


def permissions(audit, threshold=.8, override_outcomes=None):
    out=audit["outcome"] if override_outcomes is None else np.asarray(override_outcomes,int)
    assert out.shape==(25,)
    stats=[]
    for which in [0,1,None]:
        mask=audit["different"] & (True if which is None else audit["bins"]==which)
        c=int(np.sum(out[mask]==1));h=int(np.sum(out[mask]==-1));u=int(np.sum(out[mask]==0))
        p=correction_probability(c,h)
        stats.append({"bin":which,"C":c,"H":h,"neutral":u,"posterior_probability":p,"allow_B":bool(p>threshold)})
    return stats


def apply_gate(audit, joint_scores, frozen_scores, threshold=.8, override_outcomes=None):
    """Query labels are deliberately absent from this interface."""
    j,b=np.asarray(joint_scores,float),np.asarray(frozen_scores,float)
    assert j.shape==b.shape and j.shape[1]==5
    jp,bp=j.argmax(1),b.argmax(1)
    jq=quantiles(audit["J_reference"],margin(j));bq=quantiles(audit["B_reference"],margin(b))
    bins=(bq>jq).astype(int);different=jp!=bp
    p=permissions(audit,threshold,override_outcomes)
    allowed=np.array([p[0]["allow_B"],p[1]["allow_B"]])[bins]
    switches={"J":np.zeros(len(j),bool),"B":different.copy(),"Gate":different&allowed,
              "confidence_only":different&(bq>jq),"episode_gate":different&p[2]["allow_B"]}
    predictions={k:np.where(mask,bp,jp) for k,mask in switches.items()}
    return {"permissions":p,"predictions":predictions,"switches":switches,"query_bins":bins,
            "J_quantile":jq,"B_quantile":bq,"different":different}


def shuffled_outcomes(audit,rng):
    out=audit["outcome"].copy();ids=np.flatnonzero(audit["different"])
    out[ids]=rng.permutation(out[ids])
    return out


def evaluate_predictions(predictions, switches, joint_predictions, labels):
    y=np.asarray(labels,int);j=np.asarray(joint_predictions,int)
    result={}
    for name,p in predictions.items():
        c=int(np.sum((p==y)&(j!=y)));h=int(np.sum((p!=y)&(j==y)))
        result[name]={"accuracy_pct":float(100*np.mean(p==y)),"gain_pp":float(100*(c-h)/len(y)),
                      "corrected":c,"harmed":h,"switch_count":int(np.sum(switches[name])),
                      "switch_coverage_pct":float(100*np.mean(switches[name])),"predictions":p.tolist()}
    return result
