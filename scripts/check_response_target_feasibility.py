"""Support-only simplex feasibility at a fixed mixed-target anchor."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import signal
import time
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project(v):
    ordered=np.sort(v)[::-1];thresholds=(ordered.cumsum()-1)/np.arange(1,len(v)+1)
    active=np.flatnonzero(ordered>thresholds);assert len(active)
    threshold=thresholds[active[-1]];p=np.maximum(v-threshold,0)
    assert abs(p.sum()-1)<1e-12 and p.min()>=0
    assert np.max(abs((v-p)[p>1e-12]-threshold))<1e-12
    if np.any(p<=1e-12):assert np.max(v[p<=1e-12]-threshold)<1e-12
    return p


def least_anchor_shift(anchor,responses):
    # Both endpoints require p_original >= max_v(-response_v), coordinatewise.
    lower=np.maximum(-responses.min(0),0)
    assert lower.sum()<1
    lo,hi=0.,1.
    for _ in range(80):
        scale=(lo+hi)/2
        if np.maximum(lower,scale*anchor).sum()>1:hi=scale
        else:lo=scale
    scale=(lo+hi)/2;result=np.maximum(lower,scale*anchor)
    assert abs(result.sum()-1)<1e-12 and np.min(result[None]+responses)>-1e-12
    free=result>lower+1e-12
    np.testing.assert_allclose(result[free]/anchor[free],scale,atol=1e-12,rtol=0)
    if np.any(~free):assert np.min(result[~free]/anchor[~free])>=scale-1e-12
    # KKT of min_p KL(anchor||p) with simplex and lower-bound constraints.
    loss=float(np.sum(anchor*(np.log(anchor)-np.log(result))))
    assert loss>=-1e-14
    return max(loss,0.)


def main(run):
    start=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU audit cap')));signal.alarm(30)
    reg=json.loads((run/'feasibility_registration.json').read_text());assert reg['scope'].startswith('200support')
    for name,h in reg['inputs'].items():
        if not name.endswith('metadata.json'):assert sha(Path(name))==h
    with np.load(run/'targets.npz') as archive:targets={k:archive[k] for k in archive.files}
    tasks=json.loads((run/'tasks.json').read_text());denoms=json.loads((run/'targets.json').read_text())
    toy=np.array([-.1,.3,.8]);toy_projection=project(toy);np.testing.assert_allclose(toy_projection,[0,.25,.75],atol=1e-15,rtol=0)
    toy_anchor=np.array([.1,.4,.5]);toy_response=np.array([[-.2,.1,.1],[-.15,.05,.1]])
    toy_expected=np.array([.2,.4*(.8/.9),.5*(.8/.9)])
    np.testing.assert_allclose(least_anchor_shift(toy_anchor,toy_response),np.sum(toy_anchor*np.log(toy_anchor/toy_expected)),atol=1e-14,rtol=0)
    episodes=[];all_values={c:[] for c in ['response','response_shuffled','invariance']}
    for task in tasks:
        tid=task['task_id'];q=targets[tid+'__point_q'];anchor=.5*np.eye(5)[np.arange(25)//5]+.5*q;per={}
        for condition in all_values:
            endpoint=anchor[:,None]+targets[tid+'__'+condition]
            assert np.max(abs(endpoint.sum(-1)-1))<1e-12
            projected=np.array([[project(v) for v in image] for image in endpoint])
            violations=endpoint.min(-1)<-1e-12
            loss=np.mean((endpoint-projected)**2)/denoms[tid]['denominator']
            shift=np.array([least_anchor_shift(m,r) for m,r in zip(anchor,targets[tid+'__'+condition])])
            per[condition]=dict(violating_views=int(violations.sum()),violating_images=int(violations.any(-1).sum()),
                view_count=50,image_count=25,minimum_probability=float(endpoint.min()),fixed_anchor_normalized_response_MSE_floor=float(loss),
                mean_KL_anchor_shift_for_exact_response=float(shift.mean()),max_KL_anchor_shift_for_exact_response=float(shift.max()))
            all_values[condition].append(per[condition])
        episodes.append(dict(task_id=tid,dataset=task['dataset'],metrics=per))
    totals={c:dict(violating_views=sum(v['violating_views'] for v in rows),violating_images=sum(v['violating_images'] for v in rows),
        view_count=400,image_count=200,minimum_probability=min(v['minimum_probability'] for v in rows),
        mean_fixed_anchor_normalized_response_MSE_floor=float(np.mean([v['fixed_anchor_normalized_response_MSE_floor'] for v in rows])),
        mean_KL_anchor_shift_for_exact_response=float(np.mean([v['mean_KL_anchor_shift_for_exact_response'] for v in rows])),
        max_KL_anchor_shift_for_exact_response=max(v['max_KL_anchor_shift_for_exact_response'] for v in rows)) for c,rows in all_values.items()}
    assert totals['response']['violating_views']==totals['invariance']['violating_views']==0
    result=dict(status='completed_KKT_checked',registered_before_formal_classification_analysis=True,episodes=episodes,totals=totals,
        interpretation=reg['interpretation'],support_only=True,formal_classification_opened=False,training_changed=False,
        projection_verification='Simplex sum/nonnegativity andallactive/inactiveKKTconditions verified foreach1200 endpoint;KLminimizinganchor-shift KKTforeach600image-armandtwoexacttoys checked. Theseareoutputspacebounds,notactualnetworkoptimization guarantees.',
        CPU_seconds=time.monotonic()-start,GPU_seconds=0,script_sha256=sha(Path(__file__)),registration_sha256=sha(run/'feasibility_registration.json'),recorded_UTC=datetime.now(timezone.utc).isoformat())
    (run/'feasibility_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');signal.alarm(0)
    print(json.dumps({'status':result['status'],'totals':totals,'CPU_seconds':result['CPU_seconds']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();main(a.run)
