"""Existing late-trajectory accounting, matching image/view identities across windows."""
import hashlib
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PARENTS={
    'known_reference':ROOT/'experiments/runs/20261021T202644_972027Z_reachable_response_control',
    'external_native':ROOT/'experiments/runs/20261021T163846_476024Z_response_native_anchor_factorial'}


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def logp(x):
    x=x-x.max(-1,keepdims=True)
    return x-np.log(np.exp(x).sum(-1,keepdims=True))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=time.monotonic();selected=[]
    for family,parent in PARENTS.items():
        rows=[json.loads(s) for s in (parent/'full_conditions.jsonl').read_text().splitlines()]
        rows=[r for r in rows if r['task_id'].endswith('_ep04') and (family=='known_reference' or r['condition']=='real_response_anchor')]
        assert len(rows)==4
        for r in rows:
            path=parent/r['trajectory'];assert sha(path)==r['trajectory_sha256']
            selected.append(dict(family=family,parent=str(parent),task_id=r['task_id'],dataset=r['dataset'],trajectory=str(path),trajectory_sha256=sha(path)))
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_response_late_pairs');run.mkdir()
    reg=dict(registered_UTC=datetime.now(timezone.utc).isoformat(),inputs=selected,windows=[[60,80],[80,100]],
             question='Do late response/retention losses decline after balancing the observed image/view identities,orwas the raw window difference mainly different sampling?',
             scope='Descriptive existing development traces;original fit outcomes andsome raw late-window means areknown. No new forward,training,queryclassification,CIorconvergence/extrapolation claim.',
             operator='Forresponse,average perimage/viewwithin eachwindow,thencompare uniformlyoverkeysseeninboth. SeparateS/U. Forretention,doanalogouspairingbyUimageonly. Report common coverage.',
             source_sha256=sha(__file__),parent_artifacts={str(p/f):sha(p/f) for p in PARENTS.values() for f in ['targets.npz','splits.json']},
             budget=dict(CPU_seconds=120,GPU_seconds=0,new_fits=0))
    write(run/'registration.json',reg);results=[];maximum=dict(response=0.,anchor=0.)
    for item in selected:
        parent=Path(item['parent']);tid=item['task_id'];tr=read(item['trajectory'])['trajectory'];assert len(tr)==100
        split=read(parent/'splits.json')[tid]
        with np.load(parent/'targets.npz') as bank:
            rt=bank[tid+'__real'].astype(np.float32);aq=bank[tid+'__native_anchor'].astype(np.float32)
        window=[]
        for start,end in reg['windows']:
            grouped={'Sresponse':{},'Uresponse':{},'Uanchor':{}}
            for r in tr[start:end]:
                ids=np.asarray(r['auxiliary_indices']);v=np.asarray(r['auxiliary_logits'],dtype=np.float64);view=r['view']
                assert not set(ids)&set(split['E']) and view==r['step']%2
                e=np.square(np.exp(logp(v[:,1]-v[:,0]))-.2-rt[ids,view]).mean(1)/split['denominator']
                q=aq[ids[10:]];kl=(q*(np.log(q.astype(float))-logp(v[10:,0]))).sum(1)
                maximum['response']=max(maximum['response'],abs(float(e.mean())-r['response_loss']))
                maximum['anchor']=max(maximum['anchor'],abs(float(kl.mean())-r['anchor_loss']))
                assert abs(float(e.mean())-r['response_loss'])<3e-5+1e-3*abs(r['response_loss'])
                assert abs(float(kl.mean())-r['anchor_loss'])<3e-6+1e-5*abs(r['anchor_loss'])
                for i,value in zip(ids,e):
                    group='Sresponse' if i<25 else 'Uresponse';grouped[group].setdefault((int(i),view),[]).append(float(value))
                for i,value in zip(ids[10:],kl):grouped['Uanchor'].setdefault(int(i),[]).append(float(value))
            window.append(dict(groups=grouped,point_loss=float(np.mean([r['point_loss'] for r in tr[start:end]]))))
        contrasts={}
        for key in ['Sresponse','Uresponse','Uanchor']:
            a,b=window[0]['groups'][key],window[1]['groups'][key];common=set(a)&set(b);assert common
            before=float(np.mean([np.mean(a[k]) for k in common]));after=float(np.mean([np.mean(b[k]) for k in common]))
            contrasts[key]=dict(before=before,after=after,after_minus_before=after-before,common_keys=len(common),before_keys=len(a),after_keys=len(b),full_possible_keys={'Sresponse':50,'Uresponse':80,'Uanchor':40}[key])
        results.append(dict(task_id=tid,dataset=item['dataset'],family=item['family'],paired_identity_contrasts=contrasts,
                            point_loss_before=window[0]['point_loss'],point_loss_after=window[1]['point_loss']))
    out=dict(status='completed_pending_interpretation',run=str(run.relative_to(ROOT)),registration_sha256=sha(run/'registration.json'),results=results,
             audit=dict(trajectories=8,window_steps_recalculated=320,auxiliary_rows=8000,max_reconstruction_errors=maximum),
             CPU_seconds=time.monotonic()-started,GPU_seconds=0,new_fits=0,scope=reg['scope'],goal_complete=False)
    assert out['CPU_seconds']<120
    write(run/'summary.json',out);write(ROOT/'experiments/results/response_late_pairs_20261022.json',out)
    print(json.dumps(out,ensure_ascii=False))


if __name__=='__main__':main()
