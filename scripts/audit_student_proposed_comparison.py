"""Independent scalar audit of cached native-proposal comparisons."""
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np
from teacher_head_transport import ROOT, read, write, sha, data


def direction(row):
    m = sum(row)/len(row); a = [float(x)-m for x in row]; n = math.sqrt(sum(x*x for x in a))
    return np.array([x/n for x in a])


def stats(pred, truth, native):
    ans = {'correct':0,'n':len(truth),'rescues':0,'breaks':0}
    for p,y,b in zip(pred,truth,native):
        ans['correct'] += int(p==y); ans['rescues'] += int(p==y and b!=y); ans['breaks'] += int(p!=y and b==y)
    return ans


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic(); reg = read(run/'registration.json'); cfg = reg['config']; result = read(run/'result.json')
    assert reg['status']=='completed_pending_independent_audit' and sha(run/'result.json')==reg['result_sha256']
    for f,h in reg['source_sha256'].items(): assert sha(ROOT/f)==sha(run/'source'/f)==h,f
    for f,h in reg['input_sha256'].items(): assert sha(f)==h,f
    assert sha(run/'predictions.npz')==read(run/'predictions_frozen_before_accuracy.json')['sha256']
    parent = ROOT/cfg['parent']; teacher = ROOT/cfg['teacher_cache']; actual = ROOT/cfg['actual_student_parent']
    tasks = read(run/'tasks.json'); heads = {r['task_id']:r for r in read(teacher/'inputs.json')}
    old = data(parent/'predictions.npz'); cached = data(run/'predictions.npz'); actuals = data(actual/'scores.npz'); splits = read(actual/'splits.json')
    lookup = {r['task_id']:r for r in result['episodes']}; contexts = {(r['task_id'],r['split']):r for r in result['actual_student_context']}
    methods = list(result['primary']); metrics = []; max_error = 0.; event_rows = 0
    for task in tasks:
        tid = task['task_id']; h = data(teacher/heads[tid]['head_path']); preds = []; pairs = []; teacher_directions = []
        for i in range(100):
            q = []
            for c in range(5):
                total = 0.
                for fold in range(5):
                    z = [4*float(v) for v in h['z'][fold,i]]; peak = max(z)
                    ee = [math.exp(v-peak) for v in z]; total += ee[c]/sum(ee)
                q.append(total/5)
            td = direction([math.log(v) for v in q]); teacher_directions.append(td)
            n = old[tid+'__native'][i]; pair = sorted(range(5),key=lambda c:(-float(n[c]),c))[:2]; pairs.append(pair)
            selected = pair[1] if td[pair[1]]-td[pair[0]]>1e-12 else pair[0]
            preds.append([int(np.argmax(n)),selected,int(np.argmax(td)),int(np.argmax(old[tid+'__teacher'][i]))])
            if i>=25: max_error = max(max_error,float(np.max(np.abs(td-(2*old[tid+'__teacher'][i]-n)))))
        preds = np.array(preds); pairs = np.array(pairs)
        np.testing.assert_array_equal(preds[25:],cached[tid+'__predictions'][25:]);np.testing.assert_array_equal(pairs,cached[tid+'__pair']); event_rows += 75
        y = np.arange(75)//15; base = preds[25:,0]; row = lookup[tid]
        for j,m in enumerate(methods): assert stats(preds[25:,j],y,base)==row['methods'][m],(tid,m)
        assert int((pairs[25:]==y[:,None]).any(1).sum())==row['truth_in_proposals']
        assert sum(p[1]==yy and p[0]!=yy and p[2]!=yy for p,yy in zip(preds[25:],y))==row['rescued_with_wrong_teacher_top1']
        if task['episode_id'] in cfg['primary_episode_ids']: metrics.append(row)
        if tid in splits:
            for split in ['U40','E']:
                ids=splits[tid][split]; yy=np.array([(i-25)//15 for i in ids]); nn=preds[ids,0]; target=preds[ids,1]; row=contexts[tid,split]
                assert stats(target,yy,nn)==row['teacher']
                previous=actuals[tid+'__teacher_reference']; oldfused=[]
                for i in ids: oldfused.append(int(np.argmax(old[tid+'__native'][i]+direction([math.log(v) for v in previous[i]]))))
                lost=(preds[ids,3]==yy)&(nn!=yy)&(np.array(oldfused)!=yy)
                assert int(lost.sum())==row['original_missing_full_teacher_rescues']
                assert int((lost&(pairs[ids]==yy[:,None]).any(1)).sum())==row['original_missing_rescues_in_proposals']
                for c in ['teacher_reference','native_rank_teacher_confidence']:
                    sy=[]
                    for i in ids:
                        aa,bb=pairs[i]; p=actuals[tid+'__'+c][i]
                        sy.append(int(bb if math.log(float(p[bb]))-math.log(float(p[aa]))>1e-12 else aa))
                    np.testing.assert_array_equal(sy,cached[tid+'__'+c+'__rerank'][ids]); sy=np.array(sy); rr=row['states'][c]
                    assert stats(sy,yy,nn)==rr['restricted']
                    assert int(((target!=nn)&(sy==target)).sum())==rr['teacher_changes_retained']
                    assert int(((target==yy)&(nn!=yy)&(sy==target)).sum())==rr['helpful_changes_retained']
                    assert int(((target!=yy)&(nn==yy)&(sy==target)).sum())==rr['harmful_changes_retained']
                    assert int((lost&(sy==yy)).sum())==rr['recovered_original_missing_full_teacher_rescues']
        assert time.monotonic()-start < cfg['budget']['CPU_audit_seconds']
    assert max_error<2e-12 and event_rows==4800
    for m,v in result['primary'].items():
        for key in ['correct','n','rescues','breaks']: assert sum(r['methods'][m][key] for r in metrics)==v[key]
        assert abs(100*v['correct']/v['n']-v['accuracy_percent'])<1e-12
    for ref,cc in result['contrasts'].items():
        diff=np.array([[(r['methods']['teacher_top_two_rerank']['correct']-r['methods'][ref]['correct'])/75 for r in metrics if r['dataset']==d] for d in cfg['datasets']])
        rng=np.random.default_rng(20261022); ix=rng.integers(0,15,size=(8000,4,15)); bb=[]
        for indices in ix: bb.append(100*sum(diff[d,indices[d]].sum() for d in range(4))/60)
        np.testing.assert_allclose(np.quantile(bb,[.0125,.9875]),cc['development_CI97_5_pp'],atol=1e-12,rtol=0)
    source='scripts/audit_student_proposed_comparison.py'; dest=run/'source'/source;dest.parent.mkdir(parents=True,exist_ok=True);shutil_module=__import__('shutil');shutil_module.copy2(ROOT/source,dest)
    audit=dict(status='passed',CPU_seconds=time.monotonic()-start,GPU_seconds=0,independent_scalar_query_rows=event_rows,
               teacher_direction_max_error=max_error,all_prediction_counts_and_actual_student_metrics_recomputed=True,
               both_adjusted_bootstraps_recomputed=True,input_hashes_verified=len(reg['input_sha256']),source_sha256={source:sha(ROOT/source)},command=[sys.executable,*sys.argv])
    write(run/'audit.json',audit);result.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'result.json',result)
    reg.update(status='completed_audited',result_sha256=sha(run/'result.json'));write(run/'registration.json',reg)
    print(json.dumps(audit),flush=True)


if __name__=='__main__': main(Path(sys.argv[1]).resolve())
