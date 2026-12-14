"""Independent negative-control replay and integer-count bootstrap for the scale interpretation."""
import argparse
import json
from pathlib import Path
import shutil
import signal
import sys
import time
import numpy as np
import compare_adaptation as base

ROOT=base.ROOT
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];s=read(run/'summary.json');assert s['status']=='completed_audited'
    def timeout(*_):raise TimeoutError('Remaining180sCPUcap')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(int(cfg['budget']['CPU_prepare_compute_audit_seconds_max']-s['CPU_seconds']))
    try:
        for f,h in m['source_hashes'].items():assert base.sha256(ROOT/f)==h==base.sha256(run/Path(f).name)
        parent=ROOT/cfg['parent'];assert base.sha256(parent/'metadata.json')==m['parent_metadata_sha256'] and base.sha256(parent/'audit.json')==m['parent_audit_sha256']
        tasks=read(parent/'tasks.json');records=list(map(json.loads,(parent/'full_tasks.jsonl').read_text().splitlines()));outputs=read(run/'outputs.json');rows=read(run/'per_episode.json');count_rows=[];maxerr=0.
        def normalized(x):
            a=x.astype(np.float64);a=a-a[:25].mean(0);return a/np.sqrt(np.square(a[:25]).sum()/25)
        def predict(a,b):
            x=np.concatenate([a,b],axis=1)/np.sqrt(2);y=np.repeat(np.eye(5),5,axis=0);return x@x[:25].T@np.linalg.solve(x[:25]@x[:25].T+np.eye(25),y-y.mean(0))+y.mean(0)
        for i,(t,r,o,row) in enumerate(zip(tasks,records,outputs,rows)):
            assert t['task_id']==r['task_id']==o['task_id']==row['task_id'] and base.sha256(o['scores'])==o['sha256']
            with np.load(r['features']) as f,np.load(t['cached']['output']) as c,np.load(o['scores']) as z:
                j=normalized(c['adapted_F']);fine=f['Fine'];np.testing.assert_array_equal(z['native'],c['native_logits'])
                for seed in cfg['negative_control_seeds']:
                    rng=np.random.default_rng(np.random.SeedSequence([seed,i]));p=np.arange(100);p[:25]=rng.permutation(25);assert p.tolist()==o['permutations'][str(seed)];noise=rng.standard_normal(fine.shape)
                    for family,b in [('shuffle',fine[p]),('noise',noise)]:
                        key=f'{family}_{seed}';ref=predict(j,normalized(b));err=float(np.max(np.abs(ref-z[key])));maxerr=max(maxerr,err);np.testing.assert_allclose(ref,z[key],atol=2e-12,rtol=0)
                counts={key:int((z[key][25:].argmax(1)==np.repeat(np.arange(5),15)).sum()) for key in z.files};counts5={k:5*v for k,v in counts.items()}
                for family in ['shuffle','noise']:counts5[family+'_mean']=sum(counts[f'{family}_{seed}'] for seed in cfg['negative_control_seeds'])
                for key,val in counts5.items():assert abs(val/375-row['accuracy'][key])<1e-12
                count_rows.append((t['dataset'],counts5))
        domains=list(dict.fromkeys(d for d,_ in count_rows));rng=np.random.default_rng(cfg['statistics']['seed']);draw=rng.integers(0,20,(cfg['statistics']['bootstrap'],4,20));gates={};canonical={}
        for key in cfg['screening_gate']['controls']:
            a=np.array([[c['primary_scaled_fusion']-c[key] for d,c in count_rows if d==domain] for domain in domains],dtype=np.int64);boot=sum(a[j][draw[:,j]].sum(1) for j in range(4))*100/(80*375);mean=float(a.sum()*100/(80*375));ci=np.percentile(boot,[2.5,97.5]).tolist();np.testing.assert_allclose([mean,*ci],[s['primary_deltas'][key]['mean_pp'],*s['primary_deltas'][key]['CI95_pp']],atol=1e-10,rtol=0)
            canonical[key]=dict(mean_pp=mean,CI95_pp=ci,domain_net_correct_times5={d:int(a[j].sum()) for j,d in enumerate(domains)})
            gates['gain_'+key]=mean>=(cfg['screening_gate']['minimum_gain_vs_native_pp'] if key=='native' else cfg['screening_gate']['minimum_gain_vs_other_controls_pp']);gates['CI_'+key]=ci[0]>0
        d=canonical['native']['domain_net_correct_times5'];gates['positive_domains']=sum(v>0 for v in d.values())>=cfg['screening_gate']['positive_domains_min'];gates['worst_domain']=min(d.values())*100/(20*375)>=cfg['screening_gate']['worst_domain_min_pp']
        assert gates==s['gates'] and all(gates.values())==s['screen_passed']
        elapsed=time.monotonic()-start;assert elapsed+s['CPU_seconds']<cfg['budget']['CPU_prepare_compute_audit_seconds_max']
        audit=dict(status='passed',negative_condition_replays=800,max_negative_ridge_error=maxerr,integer_count_bootstrap_and_all_gates_verified=True,canonical_deltas=canonical,CPU_seconds=elapsed,command=[sys.executable,*sys.argv],auditor_sha256=base.sha256(__file__))
        write(run/'independent_audit.json',audit);shutil.copy2(__file__,run/Path(__file__).name);s['independent_audit']=audit;s['CPU_seconds_total']=s['CPU_seconds']+elapsed;write(run/'summary.json',s);write(ROOT/'experiments/results/difference_evidence_scale_audit_20261019.json',s);m['independent_auditor_sha256']=audit['auditor_sha256'];m['CPU_seconds_total']=s['CPU_seconds_total'];write(run/'metadata.json',m);print(json.dumps(dict(status='passed',CPU_seconds=elapsed,max_error=maxerr,screen_passed=s['screen_passed'])),flush=True)
    finally:signal.alarm(0)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args();main(a.run.resolve())
