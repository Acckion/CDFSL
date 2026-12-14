"""Recompute query events and bootstrap with a separate implementation."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import signal
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');s=read(run/'summary.json');cfg=m['config'];assert m['status']=='completed_pending_audit'
    remaining=120-m['CPU_seconds'];assert remaining>0
    def timeout(*_):raise TimeoutError('Total CPU120second cap including diagnostic and audit')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==h==sha(run/Path(p).name)
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(run/'input_registry.json')==m['input_registry_sha256'] and sha(run/'episodes.json')==m['episodes_sha256']
    reg=read(run/'input_registry.json');episodes=read(run/'episodes.json');assert len(reg)==len(episodes)==40;truth=np.repeat(np.arange(5),15);independent=[]
    for item,e in zip(reg,episodes):
        t=item['task'];assert t['task_id']==e['task_id'];assert sha(item['ctx_file'])==item['ctx_file_sha256'] and sha(item['joint_output'])==item['joint_output_sha256']
        assert sha(item['joint_adapters'])==item['joint_adapters_sha256'];c=read(item['ctx_file']);assert c['assignments']==t['assignments']
        with np.load(item['joint_output']) as z:j=z['native_logits'][25:].argmax(1)
        preds={'joint':j,**{k:np.asarray(v).argmax(1) for k,v in c['scores'].items()}}
        counts={}
        for key,pred in preds.items():
            assert pred.tolist()==e['predictions'][key];corr=harm=good=oracle=0
            for yi,jp,pp in zip(truth,j,pred):
                good+=int(pp==yi);corr+=int(pp==yi and jp!=yi);harm+=int(pp!=yi and jp==yi);oracle+=int(pp==yi or jp==yi)
            counts[key]=dict(correct=good,corrections=corr,harms=harm,oracle_correct=oracle);assert oracle==int(np.sum(j==truth))+corr
        counts['broken_mean']={k:sum(counts[key][k] for key in ['broken_37','broken_73','broken_109'])/3 for k in ['correct','corrections','harms','oracle_correct']};assert counts==e['counts']
        a=sum(int(jp!=yi and cp==yi and up!=yi) for yi,jp,cp,up in zip(truth,j,preds['ctx'],preds['uniform']));b=sum(int(jp!=yi and up==yi and cp!=yi) for yi,jp,cp,up in zip(truth,j,preds['ctx'],preds['uniform']));assert a==e['ctx_corrects_joint_and_uniform_wrong'] and b==e['uniform_corrects_joint_and_ctx_wrong'];assert a-b==counts['ctx']['corrections']-counts['uniform']['corrections']
        independent.append(counts)
    rng=np.random.default_rng(cfg['statistics']['seed']);draws=rng.integers(0,10,(4000,4,10));ds=cfg['datasets']
    def verify_stats(st,get):
        x=np.array([[round(3*get(c)) for item,c in zip(reg,independent) if item['task']['dataset']==d] for d in ds],int)
        values=np.zeros(4000)
        for d in range(4):values+=np.take(x[d],draws[:,d,:]).sum(1)
        values=values*100/(40*225)
        assert abs(st['mean_pp']-x.sum()*100/(40*225))<1e-12;np.testing.assert_allclose(st['paired_CI95_pp'],np.percentile(values,[2.5,97.5]),atol=1e-12,rtol=0)
        for i,d in enumerate(ds):assert abs(st['by_dataset_pp'][d]-x[i].sum()*100/(10*225))<1e-12
    for name,items in s['metrics'].items():
        for field,st in items.items():verify_stats(st,lambda c:c[name][field])
    for name,st in s['additional_oracle_potential'].items():verify_stats(st,lambda c:c['ctx']['corrections']-c[name]['corrections'])
    g=cfg['gates_all_required'];a=s['additional_oracle_potential'];tests=dict(oracle_potential=s['metrics']['ctx']['corrections']['mean_pp']>=g['CTX_oracle_correction_potential_min_pp'],gain_uniform=a['uniform']['mean_pp']>=g['CTX_minus_uniform_oracle_potential_min_pp'],gain_broken=a['broken_mean']['mean_pp']>=g['CTX_minus_broken_mean_oracle_potential_min_pp'],CI_uniform=a['uniform']['paired_CI95_pp'][0]>0,CI_broken=a['broken_mean']['paired_CI95_pp'][0]>0,positive_domains=sum(v>0 for v in a['uniform']['by_dataset_pp'].values())>=g['minimum_positive_domains_over_uniform']);tests={k:bool(v) for k,v in tests.items()};assert tests==s['gates'] and all(tests.values())==s['continue_gate_met']
    result=dict(status='passed',CPU_seconds=time.monotonic()-start,command=[sys.executable,*sys.argv],all3000query_events_recomputed=True,all_stats_integer_bootstraps_and_gates_recomputed=True,oracle_not_a_classifier=True)
    write(run/'audit.json',result);s.update(status='completed_audited',audit=result,CPU_total_seconds=m['CPU_seconds']+result['CPU_seconds'],source_hashes=m['source_hashes'],git_commit=m['git_commit']);m.update(status='completed_audited',audit=result);write(run/'metadata.json',m);write(run/'summary.json',s);write(ROOT/'experiments/results/ctx_joint_complementarity_20261019.json',s);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(result),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);args=ap.parse_args();audit(args.run.resolve())
