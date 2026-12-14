"""Fixed posthoc fusion and independent affine-score/prediction/statistic replay."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    start=time.monotonic();config=ROOT/'experiments/configs/ctx_score_fusion_audit.json';cfg=read(config)
    def timeout(*_):raise TimeoutError('Fixed60second CPU posthoc fusion and audit budget')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,60)
    source=ROOT/cfg['source_run'];old=read(source/'summary.json');assert old['status']=='completed_audited' and not old['continue_gate_met'];assert read(source/'audit.json')['status']=='passed'
    registry=read(source/'input_registry.json');assert len(registry)==40
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_ctx_score_fusion_audit');run.mkdir();hashes={}
    for path in [str(config.relative_to(ROOT)),'scripts/audit_ctx_score_fusion.py']:hashes[path]=sha(ROOT/path);shutil.copy2(ROOT/path,run/Path(path).name)
    meta=dict(status='registered',config=cfg,source_hashes=hashes,source_summary_sha256=sha(source/'summary.json'),source_registry_sha256=sha(source/'input_registry.json'),
              command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__)
    write(run/'metadata.json',meta);truth=np.repeat(np.arange(5),15);episodes=[];max_error=0.
    def norm(x):
        x=np.asarray(x,np.float64);z=x-x.mean(1,keepdims=True);scale=np.linalg.norm(z,axis=1,keepdims=True);assert np.isfinite(z).all() and (scale>1e-12).all();return z/scale
    for item in registry:
        assert sha(item['ctx_file'])==item['ctx_file_sha256'] and sha(item['joint_output'])==item['joint_output_sha256'];ctx=read(item['ctx_file'])
        with np.load(item['joint_output']) as z:j=z['native_logits'][25:].astype(float)
        nj=norm(j);pred={'native':j.argmax(1),'duplicate':(nj+nj).argmax(1)};np.testing.assert_array_equal(pred['native'],pred['duplicate'])
        for key in ['ctx','uniform','broken_37','broken_73','broken_109']:
            aux=np.asarray(ctx['scores'][key],float);na=norm(aux);combined=(nj+na)/2;pred[key]=combined.argmax(1)
            # Independent scalar-loop normalization, then dot/argmax; same absolute tolerance.
            reconstructed=[]
            for a,b in zip(j,aux):
                aa=[float(v)-sum(a)/5 for v in a];bb=[float(v)-sum(b)/5 for v in b];an=sum(v*v for v in aa)**.5;bn=sum(v*v for v in bb)**.5
                reconstructed.append([(x/an+y/bn)/2 for x,y in zip(aa,bb)])
            reconstructed=np.array(reconstructed);err=float(np.max(abs(reconstructed-combined)));max_error=max(max_error,err);assert err<1e-12;np.testing.assert_array_equal(reconstructed.argmax(1),pred[key])
        counts={key:int(np.sum(v==truth)) for key,v in pred.items()};counts['broken_mean']=sum(counts[k] for k in ['broken_37','broken_73','broken_109'])/3
        episodes.append(dict(task_id=item['task']['task_id'],dataset=item['task']['dataset'],correct_counts=counts,predictions={k:v.tolist() for k,v in pred.items()}))
    ds=old['config']['datasets'];rng=np.random.default_rng(83441);draws=rng.integers(0,10,(4000,4,10))
    def stat(fn):
        x=np.rint(3*np.array([[fn(e) for e in episodes if e['dataset']==d] for d in ds])).astype(np.int64);boot=np.stack([x[d][draws[:,d,:]].sum(1) for d in range(4)],1).sum(1)
        return dict(mean_pp=float(x.sum()*100/(40*225)),paired_CI95_pp=(np.percentile(boot,[2.5,97.5])*100/(40*225)).tolist(),by_dataset_pp={d:float(x[i].sum()*100/(10*225)) for i,d in enumerate(ds)})
    means={k:stat(lambda e:e['correct_counts'][k]) for k in episodes[0]['correct_counts']};deltas={k:stat(lambda e:e['correct_counts']['ctx']-e['correct_counts'][k]) for k in ['native','uniform','broken_mean']}
    # Bootstrap replay with explicit gathers and means independently of stat().
    for key,d in deltas.items():
        x=np.array([[round(3*(e['correct_counts']['ctx']-e['correct_counts'][key])) for e in episodes if e['dataset']==name] for name in ds],int)
        gathered=np.zeros(4000)
        for i in range(4):gathered+=np.take(x[i],draws[:,i,:]).mean(1)/4
        np.testing.assert_allclose(d['paired_CI95_pp'],np.quantile(gathered,[.025,.975])*100/225,atol=1e-12,rtol=0)
    g=cfg['gates_all_required'];tests={}
    for k,v in deltas.items():tests['gain_'+k]=v['mean_pp']>=(g['gain_over_native_min_pp'] if k=='native' else g['gain_over_each_uniform_and_broken_min_pp']);tests['CI_'+k]=v['paired_CI95_pp'][0]>0
    a=list(deltas['native']['by_dataset_pp'].values());tests['positive_domains']=sum(v>0 for v in a)>=g['positive_domains_vs_native_min'];tests['worst_domain']=min(a)>=g['worst_domain_vs_native_min_pp']
    result=dict(status='completed_audited',run=str(run.relative_to(ROOT)),scope=cfg['scope'],config=cfg,accuracy=means,primary_deltas=deltas,gates={k:bool(v) for k,v in tests.items()},continue_gate_met=all(tests.values()),episodes=40,query_decisions=3000,
                CPU_seconds=time.monotonic()-start,GPU_seconds=0,new_inference_forwards=0,new_neural_fits=0,audit=dict(independent_scalar_score_reconstruction=True,max_score_error=max_error,all_predictions_and_bootstraps_replayed=True,duplicate_native_predictions_exact=True),source_hashes=hashes,git_commit=meta['git_commit'])
    write(run/'episodes.json',episodes);write(run/'summary.json',result);meta.update(status='completed_audited',CPU_seconds=result['CPU_seconds'],episodes_sha256=sha(run/'episodes.json'));write(run/'metadata.json',meta);write(ROOT/'experiments/results/ctx_score_fusion_audit_20261019.json',result);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:result[k] for k in ['run','primary_deltas','continue_gate_met','CPU_seconds']}),flush=True)


if __name__=='__main__':main()
