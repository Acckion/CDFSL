"""Independent native-GPU arithmetic replay plus CPU metrics/gates; keeps original CPU audit failure."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
import torch
import compare_adaptation as base

ROOT=base.ROOT
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];amend=read(run/'audit_policy_amendment.json');assert base.sha256(__file__)==amend['auditor_v2_sha256'];spent=sum(x['seconds'] for x in m['stages'].values())+m['prior_GPU_seconds'];budget=min(cfg['budget']['CPU_summary_audit_max_seconds'],int(cfg['budget']['GPU_total_seconds_max']-spent));assert budget>0
    def timeout(*_):raise TimeoutError('Registered CPU summary/audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(budget)
    try:
        assert m['stages']['smoke']['status']==m['stages']['full']['status']=='completed'
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3;torch.cuda.reset_peak_memory_stats()
        assert sum(s['seconds'] for s in m['stages'].values())+m['prior_GPU_seconds']<=cfg['budget']['GPU_total_seconds_max']
        assert base.sha256(run/'tasks.json')==m['tasks_sha256'] and base.sha256(run/'images.json')==m['images_sha256']
        for f,h in m['source_hashes'].items():assert base.sha256(ROOT/f)==h==base.sha256(run/Path(f).name)
        for f,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/f)==h
        parent=ROOT/cfg['parent'];assert base.sha256(parent/'metadata.json')==m['parent_metadata_sha256'] and base.sha256(parent/'audit.json')==m['parent_audit_sha256']
        records=list(map(json.loads,(run/'full_tasks.jsonl').read_text().splitlines()));tasks=read(run/'tasks.json');per=read(run/'per_episode.json');s=read(run/'summary.json');assert len(records)==len(tasks)==len(per)==80
        ds=list(cfg['datasets']);views=['base','generic','domain','wrong_domain'];rows=[];max_logit_error=0.;max_gram_error=0.;agreement={'native':[0,0],'initial':[0,0]}
        def independent_ridge(x):
            x=np.asarray(x,np.float64);mean=x[:25].mean(0);a=x[:25]-mean;b=x-mean;y=np.repeat(np.eye(5),5,axis=0);ym=y.mean(0)
            # Explicit centered feature construction, independent of parent kernel centering.
            return b@a.T@np.linalg.solve(a@a.T+np.eye(25),y-ym)+ym
        def gram(z):
            a=z.astype(np.float64);a/=np.linalg.norm(a,axis=1,keepdims=True);a-=a.mean(0);a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12);return a@a.T
        for i,(t,r,p) in enumerate(zip(tasks,records,per)):
            assert t['task_id']==r['task_id']==p['task_id'];old=t['cached']
            for key in ['output','adapters']:assert base.sha256(old[key])==old[key+'_sha256']
            for key in ['scores','texts','raw_features']:assert base.sha256(r[key])==r[key+'_sha256']
            d=t['dataset'];nextd=ds[(ds.index(d)+1)%4]
            expected={v:[cfg['prompts'][v].format(**{'class':c.replace('_',' '),'domain':cfg['domain_words'][d],'next_domain':cfg['domain_words'][nextd]}) for c in t['class_names']] for v in views};assert t['prompts']==expected
            assert len(set(t['image_keys']))==100 and r['checks']['no_new_training'] and not r['checks']['query_labels_passed_to_model']
            assert r['peak_GPU_reserved_bytes']<=cfg['budget']['gpu_memory_limit_gib']*1024**3
            with np.load(old['output']) as c,np.load(r['scores']) as z,np.load(r['texts']) as ts,np.load(r['raw_features']) as rf:
                assert len(ts.files)==8 and len(z.files)==20
                for f,ck in [('F0','frozen_F'),('Ft','adapted_F')]:
                    image=torch.from_numpy(rf[f]).cuda();assert image.shape==(100,512) and image.dtype==torch.float16
                    for state in ['T0','Tt']:
                        for v in views:
                            raw=torch.from_numpy(ts[state+'_'+v]).cuda();text=raw/raw.norm(dim=-1,keepdim=True)
                            pieces=[]
                            for chunk in image.split(10):
                                normalized=chunk/chunk.norm(dim=-1,keepdim=True);scaled=torch.mul(normalized,4);pieces.append(torch.mm(scaled,text.t()))
                            score=torch.cat(pieces).float().cpu().numpy();key=f+'_'+state+'_'+v
                            err=float(np.abs(score-z[key]).max());max_logit_error=max(max_logit_error,err)
                            # Replay original backend exactly, rather than relaxing failed CPU tolerance.
                            np.testing.assert_array_equal(score,z[key])
                for k in ['native','initial']:np.testing.assert_array_equal(c[k+'_logits'],z[k])
                np.testing.assert_array_equal(z['F0_T0_base'],c['initial_logits']);np.testing.assert_array_equal(z['Ft_Tt_base'],c['native_logits'])
                for k,ck in [('F0_ridge','frozen_F'),('Ft_ridge','adapted_F')]:np.testing.assert_allclose(independent_ridge(c[ck]),z[k],rtol=0,atol=2e-12)
                for state in ['T0','Tt']:
                    for v in views[1:]:
                        off=~np.eye(5,dtype=bool);g=float(np.sqrt(np.mean(np.square(gram(ts[state+'_base'])-gram(ts[state+'_'+v]))[off])))
                        max_gram_error=max(max_gram_error,abs(g-r['text_gram_change'][state][v]));assert abs(g-r['text_gram_change'][state][v])<2e-12
                for key,ref in [('F0_T0_base','initial'),('Ft_Tt_base','native')]:agreement[ref][0]+=int((z[key].argmax(1)==c[ref+'_logits'].argmax(1)).sum());agreement[ref][1]+=100
                acc={k:float((z[k][25:].argmax(1)==np.repeat(np.arange(5),15)).mean()) for k in z.files};assert acc==p['accuracy'];rows.append((d,acc))
        assert min(n/total for n,total in agreement.values())>=cfg['technical']['base_prediction_agreement_with_cached_native_and_initial_min']
        rng=np.random.default_rng(cfg['statistics']['bootstrap_seed']);draws=rng.integers(0,20,(cfg['statistics']['bootstrap_resamples'],4,20))
        def stats(fn):
            a=np.array([[fn(acc) for d,acc in rows if d==domain] for domain in ds]);assert a.shape==(4,20)
            boot=np.zeros(len(draws))
            for j in range(4):boot+=np.take(a[j],draws[:,j]).sum(1)/80
            return dict(mean_pp=float(a.sum()/80),paired_CI95_pp=np.percentile(boot,[2.5,97.5]).tolist(),by_dataset_pp={d:float(a[j].sum()/20) for j,d in enumerate(ds)})
        def compare(a,b):
            np.testing.assert_allclose(a['mean_pp'],b['mean_pp'],rtol=0,atol=1e-10);np.testing.assert_allclose(a['paired_CI95_pp'],b['paired_CI95_pp'],rtol=0,atol=1e-10)
            for d in ds:assert abs(a['by_dataset_pp'][d]-b['by_dataset_pp'][d])<1e-10
        for key in s['accuracy']:compare(stats(lambda a:100*a[key]),s['accuracy'][key])
        primary='Ft_Tt_domain';g=cfg['utility_gates_all_required'];gates={}
        for key in ['Ft_Tt_base','native','Ft_Tt_generic','Ft_Tt_wrong_domain']:
            r=stats(lambda a:100*(a[primary]-a[key]));compare(r,s['primary_deltas'][key]);threshold=g['minimum_gain_over_base_and_native_pp'] if key in ['Ft_Tt_base','native'] else g['minimum_gain_over_generic_and_wrong_domain_pp']
            gates['gain_'+key]=r['mean_pp']>=threshold;gates['CI_'+key]=r['paired_CI95_pp'][0]>0
        vals=list(s['primary_deltas']['Ft_Tt_base']['by_dataset_pp'].values());gates['positive_domains']=sum(x>0 for x in vals)>=3;gates['worst_domain']=min(vals)>=-.5
        assert gates==s['utility_gates'] and all(gates.values())==s['utility_gate_passed']
        frag=stats(lambda a:100*((a['Ft_Tt_base']-a['Ft_Tt_generic'])-(a['F0_T0_base']-a['F0_T0_generic'])));compare(frag,s['secondary_excess_generic_penalty'])
        fg=dict(mean=frag['mean_pp']>=3,CI=frag['paired_CI95_pp'][0]>0,positive_domains=sum(x>0 for x in frag['by_dataset_pp'].values())>=3);assert fg==s['secondary_fragility_gates'] and all(fg.values())==s['secondary_interesting_portability_signal']
        elapsed=time.monotonic()-start;assert elapsed+s['CPU_summary_seconds']<budget
        assert elapsed+spent<=cfg['budget']['GPU_total_seconds_max']
        audit=dict(status='passed',episodes=80,independent_logits_ridge_metrics_gates=True,max_logit_error=max_logit_error,max_text_gram_error=max_gram_error,base_prediction_agreement={k:n/total for k,(n,total) in agreement.items()},source_data_and_code_hashes_verified=True,GPU_audit_wall_seconds=elapsed,CPU_metrics_and_native_GPU_logits_separated=True,all1600_saved_condition_logits_replayed_bitexact=True,peak_GPU_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),original_CPU_audit_failure_preserved=True)
        write(run/'audit.json',audit);m['stages']['audit_v2']={'status':'completed','seconds':elapsed,'command':[sys.executable,*sys.argv],'GPU_name':torch.cuda.get_device_name(),'CUDA_build':torch.version.cuda,'peak_GPU_reserved_bytes':torch.cuda.max_memory_reserved()};m['status']='completed_audited';write(run/'metadata.json',m)
        curated=dict(study=cfg['study'],run=str(run.relative_to(ROOT)),summary=s,audit=audit,config=cfg,git_commit=m['git_commit'],GPU_seconds=sum(r['seconds'] for r in m['stages'].values())+m['prior_GPU_seconds'],next_step_not_selected_from_secondary=True,audit_policy_amendment=amend)
        write(ROOT/'experiments/results/semantic_context_portability_20261019.json',curated);print(json.dumps(audit),flush=True)
    finally:signal.alarm(0)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args();main(a.run.resolve())
