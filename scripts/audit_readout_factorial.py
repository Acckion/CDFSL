"""Independent explicit feature/SVD readout and factorial-statistics replay."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,value):Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def processed(x):
    z=np.asarray(x,dtype=float);z=z/np.sqrt(np.einsum('nd,nd->n',z,z))[:,None];z=z-z[:25].mean(0)
    return z/np.sqrt(np.einsum('nd,nd->',z[:25],z[:25])/25)
def direction(x):
    z=np.asarray(x,dtype=float);z=z-z.mean(1)[:,None]
    return z/np.sqrt(np.einsum('nc,nc->n',z,z))[:,None]
def combine(a,b):return (direction(a)+direction(b))/2
def beta(x,lam):
    u,s,vt=np.linalg.svd(x[:25],full_matrices=False);target=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    return vt.T@((s/(s*s+lam))[:,None]*(u.T@target))
def independent_part(c,v):
    c,v=processed(c),processed(v);width=c.shape[1];design=np.concatenate([c,v],axis=1)/np.sqrt(2);out={}
    for lam in [1,2]:
        weights=beta(design,lam)
        out[f'joint{lam}_C']=(c/np.sqrt(2))@weights[:width]
        out[f'joint{lam}_V']=(v/np.sqrt(2))@weights[width:]
        out[f'separate{lam}_C']=c@beta(c,lam);out[f'separate{lam}_V']=v@beta(v,lam)
    target=np.eye(5)[np.repeat(np.arange(5),5)]-.2;yk=target@target.T
    for key,x in [('C',c),('V',v)]:
        k=x[:25]@x[:25].T;out['alignment_'+key]=float(np.vdot(k,yk)/(np.linalg.norm(k)*np.linalg.norm(yk)))
    return out
def independent_scores(parts,native):
    out={}
    for bank,p in parts.items():
        for lam in [1,2]:
            c,v=p[f'joint{lam}_C'],p[f'joint{lam}_V'];out[f'{bank}_joint{lam}_raw']=c+v+.2;out[f'{bank}_joint{lam}_unit']=combine(c,v)
        c,v=p['separate2_C'],p['separate2_V'];out[bank+'_separate_raw']=(c+v)/2+.2;out[bank+'_separate_unit']=combine(c,v)
        out[bank+'_separate_unit_lambda1']=combine(p['separate1_C'],p['separate1_V'])
        out[bank+'_swap_V']=combine(p['joint2_C'],v);out[bank+'_swap_C']=combine(c,p['joint2_V']);out[bank+'_ridge1']=p['separate1_C']+.2
    out.update(native=native,native_V1=combine(native,parts['A']['separate1_V']),native_V2=combine(native,parts['A']['separate2_V']),V_ridge1=parts['A']['separate1_V']+.2)
    return out
def differences(row):
    n=row['correct_counts'];d={}
    definitions={'fit_unit_joint1':('A_separate_unit','A_joint1_unit'),'fit_unit_joint2':('A_separate_unit','A_joint2_unit'),
                 'fit_raw_joint1':('A_separate_raw','A_joint1_raw'),'V_component_swap':('A_swap_V','A_joint2_unit'),
                 'C_component_swap':('A_swap_C','A_joint2_unit'),'normalization_joint1':('A_joint1_unit','A_joint1_raw'),
                 'normalization_joint2':('A_joint2_unit','A_joint2_raw'),'normalization_separate':('A_separate_unit','A_separate_raw'),
                 'native_head_path':('native_V1','A_separate_unit_lambda1'),'regularization_path':('A_separate_unit_lambda1','A_separate_unit'),
                 'normalization_path':('A_separate_unit','A_separate_raw'),'fitting_path':('A_separate_raw','A_joint1_raw'),
                 'original_gap':('native_V1','A_joint1_raw')}
    for key,(a,b) in definitions.items():d[key]=n[a]-n[b]
    d['adaptation_fit_difference']=d['fit_unit_joint2']-n['F0_separate_unit']+n['F0_joint2_unit']
    d['fit_by_normalization']=d['fit_unit_joint1']-d['fit_raw_joint1']
    return d


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='completed_pending_audit'
    used=m['CPU_prepare_seconds']+m['stages']['diagnosis']['elapsed_seconds'];remaining=min(120,300-used);assert remaining>0
    def timeout(*_):raise TimeoutError('Registered readout-factorial audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
        for path,h in m['parent_hashes'].items():assert sha(ROOT/path)==h
        assert sha(run/'tasks.json')==m['tasks_sha256'];tasks=read(run/'tasks.json');records=read(run/'records.json');summary=read(run/'summary.json')
        assert len(tasks)==len(records)==len(summary['episodes'])==80;source=ROOT/cfg['source_run'];maximum=0.;truth=np.repeat(np.arange(5),15)
        for task,record,row in zip(tasks,records,summary['episodes']):
            assert task['task_id']==record['task_id']==row['task_id'];assert sha(run/record['output'])==record['sha256'];assert sha(task['cached']['output'])==task['cached']['output_sha256']
            provenance=m['source_provenance'][task['dataset']];folder=ROOT/'datasets'/provenance['disk'];assert sha(folder/'novel.json')==provenance['index_sha256'];assert sha(folder/'episodes_5shot_seed0.json')==provenance['manifest_sha256']
            with np.load(task['cached']['output']) as z:a=z['adapted_F'].copy();f0=z['frozen_F'].copy();native=z['native_logits'].copy()
            with np.load(source/'features'/f"{task['task_id']}.npz") as z:v=z['V'].copy()
            parts={'A':independent_part(a,v),'F0':independent_part(f0,v)};scores=independent_scores(parts,native)
            with np.load(run/record['output']) as actual:
                for bank,p in parts.items():
                    for key,value in p.items():
                        if not isinstance(value,np.ndarray):continue
                        error=float(np.max(abs(value-actual[bank+'_component_'+key])));maximum=max(maximum,error);assert error<=1e-8
                    c,vj=p['joint2_C'],p['joint2_V'];ratio=np.linalg.norm(vj,axis=1)/(np.linalg.norm(c,axis=1)+np.linalg.norm(vj,axis=1))
                    geom=dict(support_C_label_kernel_alignment=p['alignment_C'],support_V_label_kernel_alignment=p['alignment_V'],
                              V_norm_fraction_support=float(ratio[:25].mean()),V_norm_fraction_query=float(ratio[25:].mean()),
                              V_joint_separate_direction_cosine_query=float(np.mean(np.einsum('nc,nc->n',direction(vj[25:]),direction(p['separate2_V'][25:])))))
                    for key,value in geom.items():assert abs(value-row['geometry'][bank][key])<=1e-8
                for key,value in scores.items():
                    error=float(np.max(abs(value-actual[key])));maximum=max(maximum,error);assert error<=1e-8
                    pred=value[25:].argmax(1);assert pred.tolist()==row['predictions'][key];assert int(sum(pred==truth))==row['correct_counts'][key]
                with np.load(source/'scores'/f"{task['task_id']}.npz") as old,np.load(ROOT/cfg['interaction_run']/'outputs'/f"{task['task_id']}.npz") as previous:
                    np.testing.assert_allclose(actual['native_V1'][25:],old['J_V_ridge'],atol=1e-9,rtol=0)
                    np.testing.assert_allclose(actual['A_joint1_raw'][25:],previous['ADD'],atol=1e-9,rtol=0)
            d=differences(row);assert d['original_gap']==sum(d[k] for k in ['native_head_path','regularization_path','normalization_path','fitting_path'])
        rows=[r for r in summary['episodes'] if r['episode_id'] in cfg['analysis_episode_ids']];assert len(rows)==72
        draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,18,(4000,4,18))
        def check(obj,fn):
            a=np.array([[fn(r) for r in rows if r['dataset']==d] for d in cfg['datasets']],int)
            boot=np.stack([a[i][draws[:,i]].sum(1) for i in range(4)],1).sum(1)*100/5400
            assert abs(obj['mean_pp']-a.sum()*100/5400)<=1e-12
            np.testing.assert_allclose(obj['CI95_pp'],np.quantile(boot,[.025,.975]),atol=1e-12,rtol=0)
            assert obj['by_dataset_pp']=={d:float(a[i].sum()*100/1350) for i,d in enumerate(cfg['datasets'])}
        for key,obj in summary['accuracy'].items():check(obj,lambda r:r['correct_counts'][key])
        for key,obj in summary['contrasts'].items():check(obj,lambda r:differences(r)[key])
        for key,obj in summary['primary_deltas'].items():check(obj,lambda r:r['correct_counts'][cfg['primary']]-r['correct_counts'][key])
        for bank,values in summary['mean_geometry'].items():
            for key,value in values.items():assert abs(value-np.mean([r['geometry'][bank][key] for r in rows]))<=1e-12
        mechanism={};g=cfg['mechanism_gates']
        for key,threshold in [('fit_unit_joint1',g['separate_minus_joint1_and_joint2_unit_min_pp']),('fit_unit_joint2',g['separate_minus_joint1_and_joint2_unit_min_pp']),('adaptation_fit_difference',g['adaptation_difference_of_differences_joint2_min_pp']),('V_component_swap',g['V_component_swap_joint2_gain_min_pp'])]:
            obj=summary['contrasts'][key];mechanism['gain_'+key]=obj['mean_pp']>=threshold;mechanism['CI_'+key]=obj['CI95_pp'][0]>0
        tests={};g=cfg['utility_gates']
        for ref,obj in summary['primary_deltas'].items():
            threshold=g['primary_minus_native_min_pp'] if ref=='native' else g['primary_minus_old_native_V1_and_same_heads_lambda1_min_pp'];tests['gain_'+ref]=obj['mean_pp']>=threshold;tests['CI_'+ref]=obj['CI95_pp'][0]>0
        values=list(summary['primary_deltas']['native']['by_dataset_pp'].values());tests['positive_domains']=sum(v>0 for v in values)>=g['positive_domains_vs_native_min'];tests['worst_domain']=min(values)>=g['worst_domain_vs_native_min_pp']
        assert mechanism==summary['mechanism_gates'] and tests==summary['utility_gates'];assert all(mechanism.values())==summary['mechanism_passed'] and all(tests.values())==summary['utility_passed'];assert (all(mechanism.values()) and all(tests.values()))==summary['continue_gate_met']
        assert read(run/'smoke.json')['status']=='passed'
        result=dict(status='passed',CPU_seconds=time.monotonic()-start,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],
                    independent_primal_SVD_components_max_error=maximum,all80_factorial_predictions_and_components_verified=True,
                    archived_controls_geometry_telescoping_and_CIs_verified=True,baseline_preserved=True,GPU_seconds=0)
        assert used+result['CPU_seconds']<=300;write(run/'audit.json',result);m.update(status='completed_audited',audit=result);write(run/'metadata.json',m)
        summary.update(status='completed_audited',audit=result,source_hashes=m['source_hashes'],git_commit=m['git_commit'],source_provenance=m['source_provenance']);write(run/'summary.json',summary)
        curated=copy.deepcopy(summary)
        for row in curated['episodes']:row.pop('predictions')
        curated['full_prediction_record']=str(run/'summary.json');write(ROOT/'experiments/results/readout_factorial_20261019.json',curated);print(json.dumps(result),flush=True)
    except BaseException as error:
        write(run/'audit_failure.json',dict(type=type(error).__name__,message=str(error),CPU_seconds=time.monotonic()-start));raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);audit(parser.parse_args().run.resolve())
