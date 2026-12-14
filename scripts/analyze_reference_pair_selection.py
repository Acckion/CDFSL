"""CPU-only fixed reference-pair selection diagnostic; no query-label fitting."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from reference_pair_selection import infer,numerical_checks

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def main():
    start=time.monotonic();checks=numerical_checks();cfg=read(ROOT/'experiments/configs/reference_pair_selection.json')
    dev=read(ROOT/cfg['development_result']);rep=read(ROOT/cfg['mechanism_replication_result']);assert dev['audit']['status']=='passed' and rep['continue_gate_met']
    source=ROOT/cfg['frozen_feature_source'];assert read(source/'audit.json')['status']=='passed'
    cached={r['task_id']:r for r in [json.loads(l) for l in (source/'full_conditions.jsonl').read_text().splitlines()]}
    oldrun=Path(dev['run']);tasks={t['task_id']:t for t in read(oldrun/'tasks.json')}
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_reference_pair_selection');run.mkdir(exist_ok=False)
    hashes={}
    for p in ['scripts/reference_pair_selection.py','scripts/analyze_reference_pair_selection.py','experiments/configs/reference_pair_selection.json']:
        hashes[p]=sha(ROOT/p);shutil.copy2(ROOT/p,run/Path(p).name)
    meta={'status':'frozen_before_candidate_classification','config':cfg,'source_hashes':hashes,'command':[sys.executable,*sys.argv],
          'development_result_sha256':sha(ROOT/cfg['development_result']),'mechanism_replication_result_sha256':sha(ROOT/cfg['mechanism_replication_result']),
          'source_metadata_sha256':sha(source/'metadata.json'),'python':sys.version,'numpy':np.__version__,
          'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'numerical_checks':checks}
    write(run/'metadata.json',meta)
    (run/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT));(run/'git.diff').write_bytes(subprocess.check_output(['git','diff','--no-ext-diff'],cwd=ROOT))
    truth=np.repeat(np.arange(5),15);episodes=[]
    for e in dev['episodes']:
        t=tasks[e['task_id']];row=cached[e['task_id']];assert sha(row['output'])==row['output_sha256']
        p=oldrun/(e['task_id']+'_scores.npz');assert sha(p)==e['scores_sha256']
        with np.load(row['output']) as f:z=f['frozen_F'].astype(float)
        np.testing.assert_allclose(np.linalg.norm(z,axis=1),1,atol=2e-6,rtol=0)
        with np.load(p) as f:sub,full=f['subset_logits'].astype(float),f['full_logits'].astype(float)
        kept=np.zeros((3,25),bool)
        for i,old in enumerate(t['fold_rows']):
            assert old['fold']==i and old['training_support_indices']==[j for j in range(25) if j%5!=i]
            kept[i,old['training_support_indices']]=True
        result=infer(z,sub,full,kept);pred=result.pop('predictions')
        metric={name:float(100*np.mean(v==truth)) for name,v in pred.items()}
        a,b=result['pair'][:,0],result['pair'][:,1];random_correct=np.where(truth==a,result['random_A_probability'],np.where(truth==b,1-result['random_A_probability'],0))
        metric['random_count_expected']=float(100*random_correct.mean())
        np.testing.assert_allclose(metric['full_seed0'],e['accuracy']['full_seed0'],atol=1e-10,rtol=0)
        np.testing.assert_allclose(metric['uniform_subsets'],e['accuracy']['primary'],atol=1e-10,rtol=0)
        out=run/(e['task_id']+'.npz');np.savez_compressed(out,**result,**{'prediction_'+k:v for k,v in pred.items()},random_expected_correct=random_correct,retained=kept)
        episodes.append({'task_id':e['task_id'],'dataset':e['dataset'],'accuracy':metric,'output_sha256':sha(out),
                         'source_scores_sha256':e['scores_sha256'],'source_frozen_features_sha256':row['output_sha256'],
                         'selection_count_histogram':np.bincount(result['selected_count'],minlength=4).tolist(),
                         'top2_contains_true_class_pct':float(100*np.mean(np.any(result['pair']==truth[:,None],axis=1)))})
    rng=np.random.default_rng(2090);groups={};draws={}
    for d in cfg['datasets']:
        ids=np.array([i for i,e in enumerate(episodes) if e['dataset']==d]);assert len(ids)==2
        groups[d]=ids;draws[d]=rng.choice(ids,(4000,2),replace=True)
    groups['macro']=np.arange(8);draws['macro']=np.hstack(list(draws.values()))
    def stat(x):
        x=np.asarray(x);return {d:{'mean':round(float(x[ids].mean()),12),'paired95':np.round(np.quantile(x[draws[d]].mean(1),[.025,.975]),12).tolist()} for d,ids in groups.items()}
    stats={k:stat([e['accuracy'][k] for e in episodes]) for k in episodes[0]['accuracy']}
    refs=['full_seed0','full_seed_ensemble',*cfg['strong_controls']]
    comp={k:stat([e['accuracy']['primary']-e['accuracy'][k] for e in episodes]) for k in refs};gates={}
    for k in refs:
        v=comp[k]['macro'];gates['beats_'+k]=v['mean']>=(1 if k in ['full_seed0','full_seed_ensemble'] else .5) and v['paired95'][0]>0
    gates['positive_domains']=sum(comp['full_seed0'][d]['mean']>0 for d in cfg['datasets'])>=2
    gates['worst_domain']=min(comp['full_seed0'][d]['mean'] for d in cfg['datasets'])>=-1
    seconds=time.monotonic()-start;assert seconds<60
    r={'status':'summarized_development_only','run':str(run),'config':cfg,'episodes':episodes,'statistics':stats,'comparisons':comp,
       'gate_components':{k:bool(v) for k,v in gates.items()},'continue_gate_met':bool(all(gates.values())),
       'CPU_seconds':seconds,'GPU_seconds':0,'new_network_fits':0,'numerical_checks':checks,'query_label_tuning':False}
    write(run/'results.json',r);write(ROOT/'experiments/results/reference_pair_selection_20261019.json',r)
    names=['full_seed0','full_seed_ensemble','uniform_subsets','primary','uniform_pair','random_count_expected','confidence_count','pair_nearest','full_seed_pair_nearest','independent_references','farthest_references']
    table=['| 数据集 | '+' | '.join(names)+' |','|---|'+'---:|'*len(names)]
    for d in [*cfg['datasets'],'macro']:table.append('| '+d+' | '+' | '.join(f"{stats[k][d]['mean']:.2f}" for k in names)+' |')
    (run/'table.md').write_text('\n'.join(table)+'\n');print(json.dumps({'gate':r['continue_gate_met'],'components':gates,'macro':{k:v['macro'] for k,v in stats.items()},'run':str(run),'CPU_seconds':seconds},ensure_ascii=False))


if __name__=='__main__':main()
