"""Archived prediction-only complementarity with paired, same-CTX controls."""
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
    start=time.monotonic();config=ROOT/'experiments/configs/ctx_joint_complementarity.json';cfg=read(config)
    def timeout(*_):raise TimeoutError('Fixed120second CPU total budget')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,120)
    cr=ROOT/cfg['ctx_run'];jr=ROOT/cfg['joint_run'];cm=read(cr/'metadata.json');jm=read(jr/'metadata.json')
    assert cm['status']=='completed' and cm['model_state_unchanged'] and not cm['target_training'] and not cm['query_adaptation'] and read(jr/'audit.json')['status']=='passed'
    original=[json.loads(line) for line in (jr/'full_conditions.jsonl').read_text().splitlines()];cached={v['task_id']:v for v in original};images=read(jr/'images.json')
    tasks=[t for t in read(jr/'tasks.json') if t['episode_id'] in cfg['episode_ids']];assert len(tasks)==40
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_ctx_joint_complementarity');run.mkdir()
    hashes={}
    for path in [str(config.relative_to(ROOT)),'scripts/diagnose_ctx_joint_complementarity.py','scripts/audit_ctx_joint_complementarity.py']:
        hashes[path]=sha(ROOT/path);shutil.copy2(ROOT/path,run/Path(path).name)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    meta=dict(status='registered',config=cfg,command=[sys.executable,*sys.argv],source_hashes=hashes,source_metadata_sha256={'ctx':sha(cr/'metadata.json'),'joint':sha(jr/'metadata.json')},joint_audit_sha256=sha(jr/'audit.json'),joint_registry_sha256=sha(jr/'images.json'),
              git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),imported_source_sha256=jm['imported_source_sha256'],python=sys.version,numpy=np.__version__,new_inference_forwards=0,new_neural_fits=0,GPU_seconds=0)
    write(run/'metadata.json',meta);episodes=[];registry=[];truth=np.repeat(np.arange(5),15);checked=set()
    for task in tasks:
        row=cached[task['task_id']];file=cr/f"{task['disk']}_5shot_episode{task['episode_id']}.json";ctx=read(file)
        assert ctx['dataset']==task['dataset'] and ctx['shot']==5 and ctx['episode_id']==task['episode_id'] and ctx['assignments']==task['assignments']
        ids=[i for group in task['assignments']['query'] for i in group];assert ids==ctx['evaluated_query_ids'] and len(ids)==75
        prov=jm['sources'][task['dataset']];folder=ROOT/'datasets'/prov['disk'];assert sha(folder/'novel.json')==ctx['index_sha256']==prov['index_sha256'] and sha(folder/'episodes_5shot_seed0.json')==ctx['manifest_sha256']==prov['manifest_sha256']
        assert set(ctx['selected_image_sha256'])=={images[k]['path'] for k in task['image_keys']}
        for key in task['image_keys']:
            item=images[key];assert ctx['selected_image_sha256'][item['path']]==item['sha256']
            if key not in checked:assert sha(item['path'])==item['sha256'];checked.add(key)
        for key in ['output','adapters']:assert sha(row[key])==row[key+'_sha256']
        with np.load(row['output']) as z:j=z['native_logits'][25:].argmax(1)
        predictions={'joint':j};correct={'joint':j==truth}
        for key in ['ctx','uniform','broken_37','broken_73','broken_109']:
            score=np.asarray(ctx['scores'][key],float);assert score.shape==(75,5) and np.isfinite(score).all();predictions[key]=score.argmax(1);correct[key]=predictions[key]==truth
            assert predictions[key].tolist()==ctx['metrics'][key]['predicted_class_rows']
        counts={}
        for key,v in correct.items():
            counts[key]=dict(correct=int(v.sum()),corrections=int(np.sum(~correct['joint']&v)),harms=int(np.sum(correct['joint']&~v)),oracle_correct=int(np.sum(correct['joint']|v)))
        counts['broken_mean']={key:sum(counts[b][key] for b in ['broken_37','broken_73','broken_109'])/3 for key in ['correct','corrections','harms','oracle_correct']}
        episodes.append(dict(task_id=task['task_id'],dataset=task['dataset'],episode_id=task['episode_id'],counts=counts,
                             ctx_corrects_joint_and_uniform_wrong=int(np.sum(~correct['joint']&correct['ctx']&~correct['uniform'])),uniform_corrects_joint_and_ctx_wrong=int(np.sum(~correct['joint']&correct['uniform']&~correct['ctx'])),
                             predictions={k:v.tolist() for k,v in predictions.items()}))
        registry.append(dict(task=task,ctx_file=str(file),ctx_file_sha256=sha(file),joint_output=row['output'],joint_output_sha256=row['output_sha256'],joint_adapters=row['adapters'],joint_adapters_sha256=row['adapters_sha256']))
    write(run/'input_registry.json',registry);write(run/'episodes.json',episodes)
    rng=np.random.default_rng(83440);draws=rng.integers(0,10,(4000,4,10));ds=cfg['datasets']
    def stats(fn):
        # Three-scaled integer counts retain exact mean-shift controls.
        x=np.rint(3*np.array([[fn(e) for e in episodes if e['dataset']==d] for d in ds])).astype(np.int64);boot=np.stack([x[i][draws[:,i,:]].mean(1) for i in range(4)],1).mean(1)
        return dict(mean_pp=float(x.mean()*100/225),paired_CI95_pp=(np.quantile(boot,[.025,.975])*100/225).tolist(),by_dataset_pp={d:float(x[i].mean()*100/225) for i,d in enumerate(ds)})
    metrics={key:{field:stats(lambda e:e['counts'][key][field]) for field in ['correct','corrections','harms','oracle_correct']} for key in episodes[0]['counts']}
    advantages={key:stats(lambda e:e['counts']['ctx']['corrections']-e['counts'][key]['corrections']) for key in ['uniform','broken_mean']}
    g=cfg['gates_all_required'];tests=dict(oracle_potential=metrics['ctx']['corrections']['mean_pp']>=g['CTX_oracle_correction_potential_min_pp'],gain_uniform=advantages['uniform']['mean_pp']>=g['CTX_minus_uniform_oracle_potential_min_pp'],gain_broken=advantages['broken_mean']['mean_pp']>=g['CTX_minus_broken_mean_oracle_potential_min_pp'],CI_uniform=advantages['uniform']['paired_CI95_pp'][0]>0,CI_broken=advantages['broken_mean']['paired_CI95_pp'][0]>0,positive_domains=sum(v>0 for v in advantages['uniform']['by_dataset_pp'].values())>=g['minimum_positive_domains_over_uniform'])
    result=dict(status='pending_independent_audit',run=str(run.relative_to(ROOT)),config=cfg,metrics=metrics,additional_oracle_potential=advantages,gates={k:bool(v) for k,v in tests.items()},continue_gate_met=all(tests.values()),episodes=40,query_decisions=3000,unique_image_hashes_verified=len(checked),
                scope=cfg['scope'],no_fusion_or_model_fitted=True,query_labels_used_only_for_archived_outcome_scoring=True,CPU_seconds=time.monotonic()-start,GPU_seconds=0)
    meta.update(status='completed_pending_audit',CPU_seconds=result['CPU_seconds'],input_registry_sha256=sha(run/'input_registry.json'),episodes_sha256=sha(run/'episodes.json'));write(run/'metadata.json',meta);write(run/'summary.json',result);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:result[k] for k in ['run','additional_oracle_potential','gates','continue_gate_met','CPU_seconds']}),flush=True)


if __name__=='__main__':main()
