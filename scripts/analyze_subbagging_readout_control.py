"""Fixed-encoder support subset heads, with independent primal SVD replay."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def ridge(z,fit):
    x=z[fit];mean=x.mean(0);y=np.eye(5)[fit//5];ym=y.mean(0);xc=x-mean
    beta=np.linalg.solve(xc@xc.T+np.eye(len(fit)),y-ym)
    scores=(z-mean)@xc.T@beta+ym
    u,s,vt=np.linalg.svd(xc,full_matrices=False)
    primal=(vt.T*(s/(s*s+1)))@u.T@(y-ym)
    independent=(z-mean)@primal+ym
    error=float(abs(scores-independent).max());assert error<1e-10
    return scores,error


def probability(x):
    v=np.exp(x-x.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)


def main():
    start=time.monotonic();cp=ROOT/'experiments/configs/support_subbagging_readout_control.json';cfg=read(cp)
    source=ROOT/cfg['source_run'];assert read(source/'audit.json')['status']=='passed'
    dev=read(ROOT/cfg['development_result']);assert dev['audit']['status']=='passed'
    tasks=[t for t in read(source/'tasks.json') if t['episode_id'] in cfg['episode_ids']]
    old={r['task_id']:r for r in [json.loads(l) for l in (source/'full_conditions.jsonl').read_text().splitlines()]}
    assert len(tasks)==8
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_subbagging_readout_control');run.mkdir(exist_ok=False)
    shutil.copy2(__file__,run/Path(__file__).name);shutil.copy2(cp,run/cp.name)
    srcmeta=read(source/'metadata.json');meta={'config':cfg,'command':[sys.executable,*sys.argv],
         'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
         'python':sys.version,'numpy':np.__version__,'source_metadata_sha256':sha(source/'metadata.json'),
         'development_result_sha256':sha(ROOT/cfg['development_result']),'script_sha256':sha(__file__),'sources':srcmeta['sources'],
         'imported_source_sha256':srcmeta['imported_source_sha256'],'CLIP_weights_sha256':srcmeta['config']['weights_sha256']}
    write(run/'metadata.json',meta)
    (run/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
    (run/'git.diff').write_bytes(subprocess.check_output(['git','diff','--no-ext-diff'],cwd=ROOT))
    for name,h in meta['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/name)==h
    for p in meta['sources'].values():
        folder=ROOT/'datasets'/p['disk'];assert sha(folder/'novel.json')==p['index_sha256']
        assert sha(folder/'episodes_5shot_seed0.json')==p['manifest_sha256']
    query_y=np.repeat(np.arange(5),15);support=np.arange(25);episodes=[];maxerror=0.
    for t in tasks:
        row=old[t['task_id']];assert sha(row['output'])==row['output_sha256']
        with np.load(row['output']) as f:
            reps={'adapted_F':f['adapted_F'].astype(float),'frozen_F':f['frozen_F'].astype(float),
                  'frozen_B':np.concatenate([f['frozen_'+k].astype(float) for k in ['F','H','I','P8','P12']],1)/np.sqrt(5)}
        scores={};metric={}
        for name,z in reps.items():
            whole,error=ridge(z,support);maxerror=max(maxerror,error);scores[name+'_full']=whole[25:]
            members=[]
            for fold in cfg['folds']:
                fit=support[support%5!=fold];pred,error=ridge(z,fit);maxerror=max(maxerror,error)
                scores[name+f'_fold{fold}']=pred[25:];members.append(probability(pred[25:]))
            scores[name+'_ensemble']=np.mean(members,0)
            full_acc=float(100*np.mean(whole[25:].argmax(1)==query_y))
            ens_acc=float(100*np.mean(scores[name+'_ensemble'].argmax(1)==query_y))
            metric[name]={'full_accuracy':full_acc,'ensemble_accuracy':ens_acc,'gain_pp':ens_acc-full_acc,
                          'mean_member_accuracy':float(100*np.mean([np.mean(p.argmax(1)==query_y) for p in members]))}
        path=run/(t['task_id']+'.npz');np.savez_compressed(path,**scores)
        episodes.append({'task_id':t['task_id'],'dataset':t['dataset'],'source_output_sha256':row['output_sha256'],
                         'scores_sha256':sha(path),'metrics':metric})
    domains=list(dict.fromkeys(t['dataset'] for t in tasks));summary={}
    for d in [*domains,'macro']:
        es=[e for e in episodes if d=='macro' or e['dataset']==d]
        summary[d]={name:{k:float(np.mean([e['metrics'][name][k] for e in es])) for k in es[0]['metrics'][name]} for name in cfg['representations']}
    seconds=time.monotonic()-start;assert seconds<60
    r={'status':'completed_descriptive_control','run':str(run),'config':cfg,'episodes':episodes,'summary':summary,
       'independent_primal_SVD_max_error':maxerror,'CPU_seconds':seconds,'GPU_seconds':0,'new_network_fits':0,
       'query_label_tuning':False,'interpretation_limit':'No unique encoder-causality claim: ridge classifier and native text classifier differ.'}
    write(run/'results.json',r);write(ROOT/'experiments/results/support_subbagging_readout_control_20261019.json',r)
    table=['| 数据集 | 适配F 全头 | 适配F 子集头 | 冻结F 全头 | 冻结F 子集头 | 冻结B 全头 | 冻结B 子集头 |','|---|---:|---:|---:|---:|---:|---:|']
    for d,v in summary.items():table.append('| '+d+' | '+' | '.join(f"{v[name][k]:.2f}" for name in cfg['representations'] for k in ['full_accuracy','ensemble_accuracy'])+' |')
    (run/'table.md').write_text('\n'.join(table)+'\n')
    print(json.dumps({'macro':summary['macro'],'independent_SVD_error':maxerror,'CPU_seconds':seconds,'run':str(run)},ensure_ascii=False))


if __name__=='__main__':main()
