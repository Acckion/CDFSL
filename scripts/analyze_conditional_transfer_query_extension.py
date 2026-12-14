"""Prespecified descriptive support-to-query conditional-function extension."""
import argparse
import math
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
from run_kd_readout_replication import read,write,sha,timer


def logsoftmax(z):
    z=np.asarray(z,np.float64)
    z=z-z.max(-1,keepdims=True)
    return z-np.log(np.exp(z).sum(-1,keepdims=True))


def main(run):
    started=time.monotonic();timer(60)
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    meta=read(run/'metadata.json')
    assert meta['status']=='completed_audited' and sha(run/'audit.json')==meta['audit_sha256']
    registration=read(run/'query_extension_registration.json')
    assert registration['formal_fits_completed']==0 and not registration['new_query_outcomes_opened']
    inputs={r['task_id']:r for r in registration['inputs']}
    tasks=read(run/'tasks.json')
    archive=read(run/'archived_conditions.json')
    targets=np.load(run/'teacher_targets.npz')
    rows={(r['task_id'],r['condition']):r for r in [__import__('json').loads(s) for s in (run/'full_conditions.jsonl').read_text().splitlines()]}
    names=['native','RAW_full','RAW_flat',*meta['config']['conditions']]
    y=np.arange(75)//15; mask=np.eye(5,dtype=bool)[y]
    episodes=[]; errors=[]; paths=[]
    for task in tasks:
        tid=task['task_id'];item=inputs[tid]
        assert sha(item['path'])==item['sha256']
        with np.load(item['path']) as f:teacher=f['folds4'].copy()*4
        assert teacher.shape==(5,100,5)
        # Verify held support functions exactly produce the archived raw target.
        st=np.empty((25,5))
        for fold in range(5):
            held=np.arange(5)*5+fold
            st[held]=np.exp(logsoftmax(teacher[fold,held]))
        np.testing.assert_allclose(st,targets[tid+'__TPKD_direction'],atol=2e-13,rtol=0)
        tw=teacher[:,25:][:,~mask].reshape(5,75,4)
        logq=logsoftmax(tw);q=np.exp(logq)
        em={}
        for c in names:
            if c=='native':
                path=Path(task['cached']['output']);key='native_logits'
            elif c in meta['config']['conditions']:
                path=run/rows[tid,c]['output'];key='logits'
            else:
                r=archive[tid+'__'+c];path=Path(r['run'])/r['output'];key='logits'
            paths.append({'task_id':tid,'condition':c,'path':str(path),'sha256':sha(path)})
            with np.load(path) as z:scores=z[key][25:].astype(float)
            sw=scores[~mask].reshape(75,4);logr=logsoftmax(sw)
            kl=np.sum(q*(logq-logr[None]),axis=2)
            scalar=[]
            for fold in range(5):
                for i in range(75):
                    a=tw[fold,i].tolist();b=sw[i].tolist()
                    lza=max(a)+math.log(sum(math.exp(v-max(a)) for v in a))
                    lzb=max(b)+math.log(sum(math.exp(v-max(b)) for v in b))
                    scalar.append(sum(math.exp(v-lza)*((v-lza)-(w-lzb)) for v,w in zip(a,b)))
            errors.append(abs(float(kl.mean())-sum(scalar)/len(scalar)))
            centered_t=tw-tw.mean(2,keepdims=True)
            centered_s=sw-sw.mean(1,keepdims=True)
            full_logp=logsoftmax(scores)
            logodds=scores[np.arange(75),y]-(sw.max(1)+np.log(np.exp(sw-sw.max(1,keepdims=True)).sum(1)))
            em[c]=dict(query_conditional_KL_mean_actual5teachers=float(kl.mean()),
                query_wrong_centered_logit_MSE=float(np.mean((centered_t-centered_s[None])**2)),
                query_GT_logodds=float(logodds.mean()),query_CE=float(-full_logp[np.arange(75),y].mean()),
                correct=int((scores.argmax(1)==y).sum()))
        episodes.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],metrics=em))
    assert max(errors)<1e-12
    summaries={c:{k:float(np.mean([e['metrics'][c][k] for e in episodes])) for k in episodes[0]['metrics'][c]} for c in names}
    domains={d:{c:{k:float(np.mean([e['metrics'][c][k] for e in episodes if e['dataset']==d])) for k in episodes[0]['metrics'][c]} for c in names} for d in meta['config']['datasets']}
    result=dict(status='completed_audited_descriptive',registration_sha256=sha(run/'query_extension_registration.json'),
        run=str(run),episodes=episodes,macro=summaries,by_dataset=domains,score_inputs=paths,
        teacher_scores_match_archived_raw_support_targets=True,independent_scalar_KL_max_error=max(errors),
        teacher_definition=registration['teacher_definition'],GPU_seconds=0,CPU_seconds=time.monotonic()-started,
        command=[sys.executable,*sys.argv],source_sha256=sha(__file__),data_role=meta['config']['data_role'])
    write(run/'query_extension.json',result)
    signal.setitimer(signal.ITIMER_REAL,0)
    print({k:result[k] for k in ['status','macro','independent_scalar_KL_max_error','CPU_seconds']},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    main(p.parse_args().run.resolve())
