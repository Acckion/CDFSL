"""Independent feature readout, native-pixel hash and paired-statistic replay."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np
from PIL import Image
from audit_observer_readout_match import process,svd_score,norm
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def input_tensor(record):
    assert sha(record['path'])==record['sha256']
    with Image.open(record['path']) as im:rgb=im.convert('RGB').resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240));pixels=np.asarray(rgb).copy()
    assert hashlib.sha256(pixels.tobytes()).hexdigest()==record['crop224_sha256']
    x=np.ascontiguousarray(pixels.transpose(2,0,1)).astype(np.float32)/np.float32(255)
    return (x-np.asarray([.485,.456,.406],np.float32)[:,None,None])/np.asarray([.229,.224,.225],np.float32)[:,None,None]
def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['status']=='completed_pending_audit';cfg=m['config'];spent=m['CPU_prepare_seconds']+m['stages']['analysis']['elapsed_seconds'];remaining=min(120,300-spent);assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed DINO replication auditcap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    try:
        for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
        for p,h in m['parent_hashes'].items():assert sha(p)==h
        for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
        assert sha(ROOT/cfg['weights'])==cfg['weights_sha256'];assert sha(run/'tasks.json')==m['tasks_sha256'];assert sha(run/'images.json')==m['images_sha256']
        tasks=read(run/'tasks.json');images=read(run/'images.json');fr=read(run/'feature_records.json');sr=read(run/'score_records.json');s=read(run/'summary.json');truth=np.repeat(np.arange(5),15);maximum=0.
        assert len(tasks)==len(fr)==len(sr)==len(s['episodes'])==80
        batches=read(run/'batch_records.json');expected_batches=[]
        for i in [0,20,40,60]:expected_batches.append((tasks[i]['task_id'],tasks[i]['image_keys'][:8],True))
        for t in tasks:
            if t['episode_id'] in cfg['analysis_episode_ids']:
                for off in range(0,100,8):expected_batches.append((t['task_id'],t['image_keys'][off:off+8],False))
        assert len(batches)==len(expected_batches)==940
        for actual,(tid,keys,smoke) in zip(batches,expected_batches):
            assert actual['task_id']==tid and actual['image_keys']==keys and actual['smoke']==smoke
            pixels=np.stack([input_tensor(images[k]) for k in keys]);assert hashlib.sha256(pixels.tobytes()).hexdigest()==actual['input_sha256']
        q=ROOT/cfg['qwen_run'];dino=ROOT/cfg['dino_run'];pilot=ROOT/cfg['pilot_run']
        for t,f,record,row in zip(tasks,fr,sr,s['episodes']):
            tid=t['task_id'];assert tid==f['task_id']==record['task_id']==row['task_id'];assert sha(run/f['path'])==f['sha256'];assert sha(run/record['path'])==record['sha256'];assert sha(t['cached']['output'])==t['cached']['output_sha256']
            reused=t['episode_id'] in cfg['descriptive_episode_ids'];assert f['reused']==reused
            if reused:assert sha(run/f['path'])==sha(dino/'full_outputs'/f'{tid}.npz')
            p=m['source_provenance'][t['dataset']];folder=ROOT/'datasets'/p['disk'];assert sha(folder/'novel.json')==p['index_sha256'];assert sha(folder/'episodes_5shot_seed0.json')==p['manifest_sha256']
            with np.load(t['cached']['output']) as z:b=dict(A=z['adapted_F'].copy(),F0=z['frozen_F'].copy());native=z['native_logits'].copy()
            with np.load(run/f['path']) as z:
                b.update(DINO_avg=z['dino_avg'].copy(),DINO_CLS=z['dino'].copy())
                for key in ['dino','dino_avg']:
                    assert z[key].shape==(100,768) and np.isfinite(z[key]).all();np.testing.assert_allclose(np.linalg.norm(z[key],axis=1),1,atol=2e-6,rtol=0)
            with np.load(q/'features'/f'{tid}.npz') as z:b['V']=z['V'].copy()
            x={k:process(v) for k,v in b.items()};e={k+'_ridge':svd_score(v) for k,v in x.items()};e['native']=native
            for k in x:e['J_'+k]=(norm(native)+norm(e[k+'_ridge']))/2
            e['DINO_avg_jointkernel']=svd_score(np.concatenate([x['A'],x['DINO_avg']],1)/np.sqrt(2));e['A_DINO_avg_late']=(norm(e['A_ridge'])+norm(e['DINO_avg_ridge']))/2;preds={}
            with np.load(run/record['path']) as actual:
                assert set(e)==set(actual.files)
                for k,v in e.items():
                    error=float(np.max(abs(v-actual[k])));maximum=max(maximum,error);assert error<1e-9
                    pred=v[25:].argmax(1);preds[k]=pred;assert pred.tolist()==row['predictions'][k];assert int(sum(pred==truth))==row['counts'][k]
                with np.load(q/'scores'/f'{tid}.npz') as old:
                    for key,ref in [('J_V','J_V_ridge'),('J_F0','J_F0_ridge')]:np.testing.assert_allclose(actual[key][25:],old[ref],atol=1e-9,rtol=0)
                if reused:
                    with np.load(pilot/'outputs'/f'{tid}.npz') as old:
                        for key in actual.files:np.testing.assert_array_equal(actual[key],old[key])
            base=preds['native']==truth;d=preds['J_DINO_avg']==truth;qcorrect=preds['J_V']==truth
            correction=dict(DINO_corrects=int(sum(~base&d)),DINO_breaks=int(sum(base&~d)),Qwen_corrects=int(sum(~base&qcorrect)),Qwen_breaks=int(sum(base&~qcorrect)),both_correct_same_native_error=int(sum(~base&d&qcorrect)),DINO_only_correction=int(sum(~base&d&~qcorrect)),Qwen_only_correction=int(sum(~base&~d&qcorrect)))
            assert correction==row['corrections']
        rows=[r for r in s['episodes'] if r['episode_id'] in cfg['analysis_episode_ids']];assert len(rows)==72;draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,18,(4000,4,18))
        def check(obj,fn):
            a=np.array([[fn(r) for r in rows if r['dataset']==d] for d in cfg['datasets']],int);boot=np.stack([a[i][draws[:,i]].sum(1) for i in range(4)],1).sum(1)*100/5400
            assert abs(obj['mean_pp']-a.sum()*100/5400)<1e-12;np.testing.assert_allclose(obj['CI95_pp'],np.quantile(boot,[.025,.975]),atol=1e-12,rtol=0)
            assert obj['by_dataset_pp']=={d:float(a[i].sum()*100/1350) for i,d in enumerate(cfg['datasets'])}
        for k,v in s['accuracy'].items():check(v,lambda r:r['counts'][k])
        for k,v in s['deltas'].items():check(v,lambda r:r['counts'][cfg['primary']]-r['counts'][k])
        assert s['corrections']=={k:sum(r['corrections'][k] for r in rows) for k in rows[0]['corrections']}
        g=cfg['gates'];gates={}
        for ref,t in [('native',g['primary_minus_native_min_pp']),('J_F0',g['primary_minus_J_F0_min_pp'])]:gates['gain_'+ref]=s['deltas'][ref]['mean_pp']>=t;gates['CI_'+ref]=s['deltas'][ref]['CI95_pp'][0]>0
        values=list(s['deltas']['native']['by_dataset_pp'].values());gates['positive_domains']=sum(v>0 for v in values)>=g['positive_domains_vs_native_min'];gates['worst_domain']=min(values)>=g['worst_domain_vs_native_min_pp'];assert gates==s['gates'] and all(gates.values())==s['continue_gate_met']
        stage=m['stages']['extract'];assert stage['status']=='completed' and stage['elapsed_seconds']<=300 and stage['peak_GPU_reserved_bytes']<=5*1024**3;assert stage['model_hash_before']==stage['model_hash_after'];smoke=read(run/'smoke.json');assert smoke['status']=='passed' and all(x['archived_bit_exact'] for x in smoke['archived_checks'])
        result=dict(status='passed',CPU_seconds=time.monotonic()-start,independent_SVD_max_error=maximum,native_input_batches_independently_reconstructed=940,all80_predictions_corrections_provenance_statistics_gates_verified=True,
                    auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],baseline_preserved=True)
        assert spent+result['CPU_seconds']<=300;write(run/'audit.json',result);m.update(status='completed_audited',audit=result);write(run/'metadata.json',m)
        s.update(status='completed_audited',audit=result,git_commit=m['git_commit'],source_hashes=m['source_hashes'],source_provenance=m['source_provenance'],GPU_seconds=stage['elapsed_seconds'],peak_GPU_reserved_bytes=stage['peak_GPU_reserved_bytes']);write(run/'summary.json',s)
        curated=copy.deepcopy(s)
        for row in curated['episodes']:row.pop('predictions')
        curated['full_prediction_record']=str(run/'summary.json');write(ROOT/'experiments/results/dino_visual_replication_20261019.json',curated);print(json.dumps(result),flush=True)
    except BaseException as error:
        write(run/'audit_failure.json',dict(type=type(error).__name__,message=str(error),CPU_seconds=time.monotonic()-start));raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);audit(p.parse_args().run.resolve())
