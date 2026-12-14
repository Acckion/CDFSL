"""Independent paired-classification audit for a fixed numerical training control."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import time
import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**22),b''):h.update(b)
    return h.hexdigest()
def state_hash(s):
    h=hashlib.sha256()
    for n in sorted(s):
        v=s[n].contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(v.numpy().tobytes())
    return h.hexdigest()


def metrics(z,parts):
    out={}
    for k,(a,b) in parts.items():
        v=z[a:b].astype('float64');labels=np.repeat(np.arange(5),(b-a)//5);shift=v-v.max(1,keepdims=True)
        out[k]=dict(accuracy_pct=float((v.argmax(1)==labels).sum()/len(labels)*100),CE=float((np.log(np.exp(shift).sum(1))-shift[np.arange(len(labels)),labels]).mean()))
    if 'B' in out:out['heldout']={k:float(np.mean([out['B'][k],out['C'][k]])) for k in out['B']}
    else:out['heldout']=out['query'].copy()
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--stage',choices=['pilot','confirmation'],required=True);a=p.parse_args();run=a.run.resolve();start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];torch.set_num_threads(2)
    def timeout(*_):raise TimeoutError('Fixed120secondCPUauditcap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,120)
    assert m['stages']['smoke']['status']=='completed' and m['stages']['smoke']['completed_fits']==6
    assert m['stages'][a.stage]['status']=='completed' and m['stages'][a.stage]['completed_tasks']==8
    if a.stage=='pilot':
        assert m['stages']['pilot']['completed_fits']==10 and sum(v['elapsed_seconds'] for v in m['stages'].values())+sum(v['GPU_seconds'] for v in m['prior_attempts'])<=600
    else:
        assert m['stages']['confirmation']['completed_fits']==16 and m['stages']['confirmation']['elapsed_seconds']<=900
        assert read(run/'pilot_summary.json')['continue_gate_passed'] and read(run/'pilot_audit.json')['status']=='passed'
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==h==sha(run/Path(p).name)
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    for key in ['tasks','images']:assert sha(run/(key+'.json'))==m[key+'_sha256']
    for old in m['prior_attempts']:assert sha(ROOT/old['run']/'metadata.json')==old['metadata_sha256']
    parent=ROOT/cfg['parent'];assert sha(parent/'metadata.json')==m['parent_metadata_sha256'] and sha(parent/'audit.json')==m['parent_audit_sha256']
    assert sha(ROOT/cfg['support_seed_parent']/'independent_audit.json')==m['support_seed_audit_sha256']
    images=read(run/'images.json')
    for item in images.values():
        assert sha(item['path'])==item['sha256']
        with Image.open(item['path']) as im:im.verify()
    tasks={t['task_id']:t for t in read(run/'tasks.json')};records=[];max_error=0.
    for stage in ['smoke',a.stage]:
        for row in map(json.loads,(run/(stage+'_tasks.jsonl')).read_text().splitlines()):
            assert sha(run/row['output'])==row['output_sha256'] and sha(run/row['adapters'])==row['adapters_sha256']
            assert row['frozen_parameters_unchanged'] and not row['query_labels_passed_to_model'] and not row['heldout_labels_passed_to_training']
            assert row['original_query_observations_used']==(stage=='confirmation') and row['peak_GPU_reserved_bytes']<=5*1024**3
            t=tasks[row['task_id']];assert len(set(t['inference_keys']))==len(t['inference_keys'])
            trainset=set(t['inference_keys'][:25]);assert not trainset.intersection(t['inference_keys'][25:])
            assert row['training']['scale']==1024 and row['training']['steps']==(4 if stage=='smoke' else 100)
            assert row['training']['trainable_parameters']==1476608 and np.isfinite(row['training']['loss_curve']).all()
            rng=np.random.RandomState(t['optimizer_seed']);order=np.stack([rng.permutation(25) for _ in range(row['training']['steps'])]);assert hashlib.sha256(order.tobytes()).hexdigest()==row['training']['permutation_sha256']
            opt=row['training']['optimizer_settings'];assert opt[0]['kind']=='SGD' and opt[0]['lr']==.002 and opt[0]['momentum']==.9 and opt[0]['weight_decay']==.0005
            assert opt[1]['kind']=='AdamW' and opt[1]['lr']==.0002 and opt[1]['betas']==[.9,.999] and opt[1]['weight_decay']==.01 and opt[1]['eps']==1e-8
            assert row['checks']['restore_initial_function_bitexact']
            if stage=='smoke':assert row['checks']['scale1_stock4step_bitexact'] and row['checks']['firstforward_and_order_bitexact']
            if stage=='pilot':
                assert row['checks']['cached_native75logits_bitexact'] and row['checks']['initial75logits_bitexact']
                if t['episode_id']==0 and t['dataset'] in ['CropDiseases','ChestX']:assert row['checks']['native100step_refit_bitexact'] and row['checks']['firstforward_and_order_bitexact']
            archive=torch.load(run/row['adapters'],map_location='cpu',weights_only=True);assert len(archive['trained'])==145 and sum(p.numel() for p in archive['trained'].values())==1476608
            assert state_hash(archive['initial'])==row['initial_adapters_sha256'] and state_hash(archive['trained'])==row['trained_adapters_sha256']
            assert archive['trained']['prompt_learner.ctx'].dtype==torch.float16 and all(p.dtype==torch.float32 for n,p in archive['trained'].items() if 'lora_' in n)
            got={}
            with np.load(run/row['output']) as z:
                for name in cfg['conditions']:
                    assert z[name].shape==(75 if stage in ['smoke','pilot'] else 100,5) and np.isfinite(z[name]).all();got[name]=metrics(z[name],t['parts'])
                    for part in got[name]:
                        for k,v in got[name][part].items():
                            err=abs(v-row['scores'][name][part][k]);max_error=max(max_error,err);assert err<1e-10
                if stage=='pilot':
                    old=t['cached'];assert sha(old['logits'])==old['logits_sha256'] and sha(old['adapters'])==old['adapters_sha256']
                    with np.load(old['logits']) as zz:np.testing.assert_array_equal(z['native'],zz['adapted'][:75]);np.testing.assert_array_equal(z['initial'],zz['initial'][:75])
            if stage==a.stage:records.append(dict(task_id=row['task_id'],dataset=row['dataset'],episode_id=row['episode_id'],scores=got,delta_accuracy_pp=got['loss_scaled']['heldout']['accuracy_pct']-got['native']['heldout']['accuracy_pct']))
    records.sort(key=lambda r:(cfg['datasets'].index(r['dataset']),r['episode_id']))
    means={c:float(np.mean([r['scores'][c]['heldout']['accuracy_pct'] for r in records])) for c in cfg['conditions']}
    by={d:{c:float(np.mean([r['scores'][c]['heldout']['accuracy_pct'] for r in records if r['dataset']==d])) for c in cfg['conditions']} for d in cfg['datasets']}
    delta=np.array([r['delta_accuracy_pp'] for r in records]).reshape(4,2);rng=np.random.default_rng(cfg['statistics']['bootstrap_seed']);draw=rng.integers(0,2,(4000,4,2));ci=np.quantile(delta[np.arange(4)[None,:,None],draw].mean((1,2)),[.025,.975]).tolist()
    gains=[v['loss_scaled']-v['native'] for v in by.values()];g=cfg['gates_all_required'];gates=dict(mean_gain=float(delta.mean())>=g['macro_accuracy_gain_min_pp'],CI_lower_positive=ci[0]>0,positive_domains=sum(x>0 for x in gains)>=g['minimum_positive_domains'],worst_domain=min(gains)>=g['worst_domain_delta_min_pp'])
    summary=dict(status='audited',run=str(run.relative_to(ROOT)),stage=a.stage,config=cfg,per_episode=records,macro_accuracy_pct=means,by_dataset=by,macro_delta_pp=float(delta.mean()),paired_bootstrap_CI95=ci,gates=gates,continue_gate_passed=all(gates.values()),GPU_seconds=sum(v['elapsed_seconds'] for v in m['stages'].values())+sum(v['GPU_seconds'] for v in m['prior_attempts']),original_query_observations_used=a.stage=='confirmation',query_label_tuning=False,target_unlabeled_adaptation=False)
    write(run/(a.stage+'_summary.json'),summary);audit=dict(status='passed',CPU_seconds=time.monotonic()-start,all_data_code_and_weight_hashes_verified=True,native_cached_logits_bitexact=True,independent_metrics_and_bootstrap_reconstructed=True,max_metric_absolute_error=max_error)
    write(run/(a.stage+'_audit.json'),audit);m['status']=a.stage+'_audited';m[a.stage+'_audit_sha256']=sha(run/(a.stage+'_audit.json'));m[a.stage+'_summary_sha256']=sha(run/(a.stage+'_summary.json'))
    if a.stage=='pilot' and not all(gates.values()):m['status']='completed_audited';m['conditional_confirmation']=dict(status='skipped',reason='Fixed pilot gate failed',fits=0,GPU_seconds=0)
    if a.stage=='confirmation':m['status']='completed_audited'
    write(run/'metadata.json',m);print(json.dumps(dict(stage=a.stage,audit=audit,macro_accuracy_pct=means,by_dataset=by,macro_delta_pp=float(delta.mean()),paired_bootstrap_CI95=ci,gates=gates,continue_gate_passed=all(gates.values()),GPU_seconds=summary['GPU_seconds'])),flush=True)


if __name__=='__main__':main()
