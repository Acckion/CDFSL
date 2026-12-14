"""Bounded CPU score-link diagnosis, preserving source outcomes."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from multiimage_support import sha
from frozen_score_link import raw_gda,variants,toy,summarize

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/frozen_score_link.json'
def read(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def limit(seconds):
    def timeout(*_):raise TimeoutError(f'Fixed CPU budget {seconds}s')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)


def prepare():
    start=time.monotonic();cfg=read(CONFIG);limit(cfg['budget']['CPU_prepare_max_seconds'])
    source=ROOT/cfg['source_run'];parent=read(source/'metadata.json')
    assert parent['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    tasks=read(source/'tasks.json');assert len(tasks)==80
    for task in tasks:
        assert sha(task['cached']['output'])==task['cached']['output_sha256']
    for record in read(source/'feature_records.json'):
        assert sha(source/'features'/f"{record['task_id']}.npz")==record['sha256']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_frozen_score_link');run.mkdir()
    hashes={}
    for path in ['scripts/frozen_score_link.py','scripts/run_frozen_score_link.py','scripts/audit_frozen_score_link.py',
                 'scripts/vlm_head_evidence.py','scripts/semantic_compatibility_evidence.py','scripts/task_scale.py',
                 'scripts/multiimage_support.py',str(CONFIG.relative_to(ROOT)),'docs/literature/frozen_score_link_20261019.json',
                 'docs/EXPERIMENT_RULES.md']:
        hashes[path]=sha(ROOT/path);shutil.copy2(ROOT/path,run/Path(path).name)
    write(run/'tasks.json',tasks)
    parent_paths=['metadata.json','audit.json','tasks.json','images.json','summary.json','feature_records.json']
    parent_paths += [f"features/{t['task_id']}.npz" for t in tasks]+[f"scores/{t['task_id']}.npz" for t in tasks]
    for name,args in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),
                      ('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(args,cwd=ROOT))
    meta=dict(status='registered',config=cfg,source_hashes=hashes,parent_hashes={path:sha(source/path) for path in parent_paths},
              tasks_sha256=sha(run/'tasks.json'),source_provenance=parent['source_provenance'],
              imported_source_sha256=parent['imported_source_sha256'],model_manifest_sha256=parent['model_manifest_sha256'],
              git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              python=sys.version,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],
              CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[],GPU_seconds=0,new_neural_fits=0)
    write(run/'metadata.json',meta);signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)


def execute(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='registered'
    limit(cfg['budget']['CPU_diagnosis_max_seconds']);source=ROOT/cfg['source_run']
    stage=dict(status='running',command=[sys.executable,*sys.argv]);m['stages']['diagnosis']=stage;write(run/'metadata.json',m)
    try:
        for path,expected in m['source_hashes'].items():assert sha(ROOT/path)==expected==sha(run/Path(path).name)
        for path,expected in m['parent_hashes'].items():assert sha(source/path)==expected
        write(run/'smoke.json',toy());tasks=read(run/'tasks.json');rows=[];geometry=[];records=[]
        (run/'outputs').mkdir();maximum=0.;truth=np.repeat(np.arange(5),15)
        for task in tasks:
            tid=task['task_id'];assert sha(task['cached']['output'])==task['cached']['output_sha256']
            with np.load(task['cached']['output']) as z:frozen=z['frozen_F'].copy();native=z['native_logits'].copy()
            with np.load(source/'features'/f'{tid}.npz') as z:visual=z['V'].copy()
            with np.load(source/'scores'/f'{tid}.npz') as z:
                scores={key:z[key].copy() for key in ['native','J_V_ridge','J_F0_ridge']}
                original={key:z[key].copy() for key in ['V_GDA','F0_GDA','J_V_GDA','J_F0_GDA']}
            arrays={};dg={}
            for bank,features in [('V',visual),('F0',frozen)]:
                raw=raw_gda(features);bank_scores,geo=variants(raw,native)
                from vlm_head_evidence import softmax
                probs=softmax(raw[25:]/10)
                for current,prior in [(probs,original[bank+'_GDA']),
                                      (bank_scores['probability'][25:],original['J_'+bank+'_GDA'])]:
                    error=float(np.max(abs(current-prior))/max(1.,np.max(abs(prior))))
                    maximum=max(maximum,error);assert error<=1e-9
                arrays[bank+'_raw']=raw
                for key,value in bank_scores.items():scores['J_'+bank+'_'+key]=value[25:]
                dg[bank]=geo
            np.testing.assert_array_equal(scores['J_V_logit'].argmax(1),scores['J_V_padded_logit'].argmax(1))
            arrays.update(scores)
            for bank in dg:
                for name,value in dg[bank].items():arrays[bank+'_geometry_'+name]=value
            path=run/'outputs'/f'{tid}.npz';np.savez_compressed(path,**arrays)
            predictions={key:value.argmax(1) for key,value in scores.items()}
            rows.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],
                             correct_counts={key:int(np.sum(value==truth)) for key,value in predictions.items()},
                             predictions={key:value.tolist() for key,value in predictions.items()}))
            geometry.append(dict(task_id=tid,episode_id=task['episode_id'],**dg))
            records.append(dict(task_id=tid,output=str(path.relative_to(run)),sha256=sha(path)))
        summary=summarize(rows,geometry,cfg)
        summary.update(status='pending_independent_audit',config=cfg,run=str(run.relative_to(ROOT)),episodes=rows,
                       legacy_score_max_relative_error=maximum,GPU_seconds=0,new_neural_fits=0)
        write(run/'summary.json',summary);write(run/'records.json',records)
        stage.update(status='completed',elapsed_seconds=time.monotonic()-start)
        m['status']='completed_pending_audit';write(run/'metadata.json',m)
        print(json.dumps({k:summary[k] for k in ['accuracy','comparisons','geometry','mechanism_passed','utility_passed','continue_gate_met']}),flush=True)
    except BaseException as error:
        stage.update(status='failed',elapsed_seconds=time.monotonic()-start);m['status']='technical_failure'
        m['failures'].append(dict(type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',type=Path)
    args=parser.parse_args();prepare() if args.prepare else execute(args.run.resolve())
