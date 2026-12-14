"""Known class-block identity, independently reconstructed from 25x5 profiles."""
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

ROOT=Path(__file__).resolve().parents[1];CONFIG=ROOT/'experiments/configs/class_profile_sufficiency.json'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def profiles(k):
    r=np.zeros((25,5))
    for i in range(25):
        for d in range(5):
            js=[j for j in range(5*d,5*d+5) if j!=i];r[i,d]=sum(k[i,j] for j in js)/len(js)
    return r
def from_profiles(r):
    means=r.reshape(5,5,5).mean(1);c=np.zeros((25,25));d=np.zeros_like(c)
    for i in range(25):
        for j in range(25):
            if i==j:continue
            ci=i//5;cj=j//5;d[i,j]=means[ci,cj]
            c[i,j]=r[i,cj]+r[j,ci]-means[ci,cj] if ci!=cj else (4*(r[i,ci]+r[j,ci])-5*means[ci,ci])/3
    return c,d
def main():
    started=time.monotonic()
    def stop(*_):raise TimeoutError('Fixed45sCPUbudget')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,45);cfg=read(CONFIG);parent=ROOT/cfg['source_run'];pm=read(parent/'metadata.json');assert pm['status']=='completed_audited' and read(parent/'audit.json')['status']=='passed';tasks=read(parent/'tasks.json');records=read(parent/'output_records.json');assert len(tasks)==len(records)==8;parents=[parent/p for p in ['metadata.json','audit.json','tasks.json','output_records.json']];source_paths=['scripts/audit_class_profile_sufficiency.py','experiments/configs/class_profile_sufficiency.json','docs/literature/support_protection_utility_20261020.json','docs/EXPERIMENT_RULES.md'];run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_class_profile_sufficiency');run.mkdir()
    for p in source_paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'input_records.json',records);source_hashes={p:sha(ROOT/p) for p in source_paths};parent_hashes={str(p):sha(p) for p in parents};meta=dict(status='registered',config=cfg,source_hashes=source_hashes,parent_hashes=parent_hashes,source_provenance=pm['source_provenance'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,numpy=np.__version__,command=[sys.executable,*sys.argv]);write(run/'metadata.json',meta)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    values={};rows=[];lookup={t['task_id']:t for t in tasks}
    for record in records:
        tid=record['task_id'];p=parent/record['path'];assert sha(p)==record['sha256'];parent_hashes[str(p)]=record['sha256']
        with np.load(p) as z:k=z['K'].copy();original_c=z['C'].copy();b=z['B'].copy();plus=z['plus'].copy();minus=z['minus'].copy()
        r=profiles(k);c,d=from_profiles(r);a=c-d;errors=dict(C_reconstruction=float(np.max(abs(c-original_c))),profile_preservation=float(np.max(abs(profiles(c)-r))),B_profile_zero=float(np.max(abs(profiles(b)))),plus_minus_profiles=float(np.max(abs(profiles(plus)-profiles(minus)))),orthogonality_D_A=abs(float(np.sum(d*a))),C_energy_additivity=abs(float(np.square(c).sum()-np.square(d).sum()-np.square(a).sum())))
        assert max(errors.values())<=1e-12;norm=float(np.square(c).sum());rows.append(dict(task_id=tid,dataset=lookup[tid]['dataset'],errors=errors,C_energy=norm,class_block_D_energy_fraction=float(np.square(d).sum()/norm),per_image_class_A_energy_fraction=float(np.square(a).sum()/norm)));values[tid+'__profiles']=r;values[tid+'__C_reconstructed']=c;values[tid+'__D']=d;values[tid+'__A']=a
    for p,h in source_hashes.items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in parent_hashes.items():assert sha(p)==h
    np.savez(run/'reconstructed_profiles.npz',**values);elapsed=time.monotonic()-started;assert elapsed<=45;result=dict(status='completed_audited_identity',run=str(run.relative_to(ROOT)),all_checks_passed=True,max_identity_error=max(max(r['errors'].values()) for r in rows),mean_per_image_class_A_energy_fraction=float(np.mean([r['per_image_class_A_energy_fraction'] for r in rows])),by_dataset={d:float(np.mean([r['per_image_class_A_energy_fraction'] for r in rows if r['dataset']==d])) for d in cfg['datasets']},episodes=rows,CPU_stage_wall_seconds=elapsed,GPU_seconds=0,new_training=0,query_data_used=False,limits=cfg['decision']);write(run/'summary.json',result);meta.update(status='completed_audited_identity',parent_hashes=parent_hashes,CPU_stage_wall_seconds=elapsed,artifact_hashes={p:sha(run/p) for p in ['tasks.json','input_records.json','reconstructed_profiles.npz']},summary_sha256=sha(run/'summary.json'));write(run/'metadata.json',meta);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps({k:v for k,v in result.items() if k!='episodes'}),flush=True)
if __name__=='__main__':main()
