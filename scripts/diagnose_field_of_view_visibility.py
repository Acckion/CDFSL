"""Label-free geometry check on the complete existing reviewed-mask panel."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import zipfile
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    start=time.monotonic();config=ROOT/'experiments/configs/field_of_view_evidence.json';cfg=read(config);c=cfg['stage0']
    def timeout(*_):raise TimeoutError('Predeclared120second CPU visibility budget')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,c['CPU_wall_seconds_max'])
    source=ROOT/c['reference_run'];images=read(source/'images.json');mapping=read(source/'reference_mapping.json');provenance=read(ROOT/c['annotation_provenance'])
    assert read(source/'reference_independent_audit.json')['status']=='passed'
    archive=ROOT/provenance['archive'];assert sha(archive)==provenance['sha256']
    chosen={k:v for k,v in mapping.items() if v['reference_status']==c['reference_status']};assert len(chosen)==c['expected_unique_images']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_field_of_view_visibility');run.mkdir()
    paths=[str(config.relative_to(ROOT)),'scripts/diagnose_field_of_view_visibility.py','docs/literature/field_of_view_and_counterfactuals_20261019.json'];hashes={}
    for path in paths:hashes[path]=sha(ROOT/path);shutil.copy2(ROOT/path,run/Path(path).name)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    metadata=dict(status='registered',config=cfg,source_hashes=hashes,source_files_sha256={name:sha(source/name) for name in ['images.json','reference_mapping.json','reference_independent_audit.json']},
                  archive_sha256=provenance['sha256'],provenance_sha256=sha(ROOT/c['annotation_provenance']),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,disease_labels_used=False,classifier_outcomes_used=False,GPU_seconds=0,new_neural_fits=0)
    write(run/'metadata.json',metadata);rows=[];keep=np.zeros((257,257),bool);keep[16:240,16:240]=True;independent_errors=[]
    with zipfile.ZipFile(archive) as z:
        for key,ref in chosen.items():
            item=images[key];assert sha(item['path'])==item['file_sha256'];path=source/ref['reference_mask'];assert path.read_bytes()==z.read(ref['source_member'])
            with Image.open(path) as im:
                assert list(im.size)==item['native_size'];mask=np.asarray(im.convert('L').resize((257,257),Image.Resampling.NEAREST))>0
            assert mask.any();padded=np.pad(mask,1,constant_values=False)
            eroded=np.logical_and.reduce([padded[y:y+257,x:x+257] for y in range(3) for x in range(3)]);boundary=mask&~eroded
            total=int(mask.sum());retained=int((mask&keep).sum());lost=total-retained;blost=int((boundary&~keep).sum());btotal=int(boundary.sum())
            # Independent rectangle arithmetic avoids using the boolean keep mask.
            actual=int(mask[:16].sum()+mask[240:].sum()+mask[16:240,:16].sum()+mask[16:240,240:].sum());assert actual==lost
            independent_errors.append(abs(actual-lost))
            rows.append(dict(image_key=key,image_sha256=item['file_sha256'],mask_sha256=sha(path),mask_member=ref['source_member'],mask_path=str(path),
                             lesion_pixels257=total,retained_lesion_pixels=retained,lost_lesion_pixels=lost,lost_lesion_fraction=lost/total,
                             lesion_boundary_pixels=btotal,lost_original_boundary_pixels=blost,lost_boundary_fraction=blost/btotal,
                             lost_at_least5percent=lost*20>=total))
    affected=sum(r['lost_at_least5percent'] for r in rows);passed=affected/len(rows)>=c['minimum_affected_image_fraction'];loss=np.array([r['lost_lesion_fraction'] for r in rows])
    result=dict(status='completed_audited',run=str(run.relative_to(ROOT)),dataset=c['dataset'],unique_images=len(rows),
                affected_images_losing_at_least5percent=affected,affected_image_fraction=affected/len(rows),any_loss_images=int(np.sum(loss>0)),
                mean_lost_lesion_fraction=float(loss.mean()),median_lost_lesion_fraction=float(np.median(loss)),maximum_lost_lesion_fraction=float(loss.max()),
                lost_lesion_fraction_quantiles={str(q):float(np.quantile(loss,q)) for q in [.25,.75,.9,.95]},
                native_retained_image_area_fraction=224**2/257**2,continue_gate_met=passed,
                decision='Visible lesion-region loss screen passed; conditional fixed8task FoV inference test may proceed, no discriminability claim.' if passed else 'Stop this visibility-first conditional candidate; no GPU inference or observer training triggered.',
                CPU_seconds=time.monotonic()-start,GPU_seconds=0,new_neural_fits=0,disease_labels_used=False,classifier_outcomes_used=False,
                audit=dict(author_archive_bytes_all_verified=True,all119images_and_masks_hash_verified=True,independent_rectangle_pixel_counts_exact=True),
                config=cfg,limits=cfg['limits'])
    write(run/'measurements.json',rows);write(run/'summary.json',result);metadata.update(status='completed_audited',measurements_sha256=sha(run/'measurements.json'),CPU_seconds=result['CPU_seconds']);write(run/'metadata.json',metadata)
    write(ROOT/'experiments/results/field_of_view_visibility_20261019.json',result);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:result[k] for k in ['run','unique_images','affected_images_losing_at_least5percent','any_loss_images','mean_lost_lesion_fraction','continue_gate_met','CPU_seconds']}),flush=True)


if __name__=='__main__':main()
