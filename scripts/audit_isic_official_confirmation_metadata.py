"""Metadata-only feasibility check of official2018 validation/test candidates."""
import csv
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
CLASSES=['MEL','NV','BCC','AKIEC','BKL','DF','VASC']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    start=time.monotonic();index=ROOT/'datasets/ISIC/novel.json';train=json.loads(index.read_text())
    assert train['label_names']==CLASSES
    train_ids={Path(p).stem for p in train['image_names']};records={};all_ids={}
    for split,expected in [('Validation',193),('Test',1512)]:
        archive=Path('/tmp/cdfsl_ISIC2018_Task3_'+split+'_GroundTruth.zip')
        assert archive.stat().st_size<1024*1024
        with zipfile.ZipFile(archive) as z:
            files=[p for p in z.namelist() if p.endswith('.csv') and not p.startswith('__MACOSX/')];assert len(files)==1
            content=z.read(files[0]);rows=list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))
        assert list(rows[0])==['image']+CLASSES and len(rows)==expected
        ids=[r['image'] for r in rows];assert len(set(ids))==len(ids);all_ids[split]=set(ids)
        counts={c:0 for c in CLASSES}
        for r in rows:
            values=[float(r[c]) for c in CLASSES];assert all(v in [0,1] for v in values) and sum(values)==1
            counts[CLASSES[values.index(1.)]]+=1
        # Independent column sum check rather than relying on argmax labels.
        assert counts=={c:int(sum(float(r[c]) for r in rows)) for c in CLASSES}
        overlap=all_ids[split]&train_ids;assert len(overlap)==0
        records[split]=dict(images=len(rows),class_counts=counts,minimum_class_count=min(counts.values()),training_image_ID_overlap=len(overlap),
                             all_classes_have_at_least20images=min(counts.values())>=20,
                             official_URL='https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task3_'+split+'_GroundTruth.zip',
                             local_metadata_archive=str(archive),archive_sha256=sha(archive),CSV_member=files[0],CSV_sha256=hashlib.sha256(content).hexdigest())
    assert not (all_ids['Validation']&all_ids['Test'])
    assert records['Test']['all_classes_have_at_least20images']
    report=dict(date='2026-10-20',created_at_UTC=datetime.now(timezone.utc).isoformat(),status='metadata_counts_and_ID_overlap_audited',
                dataset='ISIC 2018 Task 3',official_data_page='https://challenge.isic-archive.com/data/',candidate_splits=records,
                validation_test_image_ID_overlap=0,
                interpretation={
                    'candidate_feasibility':'OfficialTesthas44DFand35VASCimages,andall7classeshaveatleast20images. The1512testIDsaredisjointfromthecurrent10015trainingIDs. Thisremovesthecountobstacleforapotentialsupplementary5shot15queryimage-holdoutevaluation.',
                    'not_current_benchmark':'ThecanonicalCDFSLnovel.jsonremainsthe10015imagetrainingpool. Officialtestwouldbeaseparatelydeclaredsupplementaryconfirmationpool,notasilentsubstitutioninthestandardbenchmark.',
                    'not_yet_ready':'Imagebyteswerenotdownloadedorcompared;pixel/near-duplicate,lesion/patientoverlapandcompleteworkspaceexposurechecksremain. No confirmationmanifest,features,modelpredictions,checkpointselectionornewperformanceclaimcreated.',
                    'label_access':'Publiclabelsreadonlyforclasscounts,onehot-schemaandID-overlapaudit. No labelsprovidedtoamodelorusedforhyperparameterselection.',
                    'data_integrity':'No changeofclassmapping,rawimages,index,splits,prompts,preprocessingorevaluation. DownloadedlabelZIPsarein/tmp,notGit.'},
                provenance=dict(script_sha256=sha(__file__),training_index_path=str(index.relative_to(ROOT)),training_index_sha256=sha(index),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],python=sys.version,platform=platform.platform()),
                CPU_seconds=time.monotonic()-start,GPU_seconds=0,new_training=0,image_downloads=0,model_predictions=0,goal_status='active_incomplete')
    out=ROOT/'experiments/results/isic_official_confirmation_metadata_20261020.json';out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'output':str(out.relative_to(ROOT)),'official_test_counts':records['Test']['class_counts'],'current_evaluation_changed':False,'CPU_seconds':report['CPU_seconds']},ensure_ascii=False))


if __name__=='__main__':main()
