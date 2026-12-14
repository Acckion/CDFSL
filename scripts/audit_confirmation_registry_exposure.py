"""Identity-only audit of recorded selectors; never extracts classifier outcomes."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import time
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
PREP=ROOT/'experiments/runs/20261020T111017_281410Z_isic_supplementary_input'
ID=re.compile(rb'ISIC_[0-9]{7}')
HEX=re.compile(rb'(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])')
REFERENCE=b'ISIC2018_Task3_Test_Input'


def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def identity_scan(path,candidate_ids,candidate_hashes):
    before=path.stat();h=hashlib.sha256();tail=b'';ids=set();hashes=set();reference=False;size=0
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk);size+=len(chunk);block=tail+chunk
            ids.update(x.decode() for x in ID.findall(block) if x.decode() in candidate_ids)
            hashes.update(x.decode() for x in HEX.findall(block) if x.decode() in candidate_hashes)
            reference=reference or REFERENCE in block;tail=block[-128:]
    after=path.stat()
    return dict(path=str(path.relative_to(ROOT)),sha256=h.hexdigest(),bytes=size,
                stable_during_read=before.st_size==after.st_size and before.st_mtime_ns==after.st_mtime_ns,
                candidate_ids=sorted(ids),candidate_identity_hashes=sorted(hashes),supplementary_path_reference=reference)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    os.nice(10);started=time.monotonic()
    def stop(*_):raise TimeoutError('Fixed120secondCPUidentityauditcap')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,120)
    source=ROOT/'experiments/results/isic_supplementary_input_20261020.json';record=read(source)
    positive=PREP/'test_image_integrity.json';negative=PREP/'training_image_fingerprints.json'
    assert sha(positive)==record['summary']['artifacts']['test_image_integrity.json']
    assert sha(negative)==record['summary']['artifacts']['training_image_fingerprints.json']
    candidates=read(positive);candidate_ids={x['image_id'] for x in candidates}
    candidate_hashes={x[k] for x in candidates for k in ['file_sha256','pixel_sha256']}
    assert len(candidate_ids)==1512 and len(candidate_hashes)==3024
    selected=[]
    for p in (ROOT/'experiments/runs').rglob('*.json'):
        if 'source' in p.relative_to(ROOT).parts:continue
        n=p.name
        if n in {'tasks.json','images.json','metadata.json','config.json'} or any(s in n for s in ['manifest','episode','input']):selected.append(p)
    for folder in ['experiments/configs','experiments/manifests']:
        if (ROOT/folder).exists():selected.extend((ROOT/folder).rglob('*.json'))
    selected=sorted(set(selected)|{positive,negative})
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_confirmation_registry_exposure');run.mkdir()
    reg=dict(registered_UTC=datetime.now(timezone.utc).isoformat(),purpose='ChecksupplementaryISICidentityreferencesinrecordedmodel-inputselectorswhiletheexistingGPUexperimentruns.',
             timing='CandidateQAandtheonlyliteralreferenceinexistingconfigsareknown;fullselectoridentitymatchesnotyetcomputed.',
             files=[dict(path=str(p.relative_to(ROOT)),bytes_at_registration=p.stat().st_size) for p in selected],
             selection='Allnon-sourceJSONtask/image/metadata/configregistriesandfilenamescontainingmanifest,episode,inputunderexperiments/runs;allJSONconfigsandcentralmanifests;twoknownQAcontrols.',
             matching='ExactISICimageIDorvalidatedfull-file/RGBSHA256,plusliteralcandidatepoolpathreference. Streambytesonly;noaccuracy,predictedlabel,logit,featureorquerytruthvalueisextracted,displayedorused.',
             limits='Notallpossibleinputformats:binarycaches,unloggedmanual/externalexperiments,otherselectorfilenamesandtransformedcopieswithchangedidentityremainunresolved. Registrypresenceisareference,notsufficientproofofactualmodeluse. Absencewithinthiscatalogdoesnotcertifyfullworkspaceindependence.',
             source_sha256=sha(__file__),parent_sha256={str(p.relative_to(ROOT)):sha(p) for p in [source,positive,negative,ROOT/'AGENTS.md',ROOT/'docs/EXPERIMENT_RULES.md']},
             budget=dict(CPU_seconds=120,CPU_threads=1,nice_increment=10,maximum_file_bytes=64*2**20,maximum_total_bytes=768*2**20,GPU_seconds=0,new_fits=0),
             command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,platform=platform.platform())
    write(run/'registration.json',reg)
    inventory=[];skipped=[];total=0
    for p in selected:
        size=p.stat().st_size
        if size>reg['budget']['maximum_file_bytes'] or total+size>reg['budget']['maximum_total_bytes']:
            skipped.append(dict(path=str(p.relative_to(ROOT)),reason='registeredbytecap'));continue
        item=identity_scan(p,candidate_ids,candidate_hashes);total+=item['bytes']
        rel=p.relative_to(ROOT)
        if p==positive:item['role']='positive_QA_control'
        elif p==negative:item['role']='negative_canonical_training_control'
        elif str(rel).startswith(str(PREP.relative_to(ROOT))) or p.name=='isic_supplementary_input_preparation.json':item['role']='known_data_preparation'
        else:item['role']='other_recorded_selector'
        inventory.append(item)
    pos=next(x for x in inventory if x['role']=='positive_QA_control');neg=next(x for x in inventory if x['role']=='negative_canonical_training_control')
    assert set(pos['candidate_ids'])==candidate_ids and set(pos['candidate_identity_hashes'])==candidate_hashes
    assert not neg['candidate_ids'] and not neg['candidate_identity_hashes']
    outside=[x for x in inventory if x['role']=='other_recorded_selector' and (x['candidate_ids'] or x['candidate_identity_hashes'] or x['supplementary_path_reference'])]
    qa=[x for x in inventory if x['role']=='known_data_preparation' and (x['candidate_ids'] or x['candidate_identity_hashes'] or x['supplementary_path_reference'])]
    write(run/'file_inventory.json',inventory)
    out=dict(date='2026-10-22',status='completed_scoped_selector_audit',run=str(run.relative_to(ROOT)),
             dataset='ISIC 2018 Task 3',candidate_pool='Official2018Task3test;supplementaryonly;canonicalbenchmarkunchanged',
             candidate_images=1512,files_scanned=len(inventory),bytes_scanned=total,
             unique_content_files=len({x['sha256'] for x in inventory}),skipped_files=skipped,
             unstable_files=[x['path'] for x in inventory if not x['stable_during_read']],
             outside_preparation_identity_or_pool_reference_hits=outside,known_QA_reference_files=[x['path'] for x in qa],
             audit=dict(positive_control_all1512IDs_and3024hashes_detected=True,negative_canonical_training_control_zero_matches=True,
                        classifier_outcome_values_extracted=0,raw_image_reads=0,model_forwards=0,new_episodes=0,automatic_exclusions=0),
             scope=reg['limits'],workspace_exposure_audit_complete=False,independent_confirmation_ready=False,
             remaining=['Resolveuncoveredinputformatsandunloggedexposurelimitationsbeforeclaimingfullworkspaceaudit.',
                        'Near-duplicatecandidatesarenotverdictsandremainunresolved;do notautomaticallyfilter.',
                        'Patient/lesionindependenceisnotestablished;requiredifmakingthatgeneralizationclaim.',
                        'Freezeactualmethodandanalysisbeforeanyconfirmationoutcomes;officialtestisaseparatesupplementaryprotocol.'],
             resource=dict(CPU_seconds=time.monotonic()-started,GPU_seconds=0,new_fits=0),
             provenance=dict(registration_sha256=sha(run/'registration.json'),inventory_sha256=sha(run/'file_inventory.json'),source_sha256=sha(__file__)),goal_complete=False)
    assert out['resource']['CPU_seconds']<120
    write(run/'summary.json',out);write(ROOT/'experiments/results/confirmation_registry_exposure_20261022.json',out)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:v for k,v in out.items() if k not in ['known_QA_reference_files','remaining']},ensure_ascii=False))


if __name__=='__main__':main()
