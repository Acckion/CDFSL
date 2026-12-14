"""Read-only lower-bound exposure audit; no sampling or evaluation change."""
import collections
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(Path(p).read_text())


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    start=time.monotonic()
    def timeout(*args):raise TimeoutError('30secondCPUcap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,30)
    source=ROOT/'experiments/runs/20261019T131000_870729Z_frozen_visual_replication'
    m=read(source/'metadata.json');tasks=read(source/'tasks.json');images=read(source/'images.json');audit=read(source/'audit.json')
    assert m['status']=='completed_audited' and audit['status']=='passed' and m['audit']==audit
    assert audit['all80_predictions_and_balanced_folds_replayed']
    assert sha(source/'tasks.json')==m['tasks_sha256'] and sha(source/'images.json')==m['images_sha256']
    domains=['CropDiseases','EuroSAT RGB','ISIC 2018 Task 3','ChestX'];result={};indices={}
    for domain in domains:
        prov=m['source_provenance'][domain];disk=prov['disk'];index_path=ROOT/'datasets'/disk/'novel.json';index=read(index_path)
        assert sha(index_path)==prov['index_sha256'];indices[domain]=dict(path=str(index_path.relative_to(ROOT)),sha256=sha(index_path))
        selected=[t for t in tasks if t['dataset']==domain]
        assert len(selected)==20 and sorted(t['episode_id'] for t in selected)==list(range(20))
        support=set();query=set();independent_support=set();independent_query=set()
        labels=index['image_labels']
        for task in selected:
            assert len(task['image_keys'])==100 and len(set(task['image_keys']))==100
            expected={}
            for role in ['support','query']:
                ids=[i for row in task['assignments'][role] for i in row]
                expected[role]=[disk+':'+str(i) for i in ids]
                for c,row in zip(task['assignments']['class_ids'],task['assignments'][role]):
                    assert len(row)==(5 if role=='support' else 15)
                    assert all(labels[i]==c for i in row)
                (independent_support if role=='support' else independent_query).update(ids)
            assert task['image_keys']==expected['support']+expected['query']
            assert set(expected['support']).isdisjoint(expected['query'])
            for j,key in enumerate(task['image_keys']):
                prefix,i=key.rsplit(':',1);i=int(i);assert prefix==disk
                assert Path(index['image_names'][i])==Path(images[key]['path'])
                (support if j<25 else query).add(i)
        assert support==independent_support and query==independent_query
        used=support|query;all_classes=[]
        total_counts=collections.Counter(labels);used_counts=collections.Counter(labels[i] for i in used);query_counts=collections.Counter(labels[i] for i in query)
        for c,name in enumerate(index['label_names']):
            ids={i for i,y in enumerate(labels) if y==c}
            never_any=len(ids-used);never_query=len(ids-query)
            assert never_any==total_counts[c]-used_counts[c] and never_query==total_counts[c]-query_counts[c]
            all_classes.append(dict(class_id=c,class_name=name,total=len(ids),core80_seen_any=len(ids&used),core80_seen_support=len(ids&support),
                                    core80_seen_query=len(ids&query),never_any_upper_bound=never_any,never_query_upper_bound=never_query,
                                    core_already_blocks_fully_unseen_5shot15query=never_any<20,
                                    core_already_blocks_15new_query_images=never_query<15))
        result[domain]=dict(total_images=len(labels),core_task_count=20,core_seen_any=len(used),core_seen_query=len(query),per_class=all_classes,
                            blocked_fully_unseen_classes=[r['class_name'] for r in all_classes if r['core_already_blocks_fully_unseen_5shot15query']],
                            blocked_new_query_classes=[r['class_name'] for r in all_classes if r['core_already_blocks_15new_query_images']])
    assert result['ISIC 2018 Task 3']['blocked_fully_unseen_classes']==['DF','VASC']
    assert result['ISIC 2018 Task 3']['blocked_new_query_classes']==['DF']
    report=dict(date='2026-10-20',created_at_UTC=datetime.now(timezone.utc).isoformat(),status='completed_independent_count_audited',
                purpose='Check a necessary condition for later image-independent confirmation before promising fresh tasks;does not changecurrentcontrol orbenchmark.',
                source_run=str(source.relative_to(ROOT)),domains=result,required_images_per_class=dict(support=5,query=15,total=20),
                interpretation={
                    'confirmed_constraint':'Fromthedefinitecore80exposurealone,ISIC2018Task3DFhas6never-seenimages andVASC17. Botharebelow20. DFhas12imagesneverpreviouslyusedasquery,below15evenifoldsupportimageswereallowed.',
                    'one_sided_certificate':'ThecomplementsareUPPERBOUNDSofthetrulyfreshpoolsbecauseotherworkspaceexposureswerenotfullyinventoried. Toofewhereprovesinfeasibilityfortheseclassesunderthespecifiedpool/claim;sufficientremaininghereDOESNOTcertifyfreshness.',
                    'scope':'No newimage-independentconfirmationmanifestcreated. Full7classsamplingcannotbeclaimedtohavecompletelyunseenimagesunder5shot15queryfromthissameISICpool. Selectingonlytheother5classeswouldchangetheclasspool;thisauditdoesnotdosoorapproveit.',
                    'unchanged_protocol':'Noimagesdownloaded,removed,resplitorrelabeled. Existingfixedtaskdevelopmentanalyses remainvalidwiththeirdeclaredscope. No automaticchangeofdataset,querycount,patient/lesionclaimorvalidationpolicy.',
                    'not_scientific_rejection':'Thisisavalidation-designconstraint,not evidenceagainst anidea orreason tostop theongoingseedcontrol. Futureconfirmationclaims muststateactualexposureandsampling.'},
                provenance=dict(git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],python=sys.version,platform=platform.platform(),
                                script_sha256=sha(__file__),indices=indices,source_hashes={p:sha(source/p) for p in ['metadata.json','tasks.json','images.json','audit.json']}),
                audit=dict(index_hashes_match_source=True,image_paths_and_class_labels_match=True,independent_assignment_sets_and_Counter_counts_agree=True,
                           exhaustive_workspace_exposure_inventory=False,patient_lesion_independence_checked=False),
                CPU_seconds=time.monotonic()-start,CPU_cap_seconds=30,GPU_seconds=0,new_training=0,query_prediction_or_accuracy_reads=0,raw_image_reads=0,random_seed=None,
                goal_status='active_incomplete')
    out=ROOT/'experiments/results/confirmation_image_feasibility_20261020.json';out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=report['status'],output=str(out.relative_to(ROOT)),blocked_ISIC_classes=result['ISIC 2018 Task 3']['blocked_fully_unseen_classes'],CPU_seconds=report['CPU_seconds']),ensure_ascii=False))


if __name__=='__main__':main()
