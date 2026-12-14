"""One pre-existing no-KD seed control; descriptive, no selection or model changes."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    start=time.monotonic();p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args();run=args.run.resolve()
    reg=read(run/'seed_control_registration.json');source=ROOT/reg['source_run']
    def fail(*_):raise TimeoutError('Registered90second CPU limit')
    signal.signal(signal.SIGALRM,fail);signal.setitimer(signal.ITIMER_REAL,reg['budget']['CPU_seconds'])
    assert sha(run/'results.json')==reg['primary_results_sha256']
    assert read(source/'metadata.json')['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    tasks={t['task_id']:t for t in read(source/'tasks.json')};original=read(run/'tasks.json')
    pred={};pins={};records=[]
    for row in map(json.loads,(source/'full_conditions.jsonl').read_text().splitlines()):
        assert row['condition']=='new_seed' and not row['teacher_used']
        path=source/row['output'];assert sha(path)==row['output_sha256'];pins[str(path)]=sha(path)
        with np.load(path,allow_pickle=False) as z:logits=z['logits'][25:].copy()
        pred[row['task_id']]=logits.argmax(-1).tolist()
        assert pred[row['task_id']]==[max(range(5),key=lambda c:float(z[c])) for z in logits]
    assert len(pred)==72
    rows=[json.loads(s) for s in (run/'per_query.jsonl').read_text().splitlines()]
    for t in original:assert t['image_keys']==tasks[t['task_id']]['image_keys'] and t['assignments']==tasks[t['task_id']]['assignments']
    for r in rows:
        pp=pred[r['task_id']][r['query_position']]
        records.append({**r,'new_seed':pp})
    def report(rr):
        cr=[r for r in rr if r['consensus'] and r['native_correct']];cw=[r for r in rr if r['consensus'] and not r['native_correct']]
        correct=sum(r['new_seed']==r['label'] for r in rr)
        rescued=sum(r['new_seed']==r['label'] and not r['native_correct'] for r in rr)
        broken=sum(r['new_seed']!=r['label'] and r['native_correct'] for r in rr)
        assert correct-sum(r['native_correct'] for r in rr)==rescued-broken
        return {'n':len(rr),'correct':correct,'rescued_vs_native':rescued,'broken_vs_native':broken,
                'right_consensus_n':len(cr),'right_consensus_departures':sum(r['new_seed']!=r['native'] for r in cr),
                'wrong_consensus_n':len(cw),'wrong_consensus_departures':sum(r['new_seed']!=r['native'] for r in cw),
                'wrong_consensus_corrected':sum(r['new_seed']==r['label'] for r in cw)}
    result={'status':'completed_source_and_scalar_argmax_verified','registration':reg,'script_sha256':sha(Path(__file__)),'command':sys.argv,
            'source_metadata_sha256':sha(source/'metadata.json'),'source_audit_sha256':sha(source/'audit.json'),
            'source_conditions_sha256':sha(source/'full_conditions.jsonl'),'source_output_hashes':pins,
            'per_query_source_sha256':sha(run/'per_query.jsonl'),'summary':report(records),
            'by_dataset':{d:report([r for r in records if r['dataset']==d]) for d in sorted({r['dataset'] for r in records})},
            'CPU_seconds':time.monotonic()-start,'GPU_seconds':0,'new_neural_fits':0,
            'limits':'Onepreexistingseedshiftchangesbothinitializationandoptimizer. It isnotanequivalenceanalysis,allseeddistribution,or apureKDintervention. Neverselectthisseedasamethod.'}
    (run/'seed_control.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','summary','by_dataset','CPU_seconds']}))


if __name__=='__main__':main()
