"""Independent selection and eligibility audit; never calculates classification."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(Path(p).read_text())


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    start=time.monotonic();run=Path(sys.argv[1]).resolve();replay=Path(sys.argv[2]).resolve()
    cfg=read(run/'reference_attribute_value_pilot.json');meta=read(run/'metadata.json');mm=read(run/'blinded_mapping_private.json')
    boxes=read(run/'reference_boxes.json');summary=read(run/'eligibility_summary.json');tasks=read(run/'tasks.json')
    assert sha(run/'reference_attribute_value_pilot.json')==summary['config_sha256']==meta['config_sha256']
    assert sha(run/'reference_boxes.json')==summary['boxes_sha256']
    assert sha(run/'blinded_mapping_private.json')==summary['mapping_sha256']==meta['blinded_mapping_sha256']
    assert sha(run/'clip_features.npz')==meta['feature_cache_sha256']
    assert tasks==read(replay/'tasks.json')
    assert mm==read(replay/'blinded_mapping_private.json')
    old=np.load(run/'clip_features.npz');new=np.load(replay/'clip_features.npz')
    assert old.files==new.files
    maxdiff=max(float(np.max(abs(old[k]-new[k]))) for k in old.files)
    assert maxdiff<=1e-7
    sr=read(replay/'all_support_rows.json');f=np.load(replay/'all_support_features.npz')['features'];rm=read(replay/'metadata.json')
    assert sha(replay/'all_support_features.npz')==rm['all_support_features_sha256']
    assert len(sr)==200 and f.shape==(200,512)
    seen=set();expected=[]
    for disk,name in cfg['datasets'].items():
        ip=ROOT/'datasets'/disk/'novel.json';mp=ip.with_name(cfg['manifest']);ix=read(ip);manifest=read(mp)
        assert sha(ip)==manifest['index_sha256']==meta['sources'][name]['index_sha256']
        assert sha(mp)==meta['sources'][name]['manifest_sha256']
        for e in cfg['episode_ids']:
            ep=manifest['episodes'][e];ids=[i for c in ep['support']+ep['query'] for i in c];assert len(set(ids))==100
            prototypes=[]
            for c in range(5):
                indices=[i for i,r in enumerate(sr) if r['disk']==disk and r['episode']==e and r['class_slot']==c]
                assert len(indices)==5
                assert [sr[i]['image_id'] for i in indices]==ep['support'][c]
                p=f[indices].mean(0);prototypes.append(p/np.linalg.norm(p))
            scores=np.array(prototypes)@np.array(prototypes).T
            pairs=[(a,b) for a in range(5) for b in range(a+1,5)]
            a,b=sorted(pairs,key=lambda z:(-float(scores[z]),z))[0]
            task=next(t for t in tasks if t['disk']==disk and t['episode']==e)
            assert task['pair_slots']==[a,b]
            np.testing.assert_allclose(task['support_prototype_cosine'],scores[a,b],atol=1e-7)
            tid=tasks.index(task);rr=[r for r in mm if r['task_id']==tid]
            assert len(rr)==30
            support_available=[0,0];query_available=0
            for r in rr:
                cl=[a,b][r['pair_label']];source=ep[r['split']][cl]
                assert r['image_id']==source[r['position']]
                assert r['path']==ix['image_names'][r['image_id']]
                assert ix['image_labels'][r['image_id']]==ep['class_ids'][cl]
                assert sha(r['path'])==r['file_sha256']
                with Image.open(r['path']) as im:im.verify()
                seen.add(r['path']);bb=boxes[r['blind_id']]
                if bb is not None:
                    assert len(bb)==4 and 0<=bb[0]<bb[2]<=1 and 0<=bb[1]<bb[3]<=1
                    if r['split']=='support':support_available[r['pair_label']]+=1
                    else:query_available+=1
            full=support_available==[5,5]
            expected.append({'task_id':tid,'dataset':name,'episode':e,'support_reference_boxable_by_class':support_available,'query_reference_boxable':query_available,'strict_support_complete':full,'query_coverage_upper_bound':query_available if full else 0})
    assert expected==summary['tasks_detail']
    assert len(seen)==summary['unique_images']==239
    assert sum(x['strict_support_complete'] for x in expected)==summary['tasks_with_complete_reference_support']==2
    assert sum(x['query_coverage_upper_bound'] for x in expected)==summary['maximum_evaluable_queries_before_mask_review']==37
    assert summary['maximum_query_coverage']==37/160<.8
    assert sum(v is not None for v in boxes.values())==160
    assert not (run/'classification_summary.json').exists()
    assert summary['classification_results_computed'] is False and summary['accuracy'] is None
    result={'passed':True,'selection_tasks_independently_reconstructed':8,'support_features':200,'image_assignments':240,'unique_files_verified':239,
            'maximum_query_coverage':37/160,'reference_annotation_semantics_verified':False,'classification_computed':False,
            'exact_feature_replay_max_difference':maxdiff,'replay_run':str(replay.relative_to(ROOT)),
            'auditor_sha256':sha(__file__),'summary_sha256':sha(run/'eligibility_summary.json'),'runtime_seconds':time.monotonic()-start}
    (run/'independent_eligibility_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
