"""Audit preregistered geometric overlap; never filter on response outcomes."""
import argparse
import json
import sys
from pathlib import Path
import compare_adaptation as base
from geometry_exchange import AMP_CALIPER, COS_CALIPER, PATCH_CALIPER, between_unit_match


def key(e):
    return e['fold'],tuple(e['pair']),e['recipient'],e['unit'],e['kind']


def mean(x): return sum(x)/len(x) if x else None


def ci(values):
    values=[x for x in values if x is not None]
    return base.mean_ci(values) if values else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();run=args.run.resolve()
    meta=json.loads((run/'metadata.json').read_text())
    if meta['status']!='completed' or meta['smoke_only']: raise ValueError('Completed nonsmoke run required')
    reference=base.ROOT/meta['settings']['reference_run']
    output={'status':meta['status'],'run':str(run.relative_to(base.ROOT)),'settings':meta['settings'],
            'git_commit':meta['git_commit'],'weights_sha256':meta['weights_sha256'],
            'elapsed_seconds':meta['elapsed_seconds'],'failures':meta['failures'],
            'ci_definition':'1.96 * population episode std / sqrt(N); one seed; overlap subset only',
            'conditions':[],'per_episode':[],'postprocessor_command':sys.argv,
            'postprocessor_sha256':base.sha256(__file__)}
    records=[]
    for item in meta['completed']:
        r=json.loads((run/item['file']).read_text()); old=json.loads((reference/item['file']).read_text())
        assert r['manifest_sha256']==old['manifest_sha256'] and r['assignments']==old['assignments']
        assert r['selected_image_sha256']==old['selected_image_sha256']
        assert r['query_reference_predictions']==old['query_reference_predictions']
        before={key(e):e for e in old['effects']}
        for e in r['effects']:
            prior=before[key(e)]
            assert abs(e['original_margin']-prior['original_margin'])<1e-5
            m=e['geometry_match']
            assert m['relative_rms_gap']<=AMP_CALIPER and m['cosine_gap']<=COS_CALIPER
            assert m['max_patch_relative_gap']<=PATCH_CALIPER
            held={c*5+e['fold'] for c in range(5)}
            for c,label in [('same',e['recipient_class']),('cross',e['other_class'])]:
                assert e[c]['donor_id'] not in held and e[c]['donor_id']//5==label
                assert len(e[c]['recipient_slots'])==4 and len(e[c]['donor_slots'])==4
            assert e['same']['recipient_slots']==e['cross']['recipient_slots']
            e['reference_contrast']=prior['contrast']
        records.append(r)
        strata={}
        for e in r['effects']:
            strata.setdefault((e['fold'],tuple(e['pair']),e['recipient']),{'selected':[],'random':[]})[e['kind']].append(e)
        extras=[];old_extras=[];comparison_count=0
        for s in strata.values():
            matched=[];previous=[]
            for a in s['selected']:
                for b in s['random']:
                    if between_unit_match(a,b):
                        comparison_count+=1
                        matched.append(a['contrast']-b['contrast'])
                        previous.append(a['reference_contrast']-b['reference_contrast'])
            if matched: extras.append(mean(matched));old_extras.append(mean(previous))
        selected=[e for e in r['effects'] if e['kind']=='selected']
        row={'dataset':r['dataset'],'episode':r['episode_id'],
             'selected_contrast':mean([e['contrast'] for e in selected]),
             'reference_selected_contrast_on_retained_units':mean([e['reference_contrast'] for e in selected]),
             'strict_selected_minus_random':mean(extras),
             'reference_selected_minus_random_same_strata':mean(old_extras),
             'fully_matched_strata':len(extras),'fully_matched_unit_comparisons':comparison_count,
             'selected_attempts':sum(e['kind']=='selected' for e in r['match_attempts']),
             'random_attempts':sum(e['kind']=='random' for e in r['match_attempts']),
             'selected_accepted':len(selected),'random_accepted':len(r['effects'])-len(selected)}
        output['per_episode'].append(row)
    output['peak_gpu_memory_bytes']=max(r['peak_gpu_memory_bytes'] for r in records)
    for dataset in base.DATASETS.values():
        rows=[r for r in output['per_episode'] if r['dataset']==dataset]
        if not rows: continue
        effects=[e for r in records if r['dataset']==dataset for e in r['effects']]
        condition={'dataset':dataset,'episodes':len(rows),
                   'selected_contrast_ci':ci([r['selected_contrast'] for r in rows]),
                   'reference_selected_contrast_retained_ci':ci([r['reference_selected_contrast_on_retained_units'] for r in rows]),
                   'strict_selected_minus_random_ci':ci([r['strict_selected_minus_random'] for r in rows]),
                   'reference_selected_minus_random_same_strata_ci':ci([r['reference_selected_minus_random_same_strata'] for r in rows]),
                   'paired_change_after_matching_ci':ci([r['strict_selected_minus_random']-r['reference_selected_minus_random_same_strata'] for r in rows if r['strict_selected_minus_random'] is not None]),
                   'positive_extra_episodes':sum(r['strict_selected_minus_random'] is not None and r['strict_selected_minus_random']>0 for r in rows),
                   'extra_eligible_episodes':sum(r['strict_selected_minus_random'] is not None for r in rows),
                   **{k:sum(r[k] for r in rows) for k in ['fully_matched_strata','fully_matched_unit_comparisons','selected_attempts','random_attempts','selected_accepted','random_accepted']},
                   'mean_geometry_relative_rms_gap':mean([e['geometry_match']['relative_rms_gap'] for e in effects]),
                   'mean_geometry_cosine_gap':mean([e['geometry_match']['cosine_gap'] for e in effects])}
        output['conditions'].append(condition)
    output['audit']='same image hashes/assignments/reference predictions; original margins agree; every retained donor and caliper checked'
    output['settings_description_correction']={
        'field':'controls',
        'raw_inherited_text':meta['settings']['controls'],
        'actual_controls':'same/cross real donors geometry matched; random nonselected units additionally matched by average geometry',
        'reason':'legacy description inherited from the previous config; explicit caliper fields and executed source define the actual matched protocol'}
    output['limitations']=['observational donor matching restricts overlap; skipped cases are not zero effects',
                           'selected/random controls may have sparse overlap; no generalization beyond covered subset',
                           'geometry matching does not establish semantic correspondence or remove all confounds',
                           'no exchange query classifier or accuracy gain evaluated']
    args.output.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k!='per_episode'},indent=2))


if __name__=='__main__':main()
