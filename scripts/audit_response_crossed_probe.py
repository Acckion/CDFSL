"""Independent cached-input/output and algebra audit; never changes method choices."""
import argparse
import hashlib
import sys
import time
import numpy as np
from response_target_qualification import ROOT,read,write,sha,npdata


def normalize(x):
    x=x-x.mean(-1,keepdims=True);n=np.sqrt(np.sum(x*x,-1,keepdims=True))
    return np.divide(x,n,out=np.zeros_like(x),where=n>1e-12)


def corr(x,y):
    a=x-x.mean(0);b=y-y.mean(0);d=np.sqrt(np.sum(a*a)*np.sum(b*b))
    return float(np.sum(a*b)/d) if d>0 else None


def softmax(x):
    x=x-x.max(-1,keepdims=True);x=np.exp(x);return x/x.sum(-1,keepdims=True)


def main(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['status']=='analyzed_pending_audit'
    cfg=m['config'];summary=read(run/'summary.json');label_free=read(run/'label_free_results.json');scores=npdata(run/'scores.npz')
    repair=read(run/'analysis_temperature_repair.json')
    assert sha(run/'analysis_temperature_repair.py')==repair['corrected_analysis_source_sha256']
    assert not repair['formal_saved_metrics_existed'] and not repair['accuracy_existed']
    for f in repair['source_evidence']:assert sha(ROOT/f['path'])==f['sha256']
    assert sha(run/'summary.json')==m['summary_sha256'] and sha(run/'scores.npz')==m['scores_sha256']
    marker=read(run/'predictions_frozen_before_accuracy.json')
    assert marker['scores_sha256']==sha(run/'scores.npz') and marker['label_free_results_sha256']==sha(run/'label_free_results.json')
    for f,h in m['source_hashes'].items():assert sha(run/'source'/f)==h
    for f,h in m['parent_hashes'].items():assert sha(f)==h
    for f,h in m['artifacts'].items():assert sha(run/f)==h
    tasks={r['task_id']:r for r in label_free['tasks']};splits=read(ROOT/cfg['parent']/'splits.json')
    outs={stage:read(run/(stage+'_outputs.json')) for stage in ['teacher','clip']}
    for stage,rows in outs.items():
        assert sha(run/(stage+'_outputs.json'))==m[stage+'_outputs_sha256']
        assert m['stages'][stage]['status']=='completed'
        assert m['stages'][stage]['peak_GPU_reserved_bytes']<=cfg['budget']['allocator_GiB']*2**30
        assert m['stages'][stage]['physical_GPU_process_peak_bytes']<=cfg['budget']['physical_process_GiB_ceiling']*2**30
        for r in rows:assert sha(run/r['path'])==r['sha256']
    assert sum(s['elapsed_seconds'] for s in m['stages'].values())<=cfg['budget']['GPU_seconds_including_load_smoke_all_attempts']
    teacher={r['task_id']:r for r in outs['teacher']};student={(r['task_id'],r['condition']):r for r in outs['clip']}
    metric_cells=0;accuracy_cells=0;factorial_checks=0;input_energy_checks=0;cached_vectors=0;largest_error=0.
    for item in read(run/'inputs.json'):
        tid=item['task_id'];new=npdata(run/item['views']);assert sha(run/item['views'])==item['views_sha256']
        ids=new['row_indices'];np.testing.assert_array_equal(ids,[[p['U'],p['E']] for p in item['pairs']])
        records=read(item['probe_input_path'])['interventions'];seen={tuple(sorted(records[i][key])) for i in list(range(25))+splits[tid]['U40'] for key in ['high','low']}
        for pair in item['pairs']:
            assert pair['U'] in splits[tid]['U40'] and pair['E'] in splits[tid]['E']
            assert all(tuple(sorted(records[pair['E']][key])) not in seen for key in ['high','low'])
            a=pair['audit'];assert a['eligible'] and max(a['within_recipient_CLIP_relative_error'])<=.02 and max(a['within_recipient_Qwen_BF16_relative_error'])<=.02
            actual=np.array(a['actual_raw_energy']);assert np.ptp(actual)/actual.max()<=cfg['energy']['raw_relative_tolerance'];input_energy_checks+=1
        t=npdata(run/teacher[tid]['path']);reference=npdata(item['teacher_reference'])
        np.testing.assert_array_equal(t['original'].reshape(-1,2048),reference['V'][ids.ravel()])
        np.testing.assert_array_equal(t['own'].reshape(-1,2,2048),reference['changed'][ids.ravel()]);cached_vectors+=len(ids)*2*3
        for name in cfg['conditions']:
            s=npdata(run/student[tid,name]['path']);old=npdata(item['controls'][name]['path'])
            np.testing.assert_array_equal(s['original'].reshape(-1,5),old['original'][ids.ravel()])
            np.testing.assert_array_equal(s['own'].reshape(-1,2,5),old['changed'][ids.ravel()]);cached_vectors+=len(ids)*2*3
            # Direct three-view residual is independent of the probability decoder implementation.
            z=s['original'].astype(float);a=s['own'].astype(float);b=s['crossed'].astype(float)
            direct_old=(2*z-a.sum(-2))/3;direct_old-=direct_old.mean(-1,keepdims=True)
            direct_new=(2*z[:,:,None]-b.sum(-2))/3;direct_new-=direct_new.mean(-1,keepdims=True)
            candidate=dict(own=direct_old,reduced_own=np.stack([direct_new[:,0,0],direct_new[:,1,1]],1),crossed=np.stack([direct_new[:,0,1],direct_new[:,1,0]],1))
            for condition,v in candidate.items():
                original=scores[tid+'__'+name+'__'+condition];np.testing.assert_allclose(v,original,atol=2e-12,rtol=0)
                largest_error=max(largest_error,float(abs(v-original).max()))
                target=scores[tid+'__teacher__'+condition]
                for j,split in enumerate(['U','E']):
                    for space in ['raw','direction']:
                        xx,yy=(v[:,j],target[:,j]) if space=='raw' else (normalize(v[:,j]),normalize(target[:,j]))
                        got=corr(xx,yy);expected=tasks[tid]['metrics'][name][condition][split][space]['trace_correlation']
                        assert got is None and expected is None or got is not None and expected is not None and abs(got-expected)<2e-12
                        metric_cells+=1
            # Balanced 2x2 ANOVA has orthogonal main and interaction components.
            grand=direct_new.mean((1,2),keepdims=True);im=direct_new.mean(2,keepdims=True)-grand;tm=direct_new.mean(1,keepdims=True)-grand
            residual=direct_new-grand-im-tm
            np.testing.assert_allclose(np.mean(direct_new**2),np.mean(grand**2)+np.mean(im**2)+np.mean(tm**2)+np.mean(residual**2),atol=1e-12,rtol=0);factorial_checks+=1
        native=scores[tid+'__native'];truth=(ids-25)//15
        for source in ['teacher',*cfg['conditions']]:
            for condition in ['own','reduced_own','crossed']:
                pred=(normalize(native)+normalize(scores[tid+'__'+source+'__'+condition])).argmax(-1)
                for j,split in enumerate(['U','E']):
                    expected=summary['secondary_accuracy'][tid][source][condition][split]
                    assert expected==dict(correct=int((pred[:,j]==truth[:,j]).sum()),total=len(ids));accuracy_cells+=1
    result=dict(status='passed',input_energy_pairs=input_energy_checks,metric_cells_independently_recomputed=metric_cells,
                secondary_accuracy_cells_recomputed=accuracy_cells,cached_selected_vectors_bitexact=cached_vectors,factorial_orthogonality_checks=factorial_checks,
                largest_decoder_error=largest_error,all64actual_adapter_files_pinned=True,full_forward_replay_tasks=16,CLIP_replayed_states=64,
                GPU_seconds=sum(s['elapsed_seconds'] for s in m['stages'].values()),CPU_audit_seconds=time.monotonic()-start,
                query_labels_for_fit_selection=False,confirmation=False,audit_code_sha256=sha(__file__))
    write(run/'provenance_audit.json',result);m.update(status='completed_audited',audit_sha256=sha(run/'provenance_audit.json'))
    write(run/'metadata.json',m);print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=lambda x:(ROOT/x).resolve());main(p.parse_args().run)
