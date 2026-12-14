"""Independent block contraction, projected least squares and outcome audit.

This script does not import the candidate's kernel, solver, or summary code.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import signal
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def construct(cache):
    """Contract head-local output tensors before flattening sample/class axes."""
    a = cache['a'].astype(np.float64)
    d = cache['delta'].astype(np.float64)
    f = cache['F'].astype(np.float64)
    d -= d.mean(axis=1, keepdims=True)
    N, C, H, _ = d.shape
    raw = np.zeros((N, C, N, C))
    for head in range(H):
        local = np.einsum('icu,jdu->icjd', d[:, :, head], d[:, :, head])
        raw += local * (a[:, head] @ a[:, head].T)[:, None, :, None]
    raw = raw.reshape(N*C, N*C)
    norm = np.repeat(np.sqrt(raw.diagonal().reshape(N, C).sum(axis=1)), C)
    assert np.all(norm > 1e-10)
    operator = (C-1) * raw / np.outer(norm, norm)
    block = operator.reshape(N, C, N, C)
    scalar = sum(block[:, c, :, c] for c in range(C)) / (C-1)
    B = sum(block[i, :, i, :] for i in range(25)) / 25
    P = np.eye(C) - np.ones((C, C))/C
    F = f @ f.T
    full = (np.kron(F, P) + operator)/2
    scalar_lift = np.kron((F+scalar)/2, P)
    separable = (np.kron(F, P) + np.kron(scalar, B))/2
    assert np.max(abs(block.sum(axis=1))) < 1e-10
    np.testing.assert_allclose(np.diag(operator).reshape(N,C).sum(axis=1), C-1,
                               atol=1e-10, rtol=0)
    assert np.linalg.eigvalsh(operator[:125,:125]).min() > -1e-8
    return dict(full=full, scalar=scalar_lift, separable=separable, F=F,
                operator=operator, trace=scalar, B=B, P=P)


def project(kernel, n=25, C=5):
    """Use explicit support centering projections, not tensor double means."""
    N = len(kernel)//C
    H = np.kron(np.eye(n)-np.ones((n,n))/n, np.eye(C))
    cross = kernel[:, :n*C]
    mean_support_row = cross[:n*C].reshape(n,C,n*C).mean(axis=0)
    return (cross - np.tile(mean_support_row, (N,1))) @ H


def independent_scores(kernel, labels, permutations=None):
    C=5; n=len(labels); N=len(kernel)//C
    y=np.eye(C)[labels]; mean=y.mean(axis=0); target=y-mean
    rhs=[target.ravel()]
    if permutations is not None:
        for p in permutations:
            rhs.append(target[:, np.argsort(p)].ravel())
    k=project(kernel,n,C)
    coefficients=np.linalg.lstsq(k[:n*C]+np.eye(n*C), np.stack(rhs,axis=1), rcond=None)[0]
    prediction=(k@coefficients).reshape(N,C,-1)
    if permutations is None:
        return prediction[:,:,0]+mean
    wrong=np.stack([prediction[:,p,i+1]+mean for i,p in enumerate(permutations)],axis=2)
    return prediction[:,:,0]+mean, wrong


def audit(run):
    started=time.monotonic(); m=read(run/'metadata.json'); s=read(run/'summary.json')
    consumed=m['CPU_prepare_seconds']+sum(stage['elapsed_seconds'] for stage in m['stages'].values())
    remaining=600-consumed; assert remaining>0
    def timeout(*_):
        raise TimeoutError('Fixed600-second CPU budget, including independent audit')
    signal.signal(signal.SIGALRM,timeout); signal.setitimer(signal.ITIMER_REAL,remaining)
    try:
        assert m['stages']['full']['status']=='completed'
        for path,digest in m['source_hashes'].items():
            assert sha(ROOT/path)==digest==sha(run/Path(path).name)
        for path,digest in m['imported_source_sha256'].items():
            assert sha(ROOT/'clip_baseline'/path)==digest
        assert sha(run/'tasks.json')==m['tasks_sha256']
        source=ROOT/m['config']['source_run']
        assert sha(source/'metadata.json')==m['source_metadata_sha256']
        assert sha(source/'audit.json')==m['source_audit_sha256']
        assert sha(source/'images.json')==m['source_images_sha256']
        tasks={t['task_id']:t for t in read(run/'tasks.json')}
        rows=[json.loads(line) for line in (run/'full_tasks.jsonl').read_text().splitlines()]
        smoke=[json.loads(line) for line in (run/'smoke_tasks.jsonl').read_text().splitlines()]
        assert len(rows)==80 and len(smoke)==4 and len(tasks)==80
        ys=np.repeat(np.arange(5),5); yq=np.repeat(np.arange(5),15)
        permutations=[np.array(p) for p in itertools.permutations(range(5))
                      if all(p[i]!=i for i in range(5))]
        assert len(permutations)==44
        expected_rows={r['task_id']:r for r in s['per_episode']}
        recomputed={}; maximum=0.; max_parity=0.; parity_agreement=1.
        for row in rows:
            task=tasks[row['task_id']]; cached=task['tangent_cache']
            assert sha(cached['path'])==cached['sha256']
            assert sha(cached['previous_scalar_scores'])==cached['previous_scalar_scores_sha256']
            assert sha(run/row['output'])==row['output_sha256']
            assert not row['query_labels_passed_to_readout']
            assert row['training_support_indices']==list(range(25))
            assert sha(task['cached']['output'])==task['cached']['output_sha256']
            with np.load(cached['path']) as cache, np.load(run/row['output']) as actual:
                g=construct(cache)
                full,wrong=independent_scores(g['full'],ys,permutations)
                scores=dict(full=full,wrong_mean=wrong.mean(axis=2),wrong_all=wrong,
                            scalar=independent_scores(g['scalar'],ys),
                            separable=independent_scores(g['separable'],ys),
                            F=independent_scores(np.kron(g['F'],g['P']),ys),native=cache['logits'])
                for name,value in scores.items():
                    error=float(np.max(abs(value-actual[name])))
                    maximum=max(maximum,error); assert error<1e-9, (row['task_id'],name,error)
                # Directly conjugate the kernel for two fixed permutations per task.
                for pi in [0,-1]:
                    p=permutations[pi]
                    blocks=g['full'].reshape(100,5,100,5)
                    wrong_kernel=blocks[:,p,:,:][:,:,:,p].reshape(500,500)
                    np.testing.assert_allclose(independent_scores(wrong_kernel,ys),wrong[:,:,pi],
                                               atol=1e-9,rtol=0)
                # Remove every other query: neither their images nor labels are needed.
                for qi in [25,99]:
                    ids=np.concatenate([np.arange(125), np.arange(qi*5,(qi+1)*5)])
                    single=independent_scores(g['full'][np.ix_(ids,ids)],ys)[-1]
                    np.testing.assert_allclose(single,full[qi],atol=1e-9,rtol=0)
                operator_centered=project(g['operator'])[:125]
                separable_centered=project(np.kron(g['trace'],g['B']))[:125]
                diag=dict(B_anisotropy=float(np.linalg.norm(g['B']-g['P'])/np.linalg.norm(g['P'])),
                          support_nonseparability=float(np.linalg.norm(operator_centered-separable_centered)/np.linalg.norm(operator_centered)),
                          B_eigenvalues=np.linalg.eigvalsh(g['B']).tolist())
                for key,value in diag.items():
                    np.testing.assert_allclose(value,row['diagnostics'][key],atol=1e-9,rtol=0)
                with np.load(cached['previous_scalar_scores']) as old:
                    error=float(np.max(abs(scores['scalar']-old['tangent'])))
                    agreement=float(np.mean(scores['scalar'].argmax(1)==old['tangent'].argmax(1)))
                    np.testing.assert_allclose(error,row['scalar_parity']['max_scalar_score_difference_after_class_recentering'],atol=1e-9,rtol=0)
                    assert agreement==row['scalar_parity']['prediction_agreement']
                    max_parity=max(max_parity,error); parity_agreement=min(parity_agreement,agreement)
                accuracy={key:float(100*np.mean(value[25:].argmax(axis=1)==yq))
                          for key,value in scores.items() if key!='wrong_all'}
                for key,value in accuracy.items():
                    assert abs(value-expected_rows[row['task_id']]['accuracy_pp'][key])<1e-10
                recomputed[row['task_id']]=accuracy
        cfg=m['config']; ordered=[next(t['task_id'] for t in tasks.values()
                                      if t['dataset']==domain and t['episode_id']==eid)
                                 for domain in cfg['datasets'] for eid in cfg['episode_ids']]
        rng=np.random.default_rng(2090)
        draws=np.concatenate([rng.choice(np.arange(i*20,(i+1)*20),(4000,20))
                              for i in range(4)],axis=1)
        gates={}
        for ref,comparison in s['comparisons'].items():
            delta=np.array([recomputed[tid]['full']-recomputed[tid][ref] for tid in ordered])
            lo,hi=np.percentile(delta[draws].mean(axis=1),[2.5,97.5])
            np.testing.assert_allclose(delta,comparison['per_episode_pp'],atol=1e-10,rtol=0)
            np.testing.assert_allclose([lo,hi],comparison['paired95'],atol=1e-10,rtol=0)
            assert abs(delta.mean()-comparison['delta_pp'])<1e-10
            gates[ref]=bool(delta.mean()>=(1 if ref in ['native','F'] else .5) and lo>0)
        for domain in cfg['datasets']:
            selected=[t['task_id'] for t in tasks.values() if t['dataset']==domain]
            for name in s['macro_accuracy_pp']:
                mean=np.mean([recomputed[tid][name] for tid in selected])
                assert abs(mean-s['by_dataset'][domain][name])<1e-10
        for name,mean in s['macro_accuracy_pp'].items():
            assert abs(mean-np.mean([value[name] for value in recomputed.values()]))<1e-10
        changes=[s['by_dataset'][domain]['full']-s['by_dataset'][domain]['native'] for domain in cfg['datasets']]
        gates['positive_domains']=sum(change>0 for change in changes)>=2
        gates['worst_domain']=min(changes)>=-1
        assert gates==s['gates'] and all(gates.values())==s['continue_gate_met']
        audit_seconds=time.monotonic()-started
        result=dict(status='passed',independent_scores_max_error=maximum,
                    all80_source_lineages_and_scores_verified=True,
                    normalized_PSD_class_contrast_kernel_verified=True,
                    all44_class_derangements_recomputed=True,
                    direct_conjugation_and_individual_query_isolation_verified=True,
                    support_only_diagnostics_and_paired_gates_recomputed=True,
                    scalar_recentering_max_score_change=max_parity,
                    scalar_recentering_min_task_prediction_agreement=parity_agreement,
                    CPU_audit_seconds=audit_seconds,
                    CPU_total_seconds=consumed+audit_seconds,new_GPU_seconds=0,new_neural_fits=0)
        assert result['CPU_total_seconds']<=600
        write(run/'audit.json',result);m['status']='completed_audited';m['CPU_total_seconds']=result['CPU_total_seconds'];write(run/'metadata.json',m)
        print(json.dumps(result),flush=True)
    except BaseException as error:
        m['failures'].append(dict(stage='audit',type=type(error).__name__,message=str(error),elapsed_seconds=time.monotonic()-started))
        m['status']='audit_failed';write(run/'metadata.json',m);raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path)
    args=parser.parse_args();audit(args.run.resolve())
