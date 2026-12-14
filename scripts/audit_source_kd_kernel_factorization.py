"""Independent primal/SVD replay of every crossed task-kernel score and cohort."""
import os
import time
import numpy as np

from source_visual_relation_kd import ROOT,read,write,sha,timer
from source_kd_kernel_factorization import CONFIG,cases,BANKS,GRID


def prepare(raw):
    z=np.asarray(raw,dtype=np.float64)
    z=z/np.sqrt(np.sum(z*z,axis=1))[:,None]
    m=np.sum(z[:25],axis=0)/25
    z=z-m
    z=z/np.sqrt(np.sum(z[:25]*z[:25])/25)
    return z


def coefficients(x):
    y=np.zeros((25,5))
    for i in range(25):
        y[i,:]=-.2;y[i,i//5]=.8
    u,v,vt=np.linalg.svd(x[:25],full_matrices=False)
    a=np.eye(25)-(u*(v*v/(1+v*v)))@u.T
    dual=a@y
    primal=vt.T@((v/(1+v*v))[:,None]*(u.T@y))
    return dual,primal


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    cfg=read(CONFIG);timer(cfg['budget']['audit_seconds']);start=time.monotonic();run=ROOT/cfg['parent_run']
    reg=read(run/'kernel_factorization_registration.json')
    for p,h in reg['input_hashes'].items():assert sha(p)==h,p
    result=read(run/'kernel_factorization.json');rows={(r['scope'],r['task_id'],r['bank']):r for r in result['rows']}
    with np.load(run/'kernel_factorization_scores.npz') as z:saved={k:z[k].copy() for k in z.files}
    maximum=0.;maxidentity=0.;checked=0;svds=0
    for c in cases(cfg):
        t=prepare(c['teacher']);tw,tb=coefficients(t);svds+=1;nq=len(t)-25
        truth=np.repeat(np.arange(5),nq//5);teacher=t[25:]@tb+.2
        maximum=max(maximum,float(np.max(abs(teacher-c['archive']['Qwen_scores']))))
        for bank,raw in c['banks'].items():
            s=prepare(raw);sw,sb=coefficients(s);svds+=1
            score=np.stack([teacher,(s[25:]@s[:25].T)@tw+.2,(t[25:]@t[:25].T)@sw+.2,s[25:]@sb+.2])
            old=saved[c['scope']+'__'+c['task']['task_id']+'__'+bank]
            maximum=max(maximum,float(np.max(abs(score-old))));assert np.array_equal(score.argmax(2),old.argmax(2))
            r=rows[c['scope'],c['task']['task_id'],bank]
            correct={g:score[i].argmax(1)==truth for i,g in enumerate(GRID)}
            bc=c['B']==truth;fc=c['F']==truth;tc=teacher.argmax(1)==truth
            for g in GRID:
                assert int(correct[g].sum())==r['correct'][g]
                assert int((~bc&correct[g]).sum())==r['corrects_native'][g]
                assert int((bc&~correct[g]).sum())==r['breaks_native'][g]
            for name,cell in r['cohorts'].items():
                flags={token[0]:int(token[1]) for token in name.split('_')};mask=np.ones(nq,dtype=bool)
                for k,value in flags.items():mask&={'B':bc,'F':fc,'T':tc}[k]==bool(value)
                assert int(mask.sum())==cell['count']
                for g in GRID:assert int((mask&correct[g]).sum())==cell['correct'][g]
            total=score[3]-score[0];a=score[1]-score[0];b=score[3]-score[1]
            identities=[float(np.max(abs(total-a-b))),abs(float(np.mean(total*total))-r['metrics']['function_MSE']),
                        abs(float(np.mean(a*a)+np.mean(b*b)+2*np.mean(a*b))-r['metrics']['function_MSE'])]
            maxidentity=max(maxidentity,*identities);checked+=1
    assert maximum<1e-9 and maxidentity<1e-10 and checked==1152 and svds==1456
    # Recompute aggregate accuracy and error means without importing the analysis reducer.
    for scope,names in [('source',['train','validation']),('target',cfg['datasets'])]:
        for group in names:
            for bank,value in result['groups'][scope][group].items():
                rr=[r for r in rows.values() if r['scope']==scope and r['group']==group and r['bank']==bank]
                for g in GRID:
                    count=sum(r['correct'][g] for r in rr);n=sum(r['nquery'] for r in rr)
                    assert count==value['correct'][g] and abs(100*count/n-value['accuracy_pp'][g])<1e-12
                for k,v in value['mean_metrics'].items():assert abs(sum(r['metrics'][k] for r in rr)/len(rr)-v)<1e-10
    rng=np.random.default_rng(20261028);draws=rng.integers(0,20,size=(4000,4,20))
    for bank in ['real_frozen','real_joint']:
        dif=[[r['correct']['10']-r['correct']['11'] for r in result['rows'] if r['scope']=='target' and r['bank']==bank and r['group']==d] for d in cfg['datasets']]
        values=[]
        for it in range(4000):
            values.append(sum(dif[d][int(i)] for d in range(4) for i in draws[it,d])*100/6000)
        expected=np.quantile(values,[.0125,.9875]);np.testing.assert_allclose(expected,result['target_contrasts'][bank]['CI97_5_pp'],atol=1e-12,rtol=0)
    audit=dict(status='passed_independent_primal_SVD_scores_cells_aggregates_and_intervals',task_bank_grids=checked,
               independent_SVD_solutions=svds,score_max_error=maximum,identity_max_error=maxidentity,
               both_primary_bootstrap_intervals_replayed=True,CPU_seconds=time.monotonic()-start,GPU_seconds=0,new_neural_fits=0,
               script_sha256=sha(__file__),result_sha256=sha(run/'kernel_factorization.json'),scores_sha256=sha(run/'kernel_factorization_scores.npz'),goal_complete=False)
    write(run/'kernel_factorization_audit.json',audit);print(audit,flush=True)


if __name__=='__main__':main()
