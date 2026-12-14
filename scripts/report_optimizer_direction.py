"""Descriptive modality, factor and precision accounting; never changes fixed gates."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path);args=parser.parse_args();start=time.monotonic();run=args.run.resolve()
    m=read(run/'metadata.json');assert m['status']=='completed_audited'
    rs=[json.loads(s) for s in (run/'full_tasks.jsonl').read_text().splitlines()];records=[]
    for r in rs:
        assert sha(run/r['output'])==r['output_sha256']
        with np.load(run/r['output']) as z:
            actual=z['before']-z['after'];ga,gb,gc=[z['gradient_'+k].copy() for k in ['A','B','C']]
            groups={'image':[],'text':[],'coop':[]};factors={'image_A':[],'image_B':[],'text_A':[],'text_B':[],'coop':[]};offset=0
            for p in r['parameter_metadata']:
                n=int(np.prod(p['shape']));key='coop' if p['kind']=='SGD' else 'image' if p['name'].startswith('image_encoder.') else 'text'
                ids=list(range(offset,offset+n));groups[key].extend(ids)
                factors['coop' if key=='coop' else key+('_A' if p['name'].endswith('_A') else '_B')].extend(ids);offset+=n
            def statistics(group):
                result={}
                for name,ids in group.items():
                    ids=np.array(ids);u=actual[ids]
                    result[name]=dict(step_energy_share=float(u@u/(actual@actual)),A_gradient_energy_share=float(ga[ids]@ga[ids]/(ga@ga)),
                        B_gradient_energy_share=float(gb[ids]@gb[ids]/(gb@gb)),C_gradient_energy_share=float(gc[ids]@gc[ids]/(gc@gc)),
                        heldout_cosine_contribution=float(.5*(u@gb[ids]/(np.linalg.norm(actual)*np.linalg.norm(gb))+u@gc[ids]/(np.linalg.norm(actual)*np.linalg.norm(gc)))))
                assert abs(sum(v['heldout_cosine_contribution'] for v in result.values())-r['metrics']['actual']['heldout_descent_cosine'])<1e-10
                return result
            ids=np.array(groups['coop']);p=next(p for p in r['parameter_metadata'] if p['kind']=='SGD');ideal=p['lr']*z['moment'][ids];observed=actual[ids]
            quant=dict(zero_realized_coordinate_fraction=float(np.mean(observed==0)),nonzero_intended_but_zero_realized_fraction=float(np.mean((ideal!=0)&(observed==0))),
                       intended_step_L2=float(np.linalg.norm(ideal)),realized_step_L2=float(np.linalg.norm(observed)),rounding_discrepancy_relative_L2=float(np.linalg.norm(ideal-observed)/np.linalg.norm(ideal)))
            align=lambda v:float(.5*(v@gb/(np.linalg.norm(v)*np.linalg.norm(gb))+v@gc/(np.linalg.norm(v)*np.linalg.norm(gc))))
            records.append(dict(task_id=r['task_id'],dataset=r['dataset'],modality=statistics(groups),factors_descriptive=statistics(factors),CoOp_rounding_descriptive=quant,
                                joint_eval_gradient_A_heldout_cosine=align(ga),native_training_gradient_heldout_cosine=align(z['native_gradient'])))
    average=lambda group:{name:{k:float(np.mean([r[group][name][k] for r in records])) for k in records[0][group][name]} for name in records[0][group]}
    result=dict(scope='Modality reporting was predeclared. Factor, unscaled gradient and CoOp rounding summaries are descriptive followups only; no candidate/gate changes, causal precision or accuracy claim.',
                source_script_sha256=sha(__file__),input_records_sha256=sha(run/'full_tasks.jsonl'),per_task=records,macro_modality=average('modality'),macro_factors=average('factors_descriptive'),
                macro_CoOp_rounding={k:float(np.mean([r['CoOp_rounding_descriptive'][k] for r in records])) for k in records[0]['CoOp_rounding_descriptive']},
                macro_joint_eval_gradient_A_heldout_cosine=float(np.mean([r['joint_eval_gradient_A_heldout_cosine'] for r in records])),
                macro_native_training_gradient_heldout_cosine=float(np.mean([r['native_training_gradient_heldout_cosine'] for r in records])),CPU_seconds=time.monotonic()-start)
    (run/'modality_reporting.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (run/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print(json.dumps({k:result[k] for k in ['macro_modality','macro_factors','macro_CoOp_rounding','macro_joint_eval_gradient_A_heldout_cosine','macro_native_training_gradient_heldout_cosine','CPU_seconds']}),flush=True)


if __name__=='__main__':main()
