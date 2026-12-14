"""CPU state-level nominal CoOp L2 accounting; not an optimizer experiment."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261021T214004_152361Z_reachable_stochastic_objective'
DEST=RUN/'nominal_coop_penalty'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')


assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not DEST.exists()
start=time.monotonic();DEST.mkdir();source=Path(__file__).resolve()
reg=dict(registered_UTC=datetime.now(timezone.utc).isoformat(),
         timing='Thefouractualexplicitlosscomparisonsareknown;checkpointnormsnotyetopened. Descriptiveall-four accounting,no new significance test orgate.',
         inputs_sha256=sha(RUN/'inputs.json'),summary_sha256=sha(RUN/'summary.json'),source_sha256=sha(source),
         lambda_coop=5e-4,formula='R_CoOp(theta)=lambda/2*||prompt_learner.ctx||_2^2;compare J_actual+R_CoOp inbothfixedstates.',
         question='Could the nominal CoOp L2 state penalty reverse the known witness-versus-learned explicit-loss ordering?',
         boundary='This is the ideal scalar potential for coupled CoOp SGD decay. NativeFP16 arithmetic,momentum andtheactualtrajectoryarenot reproduced. LoRA AdamWdecoupleddecayisexplicitlyexcludedfromthisscalar;itcannotbeidentifiedwithafixedisotropicL2penalty. No causalorclassificationconclusion.',
         selection='Allfourfixedcasesandbothregisteredstates;nochoicebynormorqueryoutcome.',
         budget=dict(CPU_seconds=120,host_GiB=2,CPU_threads=2,GPU_seconds=0,new_fits=0),
         environment=dict(torch=torch.__version__,numpy=np.__version__,AdamW_signature=str(inspect.signature(torch.optim.AdamW))))
write(DEST/'registration.json',reg)
results=[];summ={r['task_id']:r for r in read(RUN/'summary.json')['results']}
for item in read(RUN/'inputs.json'):
    states={}
    for name,desc in item['states'].items():
        assert sha(desc['path'])==desc['sha256']
        ck=torch.load(desc['path'],map_location='cpu',weights_only=True)
        ctx=ck['trained']['prompt_learner.ctx'].double().numpy().ravel()
        squared=float(ctx@ctx);independent=float(np.square(ctx).sum())
        assert abs(squared-independent)<1e-10
        j=summ[item['task_id']]['witness' if name=='known_RAW_full_witness' else 'learned']['J_actual']
        states[name]=dict(ctx_squared_norm=squared,nominal_CoOp_L2=.5*reg['lambda_coop']*squared,J_actual=j,J_plus_nominal_CoOp_L2=j+.5*reg['lambda_coop']*squared)
        del ck
    a,b=states['known_RAW_full_witness'],states['learned_RAW_self_reference']
    results.append(dict(task_id=item['task_id'],states=states,
                        witness_minus_learned_nominal_CoOp_L2=a['nominal_CoOp_L2']-b['nominal_CoOp_L2'],
                        witness_minus_learned_J_plus_nominal_CoOp_L2=a['J_plus_nominal_CoOp_L2']-b['J_plus_nominal_CoOp_L2']))
assert time.monotonic()-start<120
out=dict(status='completed_pending_interpretation',registration_sha256=sha(DEST/'registration.json'),results=results,
         CPU_seconds=time.monotonic()-start,GPU_seconds=0,new_fits=0,scope=reg['boundary'],goal_complete=False)
write(DEST/'summary.json',out);print(json.dumps(out,ensure_ascii=False))
