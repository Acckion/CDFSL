"""Frozen synthetic stimuli, question interfaces and support-only readout."""
import math
import numpy as np
from PIL import Image,ImageDraw
from multiimage_support import CODES,INSTRUCTION,messages


def render(color,shape,cfg):
    s=cfg['stimuli'];rng=np.random.default_rng(np.random.SeedSequence([s['seed'],color,shape]))
    cx,cy=128+rng.integers(-8,9,size=2);radius=int(rng.integers(57,67))
    scale=3;image=Image.new('RGB',(256*scale,256*scale),tuple(s['background']));d=ImageDraw.Draw(image)
    fill=tuple(s['rgb'][color]);cx*=scale;cy*=scale;r=radius*scale
    def poly(points):d.polygon([(round(cx+x*r),round(cy+y*r)) for x,y in points],fill=fill)
    if shape==0:d.ellipse((cx-r,cy-r,cx+r,cy+r),fill=fill)
    elif shape==1:d.rectangle((cx-r,cy-r,cx+r,cy+r),fill=fill)
    elif shape==2:poly([(0,-1),(0.95,0.85),(-0.95,0.85)])
    elif shape==3:poly([((1 if k%2==0 else .43)*math.cos(-math.pi/2+k*math.pi/5),(1 if k%2==0 else .43)*math.sin(-math.pi/2+k*math.pi/5)) for k in range(10)])
    elif shape==4:poly([(-.33,-1),(.33,-1),(.33,-.33),(1,-.33),(1,.33),(.33,.33),(.33,1),(-.33,1),(-.33,.33),(-1,.33),(-1,-.33),(-.33,-.33)])
    else:raise ValueError(shape)
    return image.resize((256,256),Image.Resampling.LANCZOS)


def registry(cfg):
    items=[dict(id=f'c{c}_s{s}',color=c,shape=s,split='query' if s==(c+1)%5 else 'support') for c in range(5) for s in range(5)]
    support=[v['id'] for v in items if v['split']=='support'];np.random.default_rng(cfg['reference_order_seed']).shuffle(support)
    return dict(images=items,support_order=support,query_order=[v['id'] for v in items if v['split']=='query'])


def plan(reg):
    probes=[]
    for key in [v['id'] for v in reg['images']]:
        for attr in ['color','shape']:
            for mi in range(2):probes.append(dict(kind='single_fact',key=key,criterion=attr,map_index=mi))
    for kind in ['context_fact','oracle_table','visual_icl']:
        for criterion in ['color','shape']:
            for key in reg['query_order']:
                for mi in range(2):probes.append(dict(kind=kind,key=key,criterion=criterion,map_index=mi))
    for i,p in enumerate(probes):p['probe_id']=f'{i:03d}_{p["kind"]}_{p["criterion"]}_{p["key"]}_m{p["map_index"]}'
    assert len(probes)==160
    return probes


def fact_question(attr,mapping,cfg):
    terms=cfg['stimuli']['colors' if attr=='color' else 'shapes']
    options='; '.join(f'{CODES[mapping[i]]}: {term}' for i,term in enumerate(terms))
    return (f'What is the {attr} of the single solid object in the query image? Answer options: {options}. '
            'Reply with exactly one capital letter: A, B, C, D, or E. Do not add any other text.\nAnswer:')


def probe_messages(probe,reg,pictures,cfg):
    lookup={v['id']:v for v in reg['images']};mapping=cfg['label_maps'][probe['map_index']];criterion=probe['criterion'];key=probe['key']
    if probe['kind']=='single_fact':return [dict(role='user',content=[dict(type='text',text='Query image:\n'),dict(type='image',image=pictures[key]),dict(type='text',text='\n'+fact_question(criterion,mapping,cfg))])]
    if probe['kind']=='oracle_table':
        def facts(k):
            item=lookup[k];return f"color={cfg['stimuli']['colors'][item['color']]}, shape={cfg['stimuli']['shapes'][item['shape']]}"
        text=INSTRUCTION+'\n'
        for i,k in enumerate(reg['support_order']):text+=f'Reference {i+1:02d}: {facts(k)}; Class code: {CODES[mapping[lookup[k][criterion]]]}\n'
        text+=f'Query (class code not given): {facts(key)}\nIts class code is:'
        return [dict(role='user',content=[dict(type='text',text=text)])]
    context=[(pictures[k],CODES[mapping[lookup[k][criterion]]]) for k in reg['support_order']]
    out=messages(context,pictures[key])
    if probe['kind']=='context_fact':out[0]['content'][-1]['text']='\n'+fact_question(criterion,mapping,cfg)
    return out


def measured_features(records,reg):
    result=[]
    for item in reg['images']:
        chunks=[]
        for attr in ['color','shape']:
            pair=[r for r in records if r['kind']=='single_fact' and r['key']==item['id'] and r['criterion']==attr]
            assert len(pair)==2;chunks.append(np.mean([r['canonical_probabilities'] for r in pair],axis=0))
        result.append(np.concatenate(chunks))
    return np.asarray(result,np.float64)


def readout(features,reg):
    lookup={v['id']:i for i,v in enumerate(reg['images'])};si=[lookup[k] for k in reg['support_order']];qi=[lookup[k] for k in reg['query_order']]
    x=features[si];q=features[qi];mean=x.mean(0);x=x-mean;q=q-mean;output={}
    for attr in ['color','shape']:
        # No true query facts or labels enter this fit.
        y=np.eye(5)[[reg['images'][i][attr] for i in si]]
        output[attr]=(q@x.T)@np.linalg.solve(x@x.T+np.eye(len(si)),y-y.mean(0))+y.mean(0)
    return output


def summarize(records,reg,cfg):
    look={v['id']:v for v in reg['images']};acc={};consistency={}
    for kind in ['single_fact','context_fact','oracle_table','visual_icl']:
        acc[kind]={};consistency[kind]={}
        for attr in ['color','shape']:
            rows=[r for r in records if r['kind']==kind and r['criterion']==attr]
            keys=sorted({r['key'] for r in rows});correct=[];same=[]
            for key in keys:
                pair=sorted([r for r in rows if r['key']==key],key=lambda r:r['map_index']);assert len(pair)==2
                correct.append(int(np.mean([r['canonical_probabilities'] for r in pair],axis=0).argmax())==look[key][attr])
                same.append(pair[0]['canonical_prediction']==pair[1]['canonical_prediction'])
            acc[kind][attr]=float(np.mean(correct));consistency[kind][attr]=float(np.mean(same))
    features=measured_features(records,reg);scores=readout(features,reg);pred={k:v.argmax(1) for k,v in scores.items()}
    truths={k:np.array([look[key][k] for key in reg['query_order']]) for k in ['color','shape']}
    measured={k:float(np.mean(pred[k]==truths[k])) for k in pred};both=int(np.sum((pred['color']==truths['color'])&(pred['shape']==truths['shape'])))
    visual=np.mean(list(acc['visual_icl'].values()));g=cfg['fixed_gates']
    tests=dict(single_facts=min(acc['single_fact'].values())>=g['single_fact_min_accuracy_each_attribute'],
               fact_renaming=min(consistency['single_fact'].values())>=g['single_fact_min_renaming_consistency_each_attribute'],
               contextual_facts=np.mean(list(acc['context_fact'].values()))>=g['context_fact_min_accuracy'],
               perfect_fact_reasoning=np.mean(list(acc['oracle_table'].values()))>=g['oracle_table_min_accuracy'],
               direct_visual_failure=visual<=g['visual_icl_max_accuracy_for_failure_screen'],
               measured_facts=np.mean(list(measured.values()))>=g['measured_fact_ridge_min_accuracy'],
               measured_advantage=100*(np.mean(list(measured.values()))-visual)>=g['measured_fact_minus_visual_min_pp'],
               both_criteria=both>=g['measured_fact_min_queries_correct_under_both_criteria'])
    visual_both=0
    for key in reg['query_order']:
        visual_both+=all(int(np.mean([r['canonical_probabilities'] for r in records if r['kind']=='visual_icl' and r['key']==key and r['criterion']==attr],axis=0).argmax())==look[key][attr] for attr in ['color','shape'])
    return dict(accuracy=acc,renaming_consistency=consistency,measured_fact_ridge_accuracy=measured,measured_fact_ridge_scores={k:v.tolist() for k,v in scores.items()},
                measured_fact_queries_both_criteria_correct=both,visual_icl_queries_both_criteria_correct=visual_both,
                gates={k:bool(v) for k,v in tests.items()},continue_gate_met=all(tests.values()),
                decision='Controlled component-versus-composition gap warrants a real-image prerequisite study; no target gain or novel-mechanism claim.' if all(tests.values()) else 'Fixed controlled integration-deficit screen failed; do not attribute prior natural-image failure to this mechanism or promote a new observer.',
                scope=cfg['scope'],limits=cfg['limits'])
