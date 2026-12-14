"""Independent CPU reconstruction. Does not import the experiment runner."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageFilter, ImageOps

ROOT=Path(__file__).resolve().parents[1]
NAMES=['core','boundary','context']


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()


def expand(mask, width, operation):
    image=Image.fromarray(np.uint8(mask)*255)
    return np.array(image.filter(operation(width)),dtype=np.uint8)>0


def segment_roles(mask):
    inner=expand(mask,11,ImageFilter.MinFilter)
    return [inner,mask & ~inner,expand(mask,11,ImageFilter.MaxFilter)&~mask]


def pool(mask, tokens):
    if np.count_nonzero(mask)<8:return None
    pixels=np.array(Image.fromarray(mask).resize((224,224),resample=Image.Resampling.NEAREST),dtype=np.float64)
    coverage=np.array([pixels[y:y+16,x:x+16].mean() for y in range(0,224,16) for x in range(0,224,16)])
    if coverage.sum()==0:return None
    vec=(tokens.astype(np.float64)*coverage[:,None]).sum(0)/coverage.sum()
    length=np.linalg.norm(vec)
    return vec/length if length>1e-12 else None


def properties(rgb, first, second, mask):
    gray=(rgb[:,:,0]*.299+rgb[:,:,1]*.587+rgb[:,:,2]*.114)/255.
    dy,dx=np.gradient(gray); edges=(dx*dx+dy*dy)**.5
    if first.sum()<8 or second.sum()<8:return [None,None,float(mask.mean())]
    return [float(gray[first].mean()-gray[second].mean()),float(edges[first].mean()-edges[second].mean()),float(mask.mean())]


def close(x,y,tol=1e-8):
    assert np.allclose(np.asarray(x,dtype=float),np.asarray(y,dtype=float),atol=tol,rtol=tol,equal_nan=True),(x,y)


def jaccard(a,b):
    u=(a|b).sum()
    return float((a&b).sum()/u) if u else None


def main():
    ap=argparse.ArgumentParser();ap.add_argument('run');args=ap.parse_args();start=time.monotonic()
    run=Path(args.run);meta=json.loads((run/'metadata.json').read_text());cfg=meta['config'];source=ROOT/cfg['reference_run']
    assert meta['status']=='completed' and meta['query_images_loaded']==0 and meta['training'] is False
    for filename,value in meta['upstream_hashes'].items():assert digest(source/filename)==value
    for value in meta['weights'].values():assert digest(value['path'])==value['sha256']
    rows=json.loads((run/'panel.json').read_text());stored=json.loads((run/'per_image.json').read_text())
    scores=json.loads((run/'candidate_scores.json').read_text());references=json.loads((run/'references.json').read_text())
    templates=json.loads((run/'templates.json').read_text());text=np.load(run/'text_features.npz')['features']
    indices=json.loads((run/'text_prompts.json').read_text())['indices']; observations={};checks=0
    for row in rows:
        assert digest(row['path'])==row['file_sha256']
        name=row['dataset'];p,n,end=indices[name]
        for view in ['original','flip','repeat']:
            key=f'{row["row"]:03d}_{view}'
            if key not in meta['cache_hashes']:continue
            assert digest(source/(key+'.npz'))==meta['cache_hashes'][key]
            with np.load(source/(key+'.npz')) as z:ob={k:z[k] for k in z.files}
            with np.load(run/(key+'_clip.npz')) as z:features=z['features']
            cos=features@text[p:end].T
            if len(cos):
                close(cos,scores[key]['cosines'],2e-6);margins=cos[:,:n-p].mean(1)-cos[:,n-p:].max(1)
                close(margins,scores[key]['margin'],2e-6)
                close(np.linalg.norm(features,axis=1),np.ones(len(features)),2e-6)
                # Check recorded observer views against the independent crop reconstruction.
                sheet=np.asarray(Image.open(run/(key+'_clip_views.png')))
                for j,m in enumerate(ob['masks']):
                    y,x=np.where(m);padx=int(np.ceil(.1*(x.max()-x.min()+1)));pady=int(np.ceil(.1*(y.max()-y.min()+1)))
                    h,w=m.shape;box=(max(0,x.min()-padx),max(0,y.min()-pady),min(w,x.max()+padx+1),min(h,y.max()+pady+1))
                    masked=np.where(m[:,:,None],ob['rgb'],127).astype('uint8')
                    image=ImageOps.pad(Image.fromarray(masked).crop(box),(224,224),method=Image.Resampling.BICUBIC,color=(127,127,127))
                    assert np.array_equal(sheet[:,j*224:(j+1)*224],np.asarray(image))
            else:margins=np.empty(0)
            assert np.array_equal(np.flatnonzero(margins>0),scores[key]['accepted_candidates'])
            ob['margin']=margins;observations[row['row'],view]=ob;checks+=1
    expected={str(row['row']):{} for row in rows};selected_masks={};role_measurements=0
    for domain in cfg['carrier_prompts']:
        domainrows=[r for r in rows if r['dataset']==domain];gen=[r['row'] for r in domainrows if r['support_position']==0]
        for method in ['unconstrained','carrier']:
            bank=[]
            for k in gen:
                ob=observations[k,'original'];js=[j for j in range(len(ob['masks'])) if method=='unconstrained' or ob['margin'][j]>0]
                if js:bank.append((k,js))
            trial=[]
            if len(bank)>1:
                for k,js in bank:
                    for j in js:
                        d=observations[k,'original']['descriptors'][j]
                        trial.append((k,j,float(np.mean([max(observations[q,'original']['descriptors'][qs]@d) for q,qs in bank if k!=q]))))
                best=max(trial,key=lambda x:x[2])
            elif meta['smoke'] and bank:best=(bank[0][0],bank[0][1][0],1.)
            else:best=None
            ref=references[domain][method]
            assert (best is None)==(ref is None)
            if best:assert best[:2]==(ref['row'],ref['candidate']);close(best[2],ref['score'])
            for r in domainrows:
                k=r['row'];expected[str(k)][method]={}
                for view in ['original','flip','repeat']:
                    if (k,view) not in observations:continue
                    ob=observations[k,view];js=[j for j in range(len(ob['masks'])) if method=='unconstrained' or ob['margin'][j]>0]
                    value=stored[str(k)][method]['selected'][view]
                    if not best or not js:assert value is None;expected[str(k)][method][view]=None;continue
                    d=observations[best[0],'original']['descriptors'][best[1]]
                    j=js[int(np.argmax(ob['descriptors'][js]@d))];assert j==value['candidate'];close(float(ob['descriptors'][j]@d),value['similarity'])
                    mask=ob['masks'][j];ring=expand(mask,11,ImageFilter.MaxFilter)&~mask
                    aa=properties(ob['rgb'],mask,ring,mask);close(aa,value['attributes']);expected[str(k)][method][view]=aa
                    selected_masks[k,view,method]=[mask];role_measurements+=1
        rolebank={}
        for r in domainrows:
            k=r['row']
            for view in ['original','flip','repeat']:
                if (k,view,'carrier') not in selected_masks:continue
                mask=selected_masks[k,view,'carrier'][0];masks=segment_roles(mask)
                rolebank[k,view]=[(m,pool(m,observations[k,view]['patch_features'])) for m in masks]
        for wanted in range(2):
            bank=[k for k in gen if (k,'original') in rolebank and rolebank[k,'original'][wanted][1] is not None]
            best=None
            if len(bank)>1:
                best=max([(k,float(np.mean([rolebank[k,'original'][wanted][1]@rolebank[q,'original'][wanted][1] for q in bank if q!=k]))) for k in bank],key=lambda x:x[1])
            elif meta['smoke'] and bank:best=(bank[0],1.)
            ref=templates[domain][NAMES[wanted]];assert (best is None)==(ref is None)
            if best:assert best[0]==ref['row'];close(best[1],ref['score'])
        for r in domainrows:
            k=r['row']
            for method in ['carrier_free_roles','carrier_typed_roles']:
                expected[str(k)][method]={}
                for view in ['original','flip','repeat']:
                    if (k,view) not in observations:continue
                    value=stored[str(k)][method]['selected'][view];chosen=[];ss=[]
                    if (k,view) in rolebank and all(templates[domain].values()):
                        parts=rolebank[k,view]
                        for wanted in range(2):
                            t=rolebank[templates[domain][NAMES[wanted]]['row'],'original'][wanted][1]
                            allow=[wanted] if method=='carrier_typed_roles' else range(3)
                            ranked=[(j,float(parts[j][1]@t)) for j in allow if parts[j][1] is not None]
                            if not ranked:break
                            j,s=max(ranked,key=lambda x:x[1]);chosen.append(j);ss.append(s)
                    if len(chosen)<2:assert value is None;expected[str(k)][method][view]=None;continue
                    assert value['chosen_roles']==[NAMES[j] for j in chosen];close(ss,value['role_similarity'])
                    carrier=selected_masks[k,view,'carrier'][0];aa=properties(observations[k,view]['rgb'],parts[chosen[0]][0],parts[chosen[1]][0],carrier)
                    close(aa,value['attributes']);expected[str(k)][method][view]=aa
                    assert value['candidate']==stored[str(k)]['carrier']['selected'][view]['candidate']
                    selected_masks[k,view,method]=[carrier,parts[chosen[0]][0],parts[chosen[1]][0]];role_measurements+=1
    summary=json.loads((run/'summary.json').read_text());pairs=json.loads((run/'pair_directions.json').read_text())
    for domain in cfg['carrier_prompts']:
        dr=[r for r in rows if r['dataset']==domain];indexed={(r['class_slot'],r['support_position']):r['row'] for r in dr}
        for method in cfg['methods']:
            flips=[];drifts=[];overlaps=[[],[]];repeat=[];mismatches=0;choices=0
            for r in dr:
                k=r['row'];base=expected[str(k)][method].get('original');a=stored[str(k)][method]['selected'].get('original')
                if a and 'chosen_roles' in a:choices+=2;mismatches+=sum(x!=y for x,y in zip(NAMES[:2],a['chosen_roles']))
                for view in ['flip','repeat']:
                    b=expected[str(k)][method].get(view)
                    if base is None or b is None:continue
                    aa=selected_masks[k,'original',method];bb=selected_masks[k,view,method];bb=[m[:,::-1] for m in bb] if view=='flip' else bb
                    ov=jaccard(aa[0],bb[0]);diff=abs(np.asarray(base,float)-np.asarray(b,float))
                    close(ov,stored[str(k)][method][view+'_iou']);close(diff,stored[str(k)][method][view+'_abs_drift'])
                    if view=='flip':
                        flips.append(ov);drifts.append(diff)
                        if len(aa)>1:
                            vals=[jaccard(x,y) for x,y in zip(aa[1:],bb[1:])];close(vals,stored[str(k)][method]['flip_role_iou'])
                            for j,v in enumerate(vals):
                                if v is not None:overlaps[j].append(v)
                    else:repeat.append((k,ov,diff))
            stats=summary[domain][method]
            assert stats['original_selected']==sum(expected[str(r['row'])][method].get('original') is not None for r in dr)
            assert stats['flip_pairs']==len(flips) and stats['role_mismatches']==mismatches and stats['role_choices']==choices
            close(stats['median_flip_iou'],np.median(flips) if flips else None)
            close(stats['median_flip_abs_drift'],np.nanmedian(drifts,axis=0) if drifts else None)
            close(stats['median_flip_role_iou'],[np.median(x) if x else None for x in overlaps])
            for actual,(k,ov,diff) in zip(stats['repeat'],repeat):assert actual['row']==k;close(actual['iou'],ov);close(actual['drift'],diff)
            wins=[0]*3;counts=[0]*3;gaps=[[],[],[]]
            for pair in pairs[domain][method]:
                ca,cb=pair['classes'];diff=[]
                for pos in [0,1]:
                    a=expected[str(indexed[ca,pos])][method]['original'] if (ca,pos) in indexed else None
                    b=expected[str(indexed[cb,pos])][method]['original'] if (cb,pos) in indexed else None
                    diff.append(np.asarray(a,float)-np.asarray(b,float) if a is not None and b is not None else np.full(3,np.nan))
                close(diff[0],pair['generation_difference']);close(diff[1],pair['audit_difference'])
                for j,(x,y) in enumerate(zip(*diff)):
                    valid=np.isfinite(x+y) and abs(x)>1e-8 and abs(y)>1e-8
                    assert pair['agreement'][j]==(bool(x*y>0) if valid else None)
                    if valid:counts[j]+=1;wins[j]+=int(x*y>0);gaps[j].append(abs(x))
            assert wins==stats['pair_direction_agree'] and counts==stats['pair_direction_covered']
            close(stats['median_generation_pair_gap'],[np.median(x) if x else None for x in gaps])
    inter=json.loads((run/'pair_intersections.json').read_text())
    for domain,comparisons in inter.items():
        for name,groups in comparisons.items():
            first,second=name.split('__')
            for j,group in enumerate(groups):
                computed=[{'classes':a['classes'],'first':a['agreement'][j],'second':b['agreement'][j]} for a,b in zip(pairs[domain][first],pairs[domain][second]) if a['agreement'][j] is not None and b['agreement'][j] is not None]
                assert computed==group
    elapsed=time.monotonic()-start;assert elapsed<cfg['budget']['replay_seconds']
    report={'status':'passed','observations':checks,'reconstructed_measurements':role_measurements,'elapsed_seconds':elapsed,
            'auditor_sha256':digest(Path(__file__)),'interpretation':'saved numerical replay; not a fresh CLIP forward or semantic annotation'}
    (run/'independent_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
