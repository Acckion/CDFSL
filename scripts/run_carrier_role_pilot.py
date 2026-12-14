"""Frozen carrier gate and geometric role diagnostic on the saved support panel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[1]
ROLES = ['core', 'boundary', 'context']
METHODS = ['unconstrained', 'carrier', 'carrier_free_roles', 'carrier_typed_roles']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def clean(v):
    if isinstance(v, np.ndarray): return clean(v.tolist())
    if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)): return float(v) if np.isfinite(v) else None
    if isinstance(v, np.integer): return int(v)
    return v


def write(path, v): path.write_text(json.dumps(clean(v), indent=2) + '\n')


def morph(m, r, grow):
    return np.asarray(Image.fromarray(m.astype('uint8') * 255).filter(
        (ImageFilter.MaxFilter if grow else ImageFilter.MinFilter)(2 * r + 1))) > 0


def roles(mask):
    core = morph(mask, 5, False)
    return [core, mask & ~core, morph(mask, 5, True) & ~mask]


def role_desc(mask, patch):
    if mask.sum() < 8: return None
    resized = np.asarray(Image.fromarray(mask).resize((224, 224), Image.Resampling.NEAREST)).astype('float64')
    weights = resized.reshape(14, 16, 14, 16).mean((1, 3)).reshape(-1)
    if weights.sum() == 0: return None
    d = weights @ patch.astype('float64') / weights.sum()
    n = np.linalg.norm(d)
    return d / n if n > 1e-12 else None


def attrs(rgb, a, b, carrier):
    lum = rgb.astype('float64') @ np.array([.299, .587, .114]) / 255
    gy, gx = np.gradient(lum); edge = np.hypot(gx, gy)
    if a.sum() < 8 or b.sum() < 8: return [None, None, float(carrier.mean())]
    return [float(lum[a].mean() - lum[b].mean()), float(edge[a].mean() - edge[b].mean()), float(carrier.mean())]


def crop(rgb, mask):
    ys, xs = np.where(mask); h, w = mask.shape
    px = int(np.ceil(.1 * (xs.max() - xs.min() + 1)))
    py = int(np.ceil(.1 * (ys.max() - ys.min() + 1)))
    box = (max(0, xs.min()-px), max(0, ys.min()-py), min(w, xs.max()+px+1), min(h, ys.max()+py+1))
    view = np.full_like(rgb, 127); view[mask] = rgb[mask]
    im = Image.fromarray(view).crop(box)
    return ImageOps.pad(im, (224, 224), method=Image.Resampling.BICUBIC, color=(127, 127, 127))


def overlap(a, b):
    n = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / n) if n else None


def medoid(obs, ids, gate, smoke):
    bank = [(k, [j for j in range(len(obs[k, 'original']['descriptors']))
                 if not gate or obs[k, 'original']['margin'][j] > 0]) for k in ids]
    bank = [(k, js) for k, js in bank if js]
    if len(bank) < 2:
        if smoke and len(bank) == 1: return {'row': bank[0][0], 'candidate': bank[0][1][0], 'score': 1., 'smoke_self_reference_only': True}
        return None
    scores = []
    for k, js in bank:
        for j in js:
            d = obs[k, 'original']['descriptors'][j]
            score = np.mean([np.max(obs[q, 'original']['descriptors'][qs] @ d) for q, qs in bank if q != k])
            scores.append({'row': k, 'candidate': j, 'score': float(score)})
    return max(scores, key=lambda x: x['score'])


def direction_pairs(rows, results, dataset, method):
    indexed = {(r['class_slot'], r['support_position']): results[r['row']][method]['selected'].get('original')
               for r in rows if r['dataset'] == dataset}
    pairs = []
    for a in range(5):
        for b in range(a+1, 5):
            diffs = []
            for pos in [0, 1]:
                aa, bb = indexed.get((a, pos)), indexed.get((b, pos))
                diffs.append(np.asarray(aa['attributes'], float) - np.asarray(bb['attributes'], float)
                             if aa is not None and bb is not None else np.full(3, np.nan))
            agree = [bool(x*y > 0) if np.isfinite(x+y) and abs(x) > 1e-8 and abs(y) > 1e-8 else None
                     for x, y in zip(*diffs)]
            pairs.append({'classes': [a, b], 'generation_difference': diffs[0], 'audit_difference': diffs[1], 'agreement': agree})
    return pairs


def synthetic_check():
    m = np.zeros((64, 64), bool); m[10:54, 10:54] = True
    rr = roles(m); a = np.full((64, 64, 3), 100, 'uint8'); b = a.copy(); b[rr[0]] = 180
    x = np.array(attrs(a, rr[0], rr[1], m)); y = np.array(attrs(b, rr[0], rr[1], m))
    z = np.array(attrs(b[:, ::-1], rr[0][:, ::-1], rr[1][:, ::-1], m[:, ::-1]))
    assert abs(y[0] - x[0] - 80/255) < 1e-12 and np.max(abs(y-z)) < 1e-12
    return {'synthetic_core_luminance_difference': float(y[0]-x[0]), 'expected': 80/255,
            'synthetic_flip_drift': abs(y-z).tolist(), 'interpretation': 'operator arithmetic only'}


def standard_blocks(blocks, x, causal=False):
    for block in blocks:
        y=block.ln_1(x)
        mask=block.attn_mask.to(device=x.device,dtype=x.dtype) if causal else None
        x=x+block.attn(y,y,y,need_weights=False,attn_mask=mask)[0]
        x=x+block.mlp(block.ln_2(x))
    return x


def standard_text(model, tokens):
    x=model.token_embedding(tokens)+model.positional_embedding
    x=standard_blocks(model.transformer.resblocks,x.permute(1,0,2),True).permute(1,0,2)
    x=model.ln_final(x)
    return x[torch.arange(len(tokens),device=tokens.device),tokens.argmax(-1)]@model.text_projection


def standard_image(model, images):
    v=model.visual;x=v.conv1(images).flatten(2).transpose(1,2)
    cls=v.class_embedding.expand(len(x),1,-1)
    x=v.ln_pre(torch.cat([cls,x],1)+v.positional_embedding).permute(1,0,2)
    x=standard_blocks(v.transformer.resblocks,x)
    return v.ln_post(x[0])@v.proj


def scripted_cpu_float(model):
    # Repair publisher trace device/dtype constants, as in the earlier verified cache extractor.
    for module in list(model.modules())+[model.encode_text,model.encode_image]:
        try:graphs=[module.graph]
        except (AttributeError,RuntimeError):continue
        for graph in graphs:
            for node in graph.findAllNodes('prim::Constant'):
                if node.hasAttribute('value') and node.kindOf('value')=='s' and node.s('value').startswith('cuda'):node.s_('value','cpu')
            for node in graph.findAllNodes('aten::to'):
                inputs=list(node.inputs())
                for i in [1,2]:
                    if i>=len(inputs):continue
                    constant=inputs[i].node()
                    if constant.hasAttribute('value') and constant.kindOf('value')=='i' and constant.i('value')==5:constant.i_('value',6)
    return model.float().eval()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--smoke', action='store_true'); args = ap.parse_args()
    start = time.monotonic(); cp = ROOT/'experiments/configs/carrier_role_pilot.json'; cfg = json.loads(cp.read_text())
    src = ROOT/cfg['reference_run']; upstream = json.loads((src/'metadata.json').read_text())
    out = ROOT/'experiments/runs'/ (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_carrier_role'+('_smoke' if args.smoke else ''))
    out.mkdir(parents=True); print(out, flush=True)
    meta = {'status': 'running', 'config': cfg, 'command': [sys.executable]+sys.argv, 'smoke': args.smoke,
            'git_commit': subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
            'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
            'query_images_loaded': 0, 'training': False, 'failures': [], 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
    def save():
        meta['elapsed_seconds'] = time.monotonic()-start; write(out/'metadata.json', meta)
    def budget():
        assert time.monotonic()-start < cfg['budget']['smoke_seconds' if args.smoke else 'panel_seconds']
        meta['peak_gpu_allocated_gib'] = torch.cuda.max_memory_allocated()/2**30
        assert meta['peak_gpu_allocated_gib'] <= cfg['budget']['max_gpu_allocated_gib']
    try:
        torch.set_num_threads(2); torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.is_available(), 'CUDA unavailable; no substitution'
        meta.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                    driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'], text=True).splitlines()[0])
        torch.cuda.set_per_process_memory_fraction(4*2**30/torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.reset_peak_memory_stats()
        assert upstream['status'] == 'completed' and json.loads((src/'independent_audit.json').read_text())['status'] == 'passed'
        meta['upstream_hashes'] = {n: sha(src/n) for n in ['metadata.json','panel.json','independent_audit.json','visual_review.json']}
        meta['weights'] = {}
        for kind, record in upstream['weights'].items():
            assert sha(record['path']) == record['sha256']; meta['weights'][kind] = record
        assert sha(ROOT/cfg['clip_weights']) == cfg['clip_sha256']
        meta['weights']['clip'] = {'path': str(ROOT/cfg['clip_weights']), 'sha256': cfg['clip_sha256']}
        rows = json.loads((src/'panel.json').read_text())
        rows = [dict(r, row=k) for k, r in enumerate(rows) if not args.smoke or k in [0,10,20,30]]
        meta['data_sources'] = upstream['data_sources']; obs = {}; cache_hashes = {}
        for r in rows:
            assert sha(r['path']) == r['file_sha256']
            ip = ROOT/'datasets'/r['disk']/'novel.json'; mp = ip.with_name('episodes_5shot_seed0.json')
            assert sha(ip) == upstream['data_sources'][r['dataset']]['index_sha256']
            assert sha(mp) == upstream['data_sources'][r['dataset']]['manifest_sha256']
            ep = json.loads(mp.read_text())['episodes'][0]
            assert r['image_id'] == ep['support'][r['class_slot']][r['support_position']]
            assert r['image_id'] not in {x for c in ep['query'] for x in c}
            for view in ['original','flip','repeat']:
                key = f'{r["row"]:03d}_{view}'; path = src/(key+'.npz')
                if not path.exists(): continue
                assert sha(path) == json.loads((src/(key+'.json')).read_text())['cache_sha256']
                cache_hashes[key] = sha(path)
                with np.load(path) as z: obs[r['row'],view] = {k: z[k] for k in z.files}
        meta['cache_hashes'] = cache_hashes; write(out/'panel.json', rows)
        for path in [Path(__file__), cp, ROOT/'docs/CARRIER_ROLE_PILOT.md', ROOT/'scripts/audit_carrier_role_pilot.py']:
            (out/path.name).write_bytes(path.read_bytes()); meta[path.name+'_sha256']=sha(path)
        (out/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD'], cwd=ROOT))
        (out/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--porcelain'], cwd=ROOT))
        (out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
        write(out/'synthetic_check.json', synthetic_check()); save(); budget()
        sys.path.insert(0, str(ROOT/'clip_baseline'))
        import clip
        from clip.model import build_model
        jit = torch.jit.load(str(ROOT/cfg['clip_weights']), map_location='cpu').eval()
        model = build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False)
        jit=scripted_cpu_float(jit)
        tokens = []; text_indices = {}
        for dataset, prompts in cfg['carrier_prompts'].items():
            ix = len(tokens); tokens += prompts['positive'] + prompts['negative']; text_indices[dataset] = [ix, ix+len(prompts['positive']),len(tokens)]
        with torch.inference_mode():
            tokenized=clip.tokenize(tokens)
            text=standard_text(model,tokenized.cuda()).float()
            official_text=jit.encode_text(tokenized).float()
            torch.testing.assert_close(text.cpu(),official_text,rtol=1e-4,atol=2e-5)
            meta['official_text_max_abs_difference']=float((text.cpu()-official_text).abs().max())
            text=torch.nn.functional.normalize(text,dim=-1).cpu().numpy()
        np.savez_compressed(out/'text_features.npz', features=text); write(out/'text_prompts.json', {'prompts':tokens, 'indices':text_indices})
        allscores = {}; rowmap={r['row']:r for r in rows}; parity_done=False
        for (k, view), ob in obs.items():
            views = [crop(ob['rgb'], m) for m in ob['masks']]
            encoded=[]
            for offset in range(0,len(views),16):
                ims = views[offset:offset+16]
                tensor = torch.tensor(np.stack([np.asarray(im) for im in ims]).copy(), device='cuda').permute(0,3,1,2).float()/255
                tensor=(tensor-tensor.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None])/tensor.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
                with torch.inference_mode(): ft=standard_image(model,tensor).float()
                if not parity_done:
                    with torch.inference_mode(): expected=jit.visual(tensor[:2].cpu()).float()
                    torch.testing.assert_close(ft[:2].cpu(), expected, rtol=1e-4, atol=2e-5)
                    meta['official_visual_max_abs_difference']=float((ft[:2].cpu()-expected).abs().max()); parity_done=True
                    meta['official_parity_trace_repair']='CPU and float32 constant repair; standard visual and causal text forwards, adaptation code not invoked'
                encoded.extend(torch.nn.functional.normalize(ft, dim=-1).cpu().numpy()); budget()
            features=np.stack(encoded) if encoded else np.zeros((0,text.shape[1]),np.float32)
            p, n, end=text_indices[rowmap[k]['dataset']]
            scores=features@text[p:end].T
            margin=scores[:,:n-p].mean(1)-scores[:,n-p:].max(1) if len(scores) else np.zeros(0,np.float32)
            ob['margin']=margin
            key=f'{k:03d}_{view}'; np.savez_compressed(out/(key+'_clip.npz'),features=features)
            allscores[key]={'cosines': scores, 'margin':margin,'accepted_candidates':np.flatnonzero(margin>0)}
            if views:
                sheet=Image.new('RGB',(224*len(views),224));
                for j,im in enumerate(views): sheet.paste(im,(224*j,0))
                sheet.save(out/(key+'_clip_views.png'))
        del jit,model; torch.cuda.empty_cache(); write(out/'candidate_scores.json',allscores)
        results={r['row']:{m:{'selected':{}} for m in METHODS} for r in rows}; references={}; templates={}
        for dataset in cfg['carrier_prompts']:
            ids=[r['row'] for r in rows if r['dataset']==dataset]
            gen=[r['row'] for r in rows if r['dataset']==dataset and r['support_position']==0]
            refs={m:medoid(obs,gen,m=='carrier',args.smoke) for m in METHODS[:2]}; references[dataset]=refs
            for m in METHODS[:2]:
                ref=refs[m]; d=obs[ref['row'],'original']['descriptors'][ref['candidate']] if ref else None
                for k in ids:
                    for view in ['original','flip','repeat']:
                        if (k,view) not in obs: continue
                        ob=obs[k,view]; js=np.arange(len(ob['masks']))
                        if m=='carrier': js=js[ob['margin']>0]
                        selected=None
                        if d is not None and len(js):
                            j=int(js[np.argmax(ob['descriptors'][js]@d)]); mask=ob['masks'][j]
                            selected={'candidate':j,'similarity':float(ob['descriptors'][j]@d),
                                      'attributes':attrs(ob['rgb'],mask,morph(mask,5,True)&~mask,mask)}
                        results[k][m]['selected'][view]=selected
            rolebank={};
            for k in ids:
                for view in ['original','flip','repeat']:
                    c=results[k]['carrier']['selected'].get(view)
                    if c is not None:
                        ob=obs[k,view]; rr=roles(ob['masks'][c['candidate']])
                        rolebank[k,view]=[(mask,role_desc(mask,ob['patch_features'])) for mask in rr]
            template={}
            for wanted in range(2):
                avail=[k for k in gen if (k,'original') in rolebank and rolebank[k,'original'][wanted][1] is not None]
                if len(avail)>=2:
                    scored=[(k,float(np.mean([rolebank[k,'original'][wanted][1]@rolebank[q,'original'][wanted][1] for q in avail if q!=k]))) for k in avail]
                    k,score=max(scored,key=lambda x:x[1]); template[ROLES[wanted]]={'row':k,'score':score}
                elif args.smoke and len(avail)==1: template[ROLES[wanted]]={'row':avail[0],'score':1.,'smoke_self_reference_only':True}
                else: template[ROLES[wanted]]=None
            templates[dataset]=template
            for k in ids:
                for view in ['original','flip','repeat']:
                    if (k,view) not in obs: continue
                    for m in METHODS[2:]:
                        selection=None; chosen=[]; similarities=[]
                        if (k,view) in rolebank and all(template.values()):
                            rr=rolebank[k,view]
                            for wanted in range(2):
                                d=rolebank[template[ROLES[wanted]]['row'],'original'][wanted][1]
                                allowed=[wanted] if m=='carrier_typed_roles' else list(range(3))
                                allowed=[j for j in allowed if rr[j][1] is not None]
                                if not allowed: break
                                j=max(allowed,key=lambda j:float(rr[j][1]@d)); chosen.append(j); similarities.append(float(rr[j][1]@d))
                            if len(chosen)==2:
                                c=results[k]['carrier']['selected'][view]; ob=obs[k,view]
                                selection={'candidate':c['candidate'],'chosen_roles':[ROLES[j] for j in chosen], 'role_similarity':similarities,
                                           'attributes':attrs(ob['rgb'],rr[chosen[0]][0],rr[chosen[1]][0],ob['masks'][c['candidate']])}
                        results[k][m]['selected'][view]=selection
            tiles=[]
            for k in ids:
                tile=Image.new('RGB',(600,235),'white'); ob=obs[k,'original']; rgb=ob['rgb']
                for col,m in enumerate(['unconstrained','carrier','carrier_typed_roles']):
                    render=rgb.copy(); s=results[k][m]['selected'].get('original')
                    if s is not None:
                        if col==2:
                            for mask,color in zip(roles(ob['masks'][s['candidate']]),[[30,100,250],[250,50,50],[250,220,30]]):
                                render[mask]=(.5*render[mask]+.5*np.array(color)).astype('uint8')
                        else:
                            mask=ob['masks'][s['candidate']]; render[mask]=(.5*render[mask]+.5*np.array([20,230,90])).astype('uint8')
                    panel=ImageOps.contain(Image.fromarray(render),(195,200),method=Image.Resampling.NEAREST if max(rgb.shape[:2])<=64 else Image.Resampling.BICUBIC)
                    tile.paste(panel,(col*200,30)); ImageDraw.Draw(tile).text((col*200+2,4),f'{k} {m[:12]} '+(str(s['candidate']) if s else 'MISSING'),fill='black')
                tiles.append(tile)
            sheet=Image.new('RGB',(1200,235*((len(tiles)+1)//2)),'white')
            for j,t in enumerate(tiles):sheet.paste(t,((j%2)*600,(j//2)*235))
            sheet.save(out/(rowmap[ids[0]]['disk']+'_carriers_roles.png'))
        write(out/'references.json',references); write(out/'templates.json',templates)
        summary={}; pairresults={}; intersections={}
        for dataset in cfg['carrier_prompts']:
            ids=[r['row'] for r in rows if r['dataset']==dataset]; summary[dataset]={}; pairresults[dataset]={}
            for m in METHODS:
                flips=[]; drifts=[]; repeat=[]; mismatch=0; choices=0; roleious=[[],[]]
                for k in ids:
                    selected=results[k][m]['selected']; a=selected.get('original'); b=selected.get('flip'); c=selected.get('repeat')
                    item=results[k][m]
                    if a and 'chosen_roles' in a:
                        mismatch+=sum(x!=y for x,y in zip(ROLES[:2],a['chosen_roles'])); choices+=2
                    for view,s in [('flip',b),('repeat',c)]:
                        if a is None or s is None: continue
                        ma=obs[k,'original']['masks'][a['candidate']]; mb=obs[k,view]['masks'][s['candidate']]
                        ov=overlap(ma,mb[:,::-1] if view=='flip' else mb)
                        drift=np.abs(np.asarray(a['attributes'],float)-np.asarray(s['attributes'],float)).tolist()
                        item[view+'_iou']=ov; item[view+'_abs_drift']=drift
                        if view=='flip':
                            flips.append(ov); drifts.append(drift)
                            if 'chosen_roles' in a:
                                ra=roles(ma); rb=roles(mb)
                                ri=[overlap(ra[ROLES.index(x)],rb[ROLES.index(y)][:,::-1]) for x,y in zip(a['chosen_roles'],s['chosen_roles'])]
                                item['flip_role_iou']=ri
                                for j,v in enumerate(ri):
                                    if v is not None:roleious[j].append(v)
                        else: repeat.append({'row':k,'iou':ov,'drift':drift})
                pairs=direction_pairs(rows,results,dataset,m); pairresults[dataset][m]=pairs
                counts=[sum(p['agreement'][j] is not None for p in pairs) for j in range(3)]
                wins=[sum(p['agreement'][j] is True for p in pairs) for j in range(3)]
                gaps=[[abs(p['generation_difference'][j]) for p in pairs if p['agreement'][j] is not None] for j in range(3)]
                stats={'original_selected':sum(results[k][m]['selected'].get('original') is not None for k in ids),
                       'flip_pairs':len(flips),'median_flip_iou':float(np.median(flips)) if flips else None,
                       'median_flip_abs_drift':np.nanmedian(np.asarray(drifts,float),axis=0) if drifts else None,
                       'role_mismatches':mismatch,'role_choices':choices,
                       'median_flip_role_iou':[float(np.median(x)) if x else None for x in roleious],
                       'pair_direction_agree':wins,'pair_direction_covered':counts,
                       'median_generation_pair_gap':[float(np.median(x)) if x else None for x in gaps], 'repeat':repeat}
                summary[dataset][m]=stats
            intersections[dataset]={}
            for first,second in [('unconstrained','carrier'),('carrier_free_roles','carrier_typed_roles')]:
                both=[[],[],[]]
                for pa,pb in zip(pairresults[dataset][first],pairresults[dataset][second]):
                    for j in range(3):
                        if pa['agreement'][j] is not None and pb['agreement'][j] is not None:
                            both[j].append({'classes':pa['classes'],'first':pa['agreement'][j],'second':pb['agreement'][j]})
                intersections[dataset][first+'__'+second]=both
        old=json.loads((src/'per_image.json').read_text()); known={}
        for label,ids in [('wrong_background',[2,30,31,35,36,37,38,39]),('plausible_carrier',[0,3,4,5,8,9,20,21,26])]:
            rec=[]
            for k in ids:
                if (k,'original') not in obs: continue
                candidate=old[k]['selected']['original']['candidate']; v=float(obs[k,'original']['margin'][candidate])
                rec.append({'row':k,'candidate':candidate,'margin':v,'accepted':v>0})
            known[label]=rec
        write(out/'known_candidate_gate.json',known); write(out/'per_image.json',results)
        write(out/'summary.json',summary); write(out/'pair_directions.json',pairresults); write(out/'pair_intersections.json',intersections)
        meta.update(status='completed',image_count=len(rows),observation_count=len(obs),frozen_models=True, official_visual_parity='passed' if parity_done else 'no candidates')
        budget(); save(); print(json.dumps({'status':'completed','run':str(out),'seconds':meta['elapsed_seconds'],'peak_gib':meta['peak_gpu_allocated_gib']}),flush=True)
    except BaseException as e:
        meta['status']='failed'; meta['failures'].append({'type':type(e).__name__,'message':str(e)}); save(); raise


if __name__=='__main__': main()
