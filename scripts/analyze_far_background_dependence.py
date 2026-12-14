"""Prespecified descriptive metrics, plus independent scalar/pixel replay."""
import argparse
import io
import json
import math
from pathlib import Path
import signal
import sys
import time
import zipfile

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import Compose
import far_background_dependence as study

ROOT=study.ROOT


def scalar_alignment(z, mode):
    out=[]
    for q in range(75):
        matrix=[]
        for j in range(5):
            row=[float(v) for v in z[j,q]]
            if mode=='shape':
                mean=sum(row)/5;row=[v-mean for v in row];n=math.sqrt(sum(v*v for v in row));row=[v/n for v in row]
            elif mode=='probability':
                mx=max(row);e=[math.exp(v-mx) for v in row];row=[v/sum(e) for v in e]
            matrix.append(row)
        out.append(sum(matrix[c][c]-sum(matrix[j][c] for j in range(5) if j!=c)/4 for c in range(5))/5)
    return np.array(out)


def metrics(z, eligible, independent=False):
    truth=np.repeat(np.arange(5),15);i=np.arange(75);out={};arrays={}
    for arm in ['initial','joint']:
        original=z[arm+'_original'][25:];donor=z[arm+'_donor'];self_fill=z[arm+'_self_fill']
        assert original.shape==self_fill.shape==(75,5) and donor.shape==(5,75,5)
        for mode in ['raw','shape','probability']:
            if independent: v=scalar_alignment(donor,mode)
            else:
                if mode=='shape':s=study.shape(donor)
                elif mode=='probability':
                    u=donor.astype(float)-donor.max(-1,keepdims=True);s=np.exp(u);s/=s.sum(-1,keepdims=True)
                else:s=donor.astype(float)
                v=study.alignment(s)
            arrays[arm+'_'+mode]=v
            out[arm+'_'+mode]=dict(all_query_mean=float(v.mean()),eligible_query_mean=float(v[eligible].mean()) if eligible.any() else None)
        pred=donor.argmax(-1);oldpred=original.argmax(-1);good=pred==truth[None];oldgood=oldpred==truth
        wrong=np.arange(5)[:,None]!=truth[None]
        out[arm+'_classification']=dict(original_correct=int(oldgood.sum()),self_fill_correct=int(np.sum(self_fill.argmax(-1)==truth)),
            original_accuracy_pct=float(100*oldgood.mean()),self_fill_accuracy_pct=float(100*np.mean(self_fill.argmax(-1)==truth)),
            donor_condition_correct=good.sum(1).tolist(),mean_five_donor_accuracy_pct=float(100*good.mean()),
            own_class_color_correct=int(good[truth,i].sum()),other_class_color_correct=int(good[wrong].sum()),
            other_class_color_denominator=int(wrong.sum()),donor_prediction_changes=int(np.sum(pred!=oldpred[None])),
            donor_breaks=int(np.sum(oldgood[None]&~good)),donor_rescues=int(np.sum(~oldgood[None]&good)),
            originally_correct_to_wrong_donor_class=int(np.sum(oldgood[None]&wrong&(pred==np.arange(5)[:,None]))),
            label_conditioned_metrics_are_retrospective_not_a_policy=True)
    for mode in ['raw','shape','probability']:
        v=arrays['joint_'+mode]-arrays['initial_'+mode];arrays['joint_minus_initial_'+mode]=v
        out['joint_minus_initial_'+mode]=dict(all_query_mean=float(v.mean()),eligible_query_mean=float(v[eligible].mean()) if eligible.any() else None)
    return out,arrays


def input_audit(run, inputs, tasks, images):
    from data.datamgr import TransformLoader
    geo=Compose(TransformLoader(224).get_composed_transform(aug=False).transforms[:2])
    cfg=study.read(run/'metadata.json')['config']
    previous=ROOT/cfg['input_audit_run'];vetoes={v['image_key'] for v in cfg.get('manual_whole_image_vetoes',[])}
    pairs={r['image_id']:r for r in study.read(previous/'crop_pairs.json')};total=0
    with zipfile.ZipFile(ROOT/'datasets/raw/PlantVillage.zip') as archive:
        for t,row in zip(tasks,inputs):
            with np.load(run/row['path']) as z: arrays={k:z[k] for k in z.files}
            for i,key in enumerate(t['image_keys']):
                record=images[key]; assert study.sha(record['path'])==record['sha256']
                orig=np.array(geo(Image.open(record['path']).convert('RGB')));np.testing.assert_array_equal(orig,arrays['pixels'][i])
                pair=pairs[record['image_id']];segment=np.array(geo(Image.open(io.BytesIO(archive.read(pair['member']))).convert('RGB')))
                mask=torch.tensor(np.any(segment>8,axis=-1),dtype=torch.float32)[None,None]
                retain=torch.nn.functional.max_pool2d(mask,33,stride=1,padding=16)[0,0].numpy()>0
                if key in vetoes:retain[:]=True
                bg=~retain;np.testing.assert_array_equal(bg,arrays['background'][i]);assert not np.any(bg&np.any(segment>8,axis=-1))
                for color in arrays['colors']:
                    rendered=orig.copy();rendered[bg]=color
                    np.testing.assert_array_equal(rendered[retain],orig[retain])
                assert study.array_sha(orig[retain])==row['records'][i]['retained_original_pixels_sha256'];total+=1
            for c in range(5):
                pool=np.concatenate([arrays['pixels'][i][arrays['background'][i]] for i in range(5*c,5*c+5)])
                assert len(pool)==row['class_background_pixel_counts'][c]
                np.testing.assert_array_equal(np.rint(np.median(pool,axis=0)).astype(np.uint8),arrays['colors'][c])
    return total


def main(run, audit):
    start=time.monotonic();m=study.read(run/'metadata.json');cfg=m['config'];study.cap(cfg['budget']['analysis_audit_wall_seconds'])
    assert m['stages']['full']['status']=='completed'
    study.verify(run,m)
    tasks,inputs=study.read(run/'tasks.json'),study.read(run/'inputs.json');episodes=[];maxerror=0.
    for t,row in zip(tasks,inputs):
        assert t['task_id']==row['task_id'];p=run/'full_outputs'/(t['task_id']+'.npz')
        expected=next(v for v in m['stages']['full']['output_records'] if v['task_id']==t['task_id']);assert study.sha(p)==expected['sha256']
        with np.load(p) as source:z={k:source[k] for k in source.files}
        eligible=np.array([v['eligible'] for v in row['records'][25:]])
        values,arrays=metrics(z,eligible,independent=audit)
        path=run/'analysis_arrays'/(t['task_id']+'.npz')
        if audit:
            with np.load(path) as previous:
                for k,v in arrays.items():
                    error=float(np.max(abs(v-previous[k])));maxerror=max(maxerror,error);assert error<1e-12
        else:path.parent.mkdir(exist_ok=True);np.savez_compressed(path,**arrays)
        episodes.append(dict(task_id=t['task_id'],query_count=75,eligible_queries=int(eligible.sum()),class_colors=row['class_colors'],metrics=values))
    if audit:
        previous=study.read(run/'summary.json')
        def compare(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:compare(a[k],b[k])
            elif isinstance(a,list):
                assert len(a)==len(b)
                for x,y in zip(a,b):compare(x,y)
            elif isinstance(a,(float,int)):assert abs(a-b)<1e-12
            else:assert a==b
        compare(episodes,previous['episodes'])
        n=input_audit(run,inputs,tasks,study.read(run/'images.json'))
        result=dict(status='passed',scalar_metric_max_error=maxerror,original_model_views_and_regions_replayed=n,
            all_original_retained_pixels_identical=True,donor_colors_support_only_replayed=True,
            CPU_seconds=time.monotonic()-start,GPU_seconds=0,neural_training_reproduced=False,
            source_sha256=study.sha(__file__),summary_sha256=study.sha(run/'summary.json'),command=[sys.executable,*sys.argv])
        study.write(run/'audit.json',result)
    else:
        result=dict(status='completed_pending_audit',episodes=episodes,CPU_seconds=time.monotonic()-start,
            scope='Two reused development tasks. Finite model-input interventions with extra diagnostic masks,not a deployment method or four-domain improvement. No reliable populationCI claimed.',
            primary_metrics=['joint_minus_initial_raw','joint_minus_initial_shape'],no_hyperparameter_or_checkpoint_selection=True,
            model_stages=m['stages'],GPU_total_seconds=sum(r['seconds'] for r in m['stages'].values()),
            command=[sys.executable,*sys.argv],analysis_source_sha256=study.sha(__file__))
        study.write(run/'summary.json',result)
    assert time.monotonic()-start<cfg['budget']['analysis_audit_wall_seconds']
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['analysis','audit']);p.add_argument('--run',type=Path,required=True);a=p.parse_args();main(ROOT/a.run,a.stage=='audit')
