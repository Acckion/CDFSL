"""Frozen SAM proposals from class-blinded assistant boxes; no classification."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image,ImageDraw
import torch
from prepare_reference_attribute_pilot import ROOT,sha,write,thumb


def main():
    ap=argparse.ArgumentParser();ap.add_argument('run');ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    start=time.monotonic();out=Path(args.run);cfg=json.loads((out/'reference_attribute_value_pilot.json').read_text())
    rows=json.loads((out/'blinded_mapping_private.json').read_text());boxes=json.loads((out/'reference_boxes.json').read_text())
    dest=out/('mask_smoke' if args.smoke else 'reference_candidates');dest.mkdir(exist_ok=False)
    meta={'status':'running','command':[sys.executable]+sys.argv,'boxes_sha256':sha(out/'reference_boxes.json'),
          'reference_source':'assistant boxes and subsequent assistant visual review; no independent human ground truth','classification_results_computed':False,'smoke':args.smoke}
    try:
        assert torch.cuda.is_available();torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(cfg['budget']['gpu_max_allocated_gib']*2**30/torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.reset_peak_memory_stats();torch.manual_seed(1730)
        sys.path.insert(0,str(ROOT/cfg['sam_code']))
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        wp=ROOT/cfg['sam_weights'];assert sha(wp)==cfg['sam_sha256']
        sam=build_sam2(cfg['sam_config'],str(wp),device='cuda',apply_postprocessing=False).eval().requires_grad_(False)
        predictor=SAM2ImagePredictor(sam);predictor._transforms.max_hole_area=0;predictor._transforms.max_sprinkle_area=0
        chosen=rows[:2] if args.smoke else rows
        cache={};stats=[]
        for r in chosen:
            assert time.monotonic()-start<cfg['budget']['smoke_seconds' if args.smoke else 'sam_seconds']
            bid=r['blind_id'];box=boxes[bid];im=thumb(r['path']);rgb=np.asarray(im).copy();w,h=im.size
            if box is None:
                stats.append({'blind_id':bid,'status':'unknown_before_segmentation'});continue
            if r['path'] not in cache:
                bb=np.asarray(box,dtype=np.float32)*np.array([w,h,w,h],dtype=np.float32)
                assert 0<=bb[0]<bb[2]<=w and 0<=bb[1]<bb[3]<=h
                with torch.inference_mode():
                    predictor.set_image(rgb)
                    masks,scores,_=predictor.predict(box=bb,multimask_output=True)
                assert masks.shape[1:]==(h,w) and np.isfinite(scores).all()
                cache[r['path']]=(masks.astype(bool),scores)
            masks,scores=cache[r['path']]
            np.savez_compressed(dest/(bid+'.npz'),masks=masks,scores=scores)
            stats.append({'blind_id':bid,'scores':scores.tolist(),'candidate_sha256':sha(dest/(bid+'.npz'))})
        write(dest/'candidates.json',stats)
        for page in range((len(chosen)+11)//12):
            canvas=Image.new('RGB',(3*560,4*286),'white');draw=ImageDraw.Draw(canvas)
            for j,r in enumerate(chosen[page*12:page*12+12]):
                bid=r['blind_id'];im=thumb(r['path']);rgb=np.asarray(im).copy();x=j%3*560;y=j//3*286
                draw.text((x+4,y+3),bid+' original | top SAM proposal',fill='black');canvas.paste(im,(x+4,y+25))
                file=dest/(bid+'.npz')
                if file.exists():
                    z=np.load(file);k=int(z['scores'].argmax());m=z['masks'][k]
                    overlay=rgb.copy();overlay[m]=(rgb[m]*.65+np.array([0,255,0])*.35).astype('uint8')
                    canvas.paste(Image.fromarray(overlay),(x+280,y+25));draw.text((x+280,y+3),bid+f'  candidate {k}',fill='black')
            canvas.save(dest/f'review_{page:02d}.png')
        meta.update(status='completed',observations=len(chosen),peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    sam_sha256=sha(wp),gpu=torch.cuda.get_device_name(),elapsed_seconds=time.monotonic()-start)
        write(dest/'metadata.json',meta);print(json.dumps(meta,ensure_ascii=False),flush=True)
    except Exception as e:meta.update(status='failed',error=repr(e),elapsed_seconds=time.monotonic()-start);write(dest/'metadata.json',meta);raise


if __name__=='__main__':main()
