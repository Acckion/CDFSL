"""Match released masks by image identity and prepare blinded human review.

HAM10000 author-reviewed masks are privileged diagnostic references. Released
PlantVillage segmented JPGs are only candidates until a human reviews them.
"""
import argparse
import base64
import io
import json
from pathlib import Path
import re
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from run_carrier_role_pilot import sha, write

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel")
    args = ap.parse_args()
    started = time.monotonic()
    panel = Path(args.panel)
    meta = read(panel / "metadata.json")
    assert meta["status"] == "completed" and not meta["smoke"]
    images, lookup = read(panel / "images.json"), read(panel / "blind_lookup_private.json")
    inverse = {v: k for k, v in lookup.items()}
    output = panel / "reference_masks"
    candidates = panel / "candidate_masks"
    output.mkdir(exist_ok=True)
    candidates.mkdir(exist_ok=True)
    result, failures = {}, []
    provenance_path = ROOT / "datasets/raw/reference_annotations/HAM10000_segmentations_lesion_tschandl_kaggle_v1.provenance.json"
    ham = read(provenance_path)
    hp = ROOT / ham["archive"]
    assert sha(hp) == ham["sha256"] and ham["owner_ref"] == "tschandl/ham10000-lesion-segmentations"
    plant_path = ROOT / "datasets/raw/PlantVillage.zip"
    with zipfile.ZipFile(hp) as hz, zipfile.ZipFile(plant_path) as pz:
        hnames = {re.search(r"ISIC_\d{7}", Path(n).name).group(): n for n in hz.namelist() if n.lower().endswith(".png")}
        pnames = {}
        for n in pz.namelist():
            if "/raw/segmented/" in n and not n.endswith("/"):
                pnames.setdefault((Path(n).parent.name, Path(n).name[:36]), []).append(n)
        for key, row in images.items():
            anon = inverse[key]
            record = {"key": key, "anonymous_id": anon, "dataset": row["dataset"], "source_image_sha256": row["file_sha256"]}
            if row["disk"] == "ISIC":
                image_id = Path(row["path"]).stem
                if image_id not in hnames:
                    failures.append({"key": key, "reason": "No exact author-mask image-ID match"})
                    record.update(reference_status="missing", reference_mask=None)
                else:
                    member = hnames[image_id]
                    blob = hz.read(member)
                    with Image.open(io.BytesIO(blob)) as im:
                        im.load()
                        assert list(im.size) == row["native_size"], (key, im.size)
                        arr = np.asarray(im.convert("L"))
                    assert arr.ndim == 2 and set(np.unique(arr)).issubset({0, 255})
                    dest = output / (anon + ".png")
                    if dest.exists():
                        assert dest.read_bytes() == blob
                    else:
                        dest.write_bytes(blob)
                    record.update(reference_status="external_dermatologist_reviewed", reference_mask=str(dest.relative_to(panel)),
                                  reference_sha256=sha(dest), native_shape=list(arr.shape), source_member=member,
                                  reference_kind=ham["reference_kind"], annotation_provenance_sha256=sha(provenance_path))
            else:
                p = Path(row["path"])
                matches = pnames.get((p.parent.name, p.name[:36]), [])
                assert len(matches) == 1, (key, matches)
                member = matches[0]
                blob = pz.read(member)
                with Image.open(io.BytesIO(blob)) as im:
                    im.load()
                    assert list(im.size) == row["native_size"]
                    arr = np.asarray(im.convert("RGB"))
                # A fixed JPEG-background threshold provides an EDITABLE
                # candidate only. It is not a new independent reference.
                candidate = np.max(arr, axis=2) > 16
                dest = candidates / (anon + ".png")
                Image.fromarray(np.uint8(candidate) * 255).save(dest)
                record.update(reference_status="pending_human_review", reference_mask=None,
                              candidate_mask=str(dest.relative_to(panel)), candidate_sha256=sha(dest),
                              candidate_source_member=member, candidate_extraction="released segmented JPEG max RGB > 16; original RGB used for any later properties",
                              independent_human_reference=False)
            result[key] = record
    write(panel / "reference_mapping.json", result)
    rows = []
    for anonymous in sorted(lookup):
        key = lookup[anonymous]
        record = result[key]
        mask_name = record.get("reference_mask") or record.get("candidate_mask")
        if mask_name is None:
            continue
        with Image.open(panel / "blind_review" / (anonymous + ".png")) as im:
            rgb = np.asarray(im.convert("RGB")).copy()
        with Image.open(panel / mask_name) as im:
            mask = np.asarray(im.convert("L")) > 0
        overlay = rgb.copy()
        overlay[mask] = (rgb[mask] * .55 + np.array([255, 60, 40]) * .45).astype("uint8")
        dest = panel / "blind_review" / (anonymous + "_overlay.png")
        Image.fromarray(overlay).save(dest)
        # No diagnosis, support/query status, task pair or model prediction.
        rows.append({"id": anonymous, "image": anonymous + ".png", "overlay": anonymous + "_overlay.png",
                     "candidate": "../" + mask_name, "native_size": images[key]["native_size"],
                     "status": record["reference_status"]})
    for page, start in enumerate(range(0, len(rows), 12)):
        sheet = Image.new("RGB", (4 * 240, 6 * 190), "white")
        draw = ImageDraw.Draw(sheet)
        for j, row in enumerate(rows[start:start + 12]):
            x, y = (j % 2) * 480, (j // 2) * 190
            for col, name in enumerate([row["image"], row["overlay"]]):
                with Image.open(panel / "blind_review" / name) as im:
                    tile = ImageOps.contain(im, (236, 162))
                    sheet.paste(tile, (x + col * 240, y + 22))
            draw.text((x + 3, y + 2), row["id"] + " " + row["status"], fill="black")
        sheet.save(panel / "blind_review" / f"mask_review_{page:02d}.png")
    write(panel / "blind_review/review_items.json", rows)
    html = '''<!doctype html><meta charset="utf-8"><title>载体参照盲审</title>
<style>body{font:16px sans-serif;margin:24px;max-width:1050px}canvas{border:1px solid #999;max-width:100%;cursor:crosshair}button,select{font-size:16px;padding:8px;margin:4px}p{line-height:1.6}.notice{background:#fff4d6;padding:12px}</style>
<h1>载体参照盲审</h1><p class="notice">不展示类别、support/query身份或预测。CropDiseases候选尚未获人工核验。标记主要叶片的完整叶身，排除叶柄，保留有症状的边缘，不按颜色只选健康部分。多叶重叠、无法确认主叶时选“无法确认”。ISIC外部医生参照与本轮人工标记分开记录。</p>
<select id="which"></select><span id="progress"></span><p>点击顶点画多边形；可连续画多个区域。没有画线时，“接受候选”表示接受显示的候选mask。</p>
<button id="show">显示或隐藏覆盖</button><button id="clear">清除当前多边形</button><button id="close">完成一块区域</button><br>
<canvas id="canvas"></canvas><br><button id="accept">接受候选</button><button id="polygon">保存手绘区域</button><button id="unknown">无法确认</button><button id="next">下一张</button><button id="export">导出核验JSON</button>
<p>导出前请确认：<label><input type="checkbox" id="human">本轮核验由人完成</label>。页面只在浏览器本地保存进度，不上传图片。</p>
<script>const items=ITEMS;const sel=document.getElementById('which'),can=document.getElementById('canvas'),ctx=can.getContext('2d');
let pos=0,pts=[],polys=[],over=true,img=new Image(),ol=new Image(),records=JSON.parse(localStorage.getItem('CDFSL_REVIEW_KEY')||'{}');
items.forEach((r,i)=>{let o=document.createElement('option');o.value=i;o.textContent=r.id+' '+r.status;sel.append(o)});
function draw(){ctx.drawImage(over?ol:img,0,0);ctx.strokeStyle='#00ffff';ctx.lineWidth=2;for(let p of [...polys,pts]){if(!p.length)continue;ctx.beginPath();p.forEach((v,i)=>i?ctx.lineTo(...v):ctx.moveTo(...v));ctx.stroke()}}
function load(){pos=+sel.value;pts=[];polys=[];let r=items[pos];can.width=r.native_size[0];can.height=r.native_size[1];img.src=r.image;ol.src=r.overlay;img.onload=draw;ol.onload=draw;document.getElementById('progress').textContent=Object.keys(records).length+' / '+items.length+' 已记录'}
function save(status){records[items[pos].id]={id:items[pos].id,status,polygons:status==='hand_drawn'?polys:[],timestamp:new Date().toISOString()};localStorage.setItem('CDFSL_REVIEW_KEY',JSON.stringify(records));load()}
sel.onchange=load;can.onclick=e=>{let b=can.getBoundingClientRect();pts.push([(e.clientX-b.left)*can.width/b.width,(e.clientY-b.top)*can.height/b.height]);draw()};
document.getElementById('show').onclick=()=>{over=!over;draw()};document.getElementById('clear').onclick=()=>{pts=[];polys=[];draw()};document.getElementById('close').onclick=()=>{if(pts.length>=3){polys.push(pts);pts=[];draw()}};
document.getElementById('accept').onclick=()=>save('candidate_accepted');document.getElementById('polygon').onclick=()=>{if(pts.length>=3){polys.push(pts);pts=[]}if(polys.length)save('hand_drawn')};document.getElementById('unknown').onclick=()=>save('uncertain');
document.getElementById('next').onclick=()=>{sel.value=(pos+1)%items.length;load()};document.getElementById('export').onclick=()=>{if(!document.getElementById('human').checked){alert('未确认人工核验，不能导出为人工参照');return}let body={schema:1,panel_token:'PANEL_TOKEN',human_review_attested:true,records};let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(body,null,2)],{type:'application/json'}));a.download='carrier_reference_review.json';a.click()};load();</script>'''
    token = meta["panel_sha256"][:16]
    pending = [r for r in rows if r["status"] == "pending_human_review"]
    html = html.replace("ITEMS", json.dumps(pending)).replace("CDFSL_REVIEW_KEY", "CDFSL_REVIEW_" + token).replace("PANEL_TOKEN", token)
    (panel / "blind_review/review.html").write_text(html)
    counts = {}
    for rec in result.values():
        name = rec["dataset"]
        counts.setdefault(name, {})
        status = rec["reference_status"]
        counts[name][status] = counts[name].get(status, 0) + 1
    report = {"status": "completed", "panel": str(panel), "counts": counts, "failures": failures,
              "ham_archive_sha256": ham["sha256"], "ham_provenance_sha256": sha(provenance_path),
              "plant_archive_sha256": sha(plant_path), "mapping_sha256": sha(panel / "reference_mapping.json"),
              "script_sha256": sha(Path(__file__)), "query_labels_used": False,
              "original_images_unchanged": True, "mask_decode": "PIL convert L, never palette indices", "elapsed_seconds": time.monotonic() - started}
    write(panel / "reference_matching.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
