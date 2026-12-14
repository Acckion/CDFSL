"""Prespecified descriptive analysis of complete per-image adaptation trajectories."""
import argparse
import base64
import csv
import html
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def classification(logits, labels):
    z = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    shifted = z - z.max(-1, keepdims=True)
    probabilities = np.exp(shifted); probabilities /= probabilities.sum(-1, keepdims=True)
    pred = z.argmax(-1)
    true_probability = probabilities[:, np.arange(len(labels)), labels]
    ce = -np.log(np.maximum(true_probability, 1e-300))
    entropy = -(probabilities * np.log(np.maximum(probabilities, 1e-300))).sum(-1)
    return pred, probabilities, true_probability, ce, entropy


def mean(values):
    return float(np.mean(values))


def cosine(a, b):
    denominator = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    result = np.full(denominator.shape, np.nan, dtype=np.float64)
    np.divide((a * b).sum(-1), denominator, out=result, where=denominator > 1e-10)
    return result


def dump_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def analyze_fit(run, job, task):
    folder = run / "fits" / job["fit_id"]
    completion = read(folder / "completed.json")
    assert completion["status"] == "completed" and completion["last_observed_step"] == 100
    z = np.load(folder / "logits.npy", mmap_mode="r")
    f = unit(np.load(folder / "visual.npy", mmap_mode="r"))
    t = unit(np.load(folder / "text.npy", mmap_mode="r"))
    layers = unit(np.load(folder / "layer_cls.npy", mmap_mode="r"))
    assert z.shape == (101, 125, 5) and f.shape == (101, 125, 512)
    assert layers.shape == (101, 12, 15, 768)
    assert all(np.isfinite(a).all() for a in [z, f, t, layers])
    if job["mode"] == "text_only":
        np.testing.assert_array_equal(f, np.broadcast_to(f[0], f.shape))
    if job["mode"] == "vision_only":
        np.testing.assert_array_equal(t, np.broadcast_to(t[0], t.shape))
    labels = np.asarray(task["labels"]); roles = np.asarray(task["roles"])
    pred, probability, true_probability, ce, entropy = classification(z, labels)
    correct = pred == labels[None]
    selections = {"seen": roles == job["support"],
                  "other_support": (roles != job["support"]) & (roles != "Q"), "query": roles == "Q"}
    own = job["support"]; other = "B" if own == "A" else "A"
    centers = {role: np.stack([f[:, (roles == role) & (labels == c)].mean(1) for c in range(5)], axis=1)
               for role in ["A", "B", "Q"]}
    deltas = {role: center - center[:1] for role, center in centers.items()}
    delta_f, delta_t = f - f[:1], t - t[:1]
    terms = {"visual": 4 * delta_f @ t[0].T,
             "text": 4 * f[0] @ np.swapaxes(delta_t, 1, 2),
             "interaction": 4 * delta_f @ np.swapaxes(delta_t, 1, 2)}
    scores32 = 4 * f @ np.swapaxes(t, 1, 2)
    np.testing.assert_allclose(4 * f[0] @ t[0].T + sum(terms.values()), scores32, rtol=1e-4, atol=2e-5)
    fixed_text_pred = (4 * f @ t[0].T).argmax(-1)
    fixed_image_pred = (4 * f[0] @ np.swapaxes(t, 1, 2)).argmax(-1)
    proto_pred = (4 * f @ np.swapaxes(unit(centers[own]), 1, 2)).argmax(-1)
    visual_movement = 1 - (f * f[:1]).sum(-1)
    visual_step = 1 - (f[1:] * f[:-1]).sum(-1)
    text_movement = 1 - (t * t[:1]).sum(-1)
    layer_drift = 1 - (layers * layers[:1]).sum(-1)
    probe_roles = roles[np.asarray(task["probe_indices"])]
    rows, layer_rows, image_rows = [], [], []
    for group, selected in selections.items():
        role = own if group == "seen" else other if group == "other_support" else "Q"
        center = centers[role]
        residual = f[:, selected] - center[:, labels[selected]]
        geometry = (residual ** 2).sum(-1).mean(-1)
        center_alignment = (unit(center) * t).sum(-1).mean(-1)
        center_gap = (1 - (unit(centers[own]) * unit(center)).sum(-1)).mean(-1)
        transfer = cosine(deltas[own], deltas[role])
        for step in range(101):
            initial_correct = correct[0, selected]
            current_correct = correct[step, selected]
            corrected = int((~initial_correct & current_correct).sum())
            harmed = int((initial_correct & ~current_correct).sum())
            previous = correct[max(step - 1, 0), selected]
            row = {**job, "group": group, "step": step, "images": int(selected.sum()),
                   "accuracy_pct": mean(current_correct) * 100, "ce": mean(ce[step, selected]),
                   "true_probability": mean(true_probability[step, selected]), "entropy": mean(entropy[step, selected]),
                   "confidence": mean(probability[step, selected].max(-1)),
                   "corrected_vs_initial": corrected, "harmed_vs_initial": harmed,
                   "initial_errors": int((~initial_correct).sum()), "initial_correct": int(initial_correct.sum()),
                   "rescue_rate": corrected / int((~initial_correct).sum()) if (~initial_correct).any() else None,
                   "harm_rate": harmed / int(initial_correct.sum()) if initial_correct.any() else None,
                   "corrected_this_step": int((~previous & current_correct).sum()) if step else 0,
                   "harmed_this_step": int((previous & ~current_correct).sum()) if step else 0,
                   "flips_this_step": int((pred[step, selected] != pred[max(step - 1, 0), selected]).sum()) if step else 0,
                   "visual_cosine_movement": mean(visual_movement[step, selected]),
                   "visual_one_step_movement": mean(visual_step[step - 1, selected]) if step else 0.,
                   "text_cosine_movement": mean(text_movement[step]),
                   "center_text_cosine": mean(center_alignment[step]),
                   "center_gap_to_seen": mean(center_gap[step]), "within_class_energy": mean(geometry[step]),
                   "center_change_cosine_to_seen": float(np.nanmean(transfer[step])) if np.isfinite(transfer[step]).any() else None,
                   "center_change_difference_to_seen": mean(np.linalg.norm(deltas[own][step] - deltas[role][step], axis=-1)),
                   "visual_proto_accuracy_pct": mean(proto_pred[step, selected] == labels[selected]) * 100,
                   "current_image_initial_text_accuracy_pct": mean(fixed_text_pred[step, selected] == labels[selected]) * 100,
                   "initial_image_current_text_accuracy_pct": mean(fixed_image_pred[step, selected] == labels[selected]) * 100,
                   "fp32_feature_readout_native_disagreements": int((scores32[step, selected].argmax(-1) != pred[step, selected]).sum())}
            for name, values in terms.items():
                values = values[step, selected]
                row[name + "_centered_score_change_rms"] = float(np.sqrt(np.mean((values - values.mean(-1, keepdims=True)) ** 2)))
            rows.append(row)
            for layer in range(12):
                layer_rows.append({**job, "group": group, "step": step, "layer": layer + 1,
                                   "probe_images": int((probe_roles == role).sum()),
                                   "cosine_movement": mean(layer_drift[step, layer, probe_roles == role])})
    for image in range(125):
        matches = np.flatnonzero(correct[:, image])
        stable = np.flatnonzero(np.logical_and.accumulate(correct[::-1, image])[::-1])
        image_rows.append({**job, "image_index": image, "image_key": task["image_keys"][image],
                           "role": roles[image], "seen": bool(roles[image] == own),
                           "class_index": int(labels[image]), "class_name": task["class_names"][labels[image]],
                           "initial_correct": bool(correct[0, image]), "final_correct": bool(correct[-1, image]),
                           "first_correct_step": int(matches[0]) if len(matches) else None,
                           "correct_to_end_from_step": int(stable[0]) if len(stable) else None,
                           "prediction_flips": int((pred[1:, image] != pred[:-1, image]).sum()),
                           "correct_state_flips": int((correct[1:, image] != correct[:-1, image]).sum()),
                           "steps_correct": int(correct[:, image].sum()), "initial_prediction": int(pred[0, image]),
                           "final_prediction": int(pred[-1, image]),
                           "initial_true_probability": float(true_probability[0, image]),
                           "final_true_probability": float(true_probability[-1, image])})
    return rows, layer_rows, image_rows, {"logits": np.asarray(z), "true_probability": true_probability,
                                          "probability": probability, "pred": pred,
                                          "visual_movement": visual_movement}


def viewer(path, job, task, values):
    payload = {"job": job, "classes": task["class_names"], "roles": task["roles"],
               "labels": task["labels"], "keys": task["image_keys"],
               "pred": values["pred"].T.tolist(),
               "probability": np.round(values["probability"].transpose(1, 0, 2), 5).tolist(),
               "movement": np.round(values["visual_movement"].T, 6).tolist()}
    data = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    document = '''<!doctype html><html><meta charset="utf-8"><title>Per-image adaptation observations</title>
<style>body{font:16px system-ui;max-width:1150px;margin:32px auto;color:#193047;background:#f7f9fc}select,button{font:inherit;padding:8px}section{background:white;border:1px solid #dbe3ed;border-radius:12px;padding:22px;margin:18px 0}svg{width:100%;height:auto}img{width:180px;max-height:200px;object-fit:contain;float:right}small{color:#5b6f82}.legend{display:flex;gap:15px;flex-wrap:wrap}</style>
<h1>逐图观察适配过程</h1><p id="title"></p><p><a href="../index.html">返回研究汇总</a></p>
<section><img id="image"><label>选择图片 <select id="select"></select></label><p id="detail"></p><p id="status"></p><small>曲线是每次更新后的原生模型预测。绿色标记真实类别；图片标签仅用于事后评价。</small></section>
<section><label>查看第几步 <input id="step" type="range" min="0" max="100" value="0" style="width:65%"></label><p id="stepdetail"></p><div id="stepprobabilities"></div></section>
<section><h2>各类别预测概率</h2><div class="legend" id="legend"></div><svg id="chart" viewBox="0 0 1000 360"></svg></section>
<section><h2>每一步预测的类别</h2><svg id="strip" viewBox="0 0 1000 90"></svg><p id="flips"></p></section>
<section><h2>最终视觉特征相对初始化的移动</h2><svg id="movement" viewBox="0 0 1000 280"></svg><small>纵轴为 1 − cosine，表示特征方向变化；变化大不等于学习有益。</small></section>
<script>const D=PAYLOAD;const colors=['#2563eb','#ea580c','#16a34a','#9333ea','#d32345'];
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
document.querySelector('#title').textContent=D.job.dataset+' · '+D.job.task_id+' · support '+D.job.support+' · seed '+D.job.seed+' · '+D.job.mode;
const select=document.querySelector('#select');D.keys.forEach((key,i)=>{let o=document.createElement('option');o.value=i;o.textContent=D.roles[i]+' / '+D.classes[D.labels[i]]+' / '+key;select.append(o)});
function axes(max,height){let out='';for(let j=0;j<=4;j++){let y=20+(height-60)*j/4;out+=`<line x1="60" x2="970" y1="${y}" y2="${y}" stroke="#e5eaf2"/><text x="8" y="${y+5}" font-size="13">${(max*(1-j/4)).toFixed(2)}</text>`}for(let s=0;s<=100;s+=20)out+=`<text x="${60+9.1*s}" y="${height-12}" font-size="13">${s}</text>`;return out}
function line(values,max,height,color,width=2){let pts=values.map((v,s)=>(60+9.1*s)+','+(20+(height-60)*(1-v/max))).join(' ');return `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="${width}"/>`}
function stepdetail(){let i=Number(select.value),s=Number(document.querySelector('#step').value),y=D.labels[i],pred=D.pred[i][s];document.querySelector('#stepdetail').textContent='第 '+s+' 步：预测 '+D.classes[pred]+'；'+(pred===y?'正确':'错误')+'；视觉特征移动 '+D.movement[i][s].toFixed(6);document.querySelector('#stepprobabilities').textContent=D.classes.map((c,j)=>c+': '+D.probability[i][s][j].toFixed(5)).join(' · ')}
function render(){let i=Number(select.value),y=D.labels[i],p=D.probability[i],pred=D.pred[i],ok=pred.map(c=>c===y),n=pred.slice(1).filter((c,j)=>c!==pred[j]).length;
document.querySelector('#image').src='../thumbnails/'+D.job.task_id+'_'+i+'.jpg';document.querySelector('#detail').textContent='图片 '+D.keys[i]+'；真实类别 '+D.classes[y]+'；'+(D.roles[i]===D.job.support?'本次训练图片':D.roles[i]==='Q'?'固定 query，未参与训练':'另一组 support，未参与本次训练');
document.querySelector('#status').textContent='初始化：'+D.classes[pred[0]]+' → 第100步：'+D.classes[pred[100]]+'；真实类别概率 '+p[0][y].toFixed(3)+' → '+p[100][y].toFixed(3);
document.querySelector('#legend').innerHTML=D.classes.map((c,j)=>`<span style="color:${colors[j]}">${esc(c)}${j===y?' ✓ 真实类别':''}</span>`).join('');
document.querySelector('#chart').innerHTML=axes(1,360)+D.classes.map((c,j)=>line(p.map(a=>a[j]),1,360,colors[j],j===y?3.5:1.5)).join('');
document.querySelector('#strip').innerHTML=pred.map((c,s)=>`<rect x="${60+9.1*s}" y="15" width="9.1" height="30" fill="${colors[c]}"/><rect x="${60+9.1*s}" y="50" width="9.1" height="12" fill="${ok[s]?'#16a34a':'#e5b4b9'}"/>`).join('');
document.querySelector('#flips').textContent='预测类别共变化 '+n+' 次；下方绿色表示正确。每格依次对应第0–100步。';let m=D.movement[i],max=Math.max(.001,...m);document.querySelector('#movement').innerHTML=axes(max,280)+line(m,max,280,'#334f8e',3);stepdetail()}
select.addEventListener('change',render);document.querySelector('#step').addEventListener('input',stepdetail);let initial=Number(new URLSearchParams(location.search).get('image')||0);select.value=String(Math.max(0,Math.min(124,initial)));render();</script></html>'''
    path.write_text(document.replace("PAYLOAD", data))


def plots(out, rows, layer_rows):
    try:
        import matplotlib
    except ImportError:
        return pillow_plots(out, rows, layer_rows)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    domains = list(dict.fromkeys(row["dataset"] for row in rows))
    modes = ["joint", "vision_only", "text_only"]
    role_colors = {"seen": "#d0642e", "other_support": "#23826b", "query": "#315fbd"}
    steps = np.arange(101)
    for metric, title, ylabel in [("accuracy_pct", "Training and unseen-image accuracy", "Accuracy (%)"),
                                   ("ce", "Evaluation loss on the same images", "Cross entropy"),
                                   ("visual_cosine_movement", "Movement of final image representations", "1 - cosine from initialization"),
                                   ("center_text_cosine", "Class-center alignment to current text", "Mean cosine")]:
        fig, axes = plt.subplots(4, 3, figsize=(15, 14), sharex=True)
        for r, domain in enumerate(domains):
            for c, mode in enumerate(modes):
                ax = axes[r, c]
                selected = [row for row in rows if row["dataset"] == domain and row["mode"] == mode]
                for group, color in role_colors.items():
                    series = np.asarray([[row[metric] for row in selected if row["group"] == group and row["step"] == step] for step in steps])
                    ax.plot(steps, series.mean(1), label=group, color=color)
                    ax.fill_between(steps, series.min(1), series.max(1), color=color, alpha=.08)
                ax.set_title(domain + " / " + mode, fontsize=10); ax.grid(alpha=.2)
                if c == 0: ax.set_ylabel(ylabel)
                if r == 3: ax.set_xlabel("Completed adaptation updates")
                if r == 0 and c == 2: ax.legend(fontsize=8)
        fig.suptitle(title + "\nMeans and observed min/max across task/support/seed repeats; not confidence intervals")
        fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(out / f"{metric}.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(4, 3, figsize=(15, 13), sharex=True, sharey=True)
    for r, domain in enumerate(domains):
        for c, group in enumerate(role_colors):
            selected = [row for row in layer_rows if row["dataset"] == domain and row["mode"] == "joint" and row["group"] == group]
            matrix = np.asarray([[mean([row["cosine_movement"] for row in selected if row["step"] == step and row["layer"] == layer]) for step in steps] for layer in range(1, 13)])
            ax = axes[r, c]; image = ax.imshow(matrix, origin="lower", aspect="auto", extent=[0, 100, .5, 12.5], cmap="magma", vmin=0)
            ax.set_title(domain + " / " + group, fontsize=10)
            if c == 0: ax.set_ylabel("Visual block")
            if r == 3: ax.set_xlabel("Completed updates")
            fig.colorbar(image, ax=ax, fraction=.045)
    fig.suptitle("Joint adaptation: movement inside visual blocks\nFive fixed probe images per role; movement is not evidence of usefulness")
    fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(out / "layer_movement.png", dpi=150); plt.close(fig)


def pillow_plots(out, rows, layer_rows):
    """Offline raster fallback; same reviewed values, axes and observation ranges."""
    from PIL import Image, ImageDraw, ImageFont
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    normal = ImageFont.truetype(font_path, 18)
    small = ImageFont.truetype(font_path, 14)
    heading = ImageFont.truetype(font_path, 25)
    domains = list(dict.fromkeys(row["dataset"] for row in rows))
    modes = ["joint", "vision_only", "text_only"]
    colors = {"seen": (198, 92, 44), "other_support": (34, 132, 106), "query": (45, 91, 184)}
    metrics = [("accuracy_pct", "Accuracy (%)"), ("ce", "Evaluation cross entropy"),
               ("visual_cosine_movement", "Final visual direction: 1 - cosine from step0"),
               ("center_text_cosine", "Class-center alignment to current text")]
    indexed = {}
    for row in rows:
        key = (row["dataset"], row["mode"], row["group"], row["step"])
        indexed.setdefault(key, []).append(row)
    for metric, title in metrics:
        canvas = Image.new("RGB", (1800, 1570), "white"); draw = ImageDraw.Draw(canvas)
        draw.text((40, 20), title, fill="#193047", font=heading)
        draw.text((40, 58), "Mean lines; shaded observed min/max. Development tasks; not confidence intervals.", fill="#5a6c7c", font=normal)
        for j, (role, color) in enumerate(colors.items()):
            draw.line((45+j*300, 105, 80+j*300, 105), fill=color, width=4)
            draw.text((90+j*300, 93), role, fill=color, font=normal)
        all_values = np.asarray([row[metric] for row in rows], dtype=float)
        low, high = float(all_values.min()), float(all_values.max())
        if metric == "accuracy_pct": low, high = 0., 100.
        elif metric in ("ce", "visual_cosine_movement"): low, high = 0., max(high, .001)*1.03
        else:
            spread = max(high-low, .01); low -= .03*spread; high += .03*spread
        for r, domain in enumerate(domains):
            for c, mode in enumerate(modes):
                x0, y0 = 70+c*590, 190+r*340
                width, height = 480, 235
                draw.text((x0, y0-38), domain+" / "+mode, fill="#193047", font=normal)
                for tick in range(5):
                    yy = y0+height*tick/4
                    draw.line((x0, yy, x0+width, yy), fill="#e2e8ef")
                    value = high-(high-low)*tick/4
                    draw.text((x0-58, yy-8), f"{value:.2f}" if metric != "accuracy_pct" else f"{value:.0f}", fill="#5a6c7c", font=small)
                for tick in range(0, 101, 20):
                    xx = x0+width*tick/100
                    draw.text((xx-8, y0+height+9), str(tick), fill="#5a6c7c", font=small)
                draw.text((x0+140, y0+height+35), "Completed updates", fill="#5a6c7c", font=small)
                def point(step, value):
                    return x0+width*step/100, y0+height*(high-float(value))/(high-low)
                for role, color in colors.items():
                    series = np.asarray([[value[metric] for value in indexed[(domain, mode, role, step)]] for step in range(101)])
                    polygon = [point(step, value) for step, value in enumerate(series.max(1))]
                    polygon += [point(step, series.min(1)[step]) for step in range(100, -1, -1)]
                    overlay = Image.new("RGBA", canvas.size)
                    ImageDraw.Draw(overlay).polygon(polygon, fill=(*color, 20))
                    canvas.paste(overlay, (0, 0), overlay); draw = ImageDraw.Draw(canvas)
                    draw.line([point(step, value) for step, value in enumerate(series.mean(1))], fill=color, width=3)
        canvas.save(out / (metric+".png"), dpi=(150, 150))
    canvas = Image.new("RGB", (1800, 1510), "white"); draw = ImageDraw.Draw(canvas)
    draw.text((40, 20), "Joint adaptation: movement inside visual blocks", fill="#193047", font=heading)
    draw.text((40, 58), "Five fixed probe images per role. Common color scale; movement is not usefulness.", fill="#5a6c7c", font=normal)
    grouped = {}
    for row in layer_rows:
        if row["mode"] == "joint":
            key = (row["dataset"], row["group"], row["layer"], row["step"])
            grouped.setdefault(key, []).append(row["cosine_movement"])
    matrices = {(domain, role): np.asarray([[mean(grouped[(domain, role, layer, step)]) for step in range(101)] for layer in range(12, 0, -1)])
                for domain in domains for role in colors}
    maximum = max(.001, max(float(a.max()) for a in matrices.values()))
    lo, hi = np.array([241, 245, 250]), np.array([30, 67, 137])
    for r, domain in enumerate(domains):
        for c, role in enumerate(colors):
            x0, y0 = 70+c*590, 160+r*330
            value = matrices[(domain, role)]/maximum
            rgb = (lo[None, None] + value[:, :, None]*(hi-lo)[None, None]).clip(0, 255).astype(np.uint8)
            panel = Image.fromarray(rgb).resize((480, 235), Image.Resampling.NEAREST)
            canvas.paste(panel, (x0, y0))
            draw.text((x0, y0-36), domain+" / "+role, fill="#193047", font=normal)
            for layer in [1, 4, 8, 12]:
                draw.text((x0-32, y0+(12-layer)*235/12), str(layer), fill="#5a6c7c", font=small)
            for step in [0, 20, 40, 60, 80, 100]:
                draw.text((x0+480*step/100-8, y0+244), str(step), fill="#5a6c7c", font=small)
    draw.text((45, 1470), f"Common scale: white=0, dark blue={maximum:.4f} (1 - cosine from initialization).", fill="#5a6c7c", font=normal)
    canvas.save(out / "layer_movement.png", dpi=(150, 150))
    (out / "plot_renderer.json").write_text(json.dumps({"renderer": "Pillow", "reason": "matplotlib unavailable; network package retrieval failed", "metrics_unchanged": True}, indent=2)+"\n")


def main(run):
    from compare_adaptation import sha256
    registration = read(run / "registration.json")
    assert sha256(Path(__file__)) == registration["source_hashes"]["scripts/analyze_adaptation_images.py"]
    jobs = read(run / "fits.json"); tasks = {task["task_id"]: task for task in read(run / "tasks.json")}
    assert len(jobs) == 144
    missing = [job["fit_id"] for job in jobs if not (run / "fits" / job["fit_id"] / "completed.json").exists()]
    assert not missing, f"Require complete fixed comparisons; missing {len(missing)} fits"
    out = run / "analysis"
    assert not out.exists(), "Do not overwrite an interpretation"
    out.mkdir(); (out / "viewers").mkdir(); (out / "thumbnails").mkdir()
    from PIL import Image
    images = read(run / "images.json")
    for task in tasks.values():
        for index, key in enumerate(task["image_keys"]):
            with Image.open(images[key]["path"]) as image:
                image = image.convert("RGB"); image.thumbnail((224, 224))
                image.save(out / "thumbnails" / f"{task['task_id']}_{index}.jpg", quality=82)
    rows, layer_rows, image_rows, fit_summary, selected_cases = [], [], [], [], []
    initial_by_pair = {}
    for job in jobs:
        task = tasks[job["task_id"]]
        folder = run / "fits" / job["fit_id"]
        completion = read(folder / "completed.json")
        for name, digest in completion["artifacts_sha256"].items():
            assert sha256(folder / name) == digest
        result, layer, individual, values = analyze_fit(run, job, task)
        binding = (job["task_id"], job["seed"])
        if binding in initial_by_pair:
            np.testing.assert_array_equal(values["logits"][0], initial_by_pair[binding])
        else:
            initial_by_pair[binding] = values["logits"][0].copy()
        rows.extend(result); layer_rows.extend(layer); image_rows.extend(individual)
        endpoint = {group: next(row for row in result if row["step"] == 100 and row["group"] == group)
                    for group in ("seen", "other_support", "query")}
        fit_summary.append({**job, "endpoints": endpoint,
                            "runtime_seconds": completion["runtime_this_session_seconds"]})
        viewer(out / "viewers" / (job["fit_id"] + ".html"), job, task, values)
        query = [row for row in individual if row["role"] == "Q"]
        categories = {"corrected": [r for r in query if not r["initial_correct"] and r["final_correct"]],
                      "harmed": [r for r in query if r["initial_correct"] and not r["final_correct"]],
                      "oscillating": [r for r in query if r["prediction_flips"] >= 2],
                      "persistent_error": [r for r in query if r["steps_correct"] == 0]}
        for category, candidates in categories.items():
            if candidates:
                chosen = sorted(candidates, key=lambda r: (-r["prediction_flips"] if category == "oscillating" else 0, r["image_index"]))[0]
                selected_cases.append({"category": category, **chosen})
    dump_csv(out / "per_step_metrics.csv", rows)
    dump_csv(out / "layer_movements.csv", layer_rows)
    dump_csv(out / "per_image_summary.csv", image_rows)
    dump_csv(out / "illustrative_cases.csv", selected_cases)
    plots(out, rows, layer_rows)
    summary = {"status": "complete_descriptive_development_study", "fits": len(jobs), "tasks": len(tasks),
               "states_per_fit": 101, "recorded_image_states": len(jobs) * 101 * 125,
               "observation_did_not_change_training_smoke": read(run / "smoke.json"),
               "domain_mode_endpoints": {}, "fit_summaries": fit_summary,
               "limitations": read(run / "config.json")["analysis"]["uncertainty"]}
    for domain in dict.fromkeys(job["dataset"] for job in jobs):
        summary["domain_mode_endpoints"][domain] = {}
        for mode in ("joint", "vision_only", "text_only"):
            selected = [r for r in rows if r["dataset"] == domain and r["mode"] == mode and r["step"] == 100]
            summary["domain_mode_endpoints"][domain][mode] = {group: {metric: mean([r[metric] for r in selected if r["group"] == group])
                for metric in ("accuracy_pct", "ce", "true_probability", "corrected_vs_initial", "harmed_vs_initial", "center_text_cosine")}
                for group in ("seen", "other_support", "query")}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    table = []
    for item in fit_summary:
        job = item
        values = [job["dataset"], job["task_id"], job["support"], str(job["seed"]), job["mode"]]
        cells = ''.join('<td>' + html.escape(value) + '</td>' for value in values)
        cells += ''.join(f'<td>{job["endpoints"][group]["accuracy_pct"]:.2f}</td>' for group in ("seen", "other_support", "query"))
        table.append('<tr>' + cells + '<td><a href="viewers/' + job["fit_id"] + '.html">逐图查看</a></td></tr>')
    case_links = ''.join('<li>' + html.escape(case["dataset"] + ' / ' + case["category"] + ' / ' + case["mode"]) +
                         ' <a href="viewers/' + case["fit_id"] + '.html?image=' + str(case["image_index"]) + '">' +
                         html.escape(case["image_key"]) + '</a></li>' for case in selected_cases if case["mode"] == "joint" and case["seed"] == 0 and case["support"] == "A")
    page = '''<!doctype html><html><meta charset="utf-8"><title>适配对真实新图片的作用</title>
<style>body{font:16px system-ui;max-width:1450px;margin:30px auto;padding:20px;background:#f6f8fc;color:#20334a}img{width:100%;background:white}table{border-collapse:collapse;background:white;width:100%}td,th{border:1px solid #dbe2eb;padding:8px;font-size:13px}section{padding:20px;background:white;border-radius:12px;margin:20px 0}a{color:#225fa8}</style>
<h1>适配对训练图片与同类新图片的作用</h1><p>四域、8个开发任务、两组support、三个种子、三种独立适配，共144次；每次记录第0–100步。</p>
<section><strong>阅读边界：</strong>每次只用25张support训练；另一组25张support和75张query仅用于评价。曲线阴影为观测范围，不是置信区间。每域两个任务，结果用于机制探索，不是独立确认。末轮固定为第100步，未按query选择检查点。</section>
<section><h2>准确率随适配变化</h2><img src="accuracy_pct.png"></section><section><h2>评价损失</h2><img src="ce.png"></section>
<section><h2>最终视觉表征移动</h2><img src="visual_cosine_movement.png"></section><section><h2>类中心与文本对齐</h2><img src="center_text_cosine.png"></section>
<section><h2>模型内部各视觉层</h2><img src="layer_movement.png"></section><section><h2>预先规定类型的事后示例</h2><p>示例只帮助阅读轨迹，不代表独立机制证据。</p><ul>CASES</ul></section>
<section><h2>每次适配与全部图片</h2><table><thead><tr><th>数据集</th><th>任务</th><th>support</th><th>种子</th><th>适配方式</th><th>训练准确率</th><th>未见support准确率</th><th>query准确率</th><th>101步逐图轨迹</th></tr></thead><tbody>TABLE</tbody></table></section>
<section><a href="per_step_metrics.csv">逐步指标</a> · <a href="per_image_summary.csv">逐图摘要</a> · <a href="layer_movements.csv">各层变化</a> · <a href="summary.json">完整汇总</a></section></html>'''
    (out / "index.html").write_text(page.replace("TABLE", ''.join(table)).replace("CASES", case_links))
    print(json.dumps({"analysis": str(out), "endpoints": summary["domain_mode_endpoints"]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run.resolve())
