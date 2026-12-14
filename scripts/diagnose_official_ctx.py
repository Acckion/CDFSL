"""Frozen official TF CrossTransformers checkpoint: pairing and information pilot.

Run in .venv-ctx-reference. Uses the unmodified official backbone and learner;
target images never train model weights or select settings. Raw outputs ignored.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'experiments/vendor/meta-dataset-main'
sys.path.insert(0, str(VENDOR))

import gin
import numpy as np
import tensorflow.compat.v1 as tf
from PIL import Image, ImageDraw
from meta_dataset.data.decoder import ImageDecoder
from meta_dataset.learners.metric_learners import CrossTransformerLearner
from meta_dataset.models.functional_backbones import resnet34

DATASETS = {'CropDiseases': 'CropDiseases', 'EuroSAT': 'EuroSAT RGB',
            'ISIC': 'ISIC 2018 Task 3', 'ChestX': 'ChestX'}
SHIFTS = (37, 73, 109)  # Fixed interventions; preserve mass within each image.


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def sha_array(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def manifest(dataset, shot):
    folder = ROOT / 'datasets' / dataset
    ip, mp = folder/'novel.json', folder/f'episodes_{shot}shot_seed0.json'
    index, episodes = json.loads(ip.read_text()), json.loads(mp.read_text())
    audit = json.loads((folder/'audit.json').read_text())
    if sha(ip) != episodes['index_sha256'] or sha(ip) != audit['index_sha256'] or not audit['image_decode_verified']:
        raise ValueError('Data audit or index hash mismatch')
    if (episodes['way'], episodes['shot'], episodes['query_per_class']) != (5, shot, 15):
        raise ValueError('Unexpected episode protocol')
    return index, episodes, {'index_sha256': sha(ip), 'manifest_sha256': sha(mp), 'audit': audit}


class OfficialModel:
    def __init__(self, checkpoint):
        self.graph = tf.Graph()
        with self.graph.as_default():
            gin.bind_parameter('bn.use_ema', True)
            self.encoded = tf.placeholder(tf.string, [])
            self.decoded = ImageDecoder(224, skip_tfexample_decoding=True)(self.encoded)
            self.images = tf.placeholder(tf.float32, [None, 224, 224, 3])
            self.features = resnet34(self.images, is_training=False, weight_decay=0.,
                                     max_stride=16, deeplab_alignment=False,
                                     keep_spatial_dims=True)['embeddings']
            self.support = tf.placeholder(tf.float32, [None, 14, 14, 512])
            self.query = tf.placeholder(tf.float32, [None, 14, 14, 512])
            self.labels = tf.placeholder(tf.int32, [None])
            self.learner = CrossTransformerLearner(
                is_training=False, logit_dim=5, transductive_batch_norm=False,
                backprop_through_moments=True, embedding_fn=resnet34,
                input_shape=[224, 224, 3], rematerialize=False,
                query_dim=128, val_dim=128, tformer_weight_decay=0.)
            self.logits = self.learner.compute_logits_for_episode(
                self.support, self.query,
                SimpleNamespace(onehot_support_labels=tf.one_hot(self.labels, 5)))
            variables = tf.global_variables()
            shapes = tf.train.load_checkpoint(str(checkpoint)).get_variable_to_shape_map()
            for v in variables:
                if v.op.name not in shapes or list(v.shape) != shapes[v.op.name]:
                    raise ValueError(f'Missing or incompatible trained tensor {v.op.name}')
            self.loaded_variables = {v.op.name: v.shape.as_list() for v in variables}
            saver = tf.train.Saver(var_list=variables)
        self.session = tf.Session(graph=self.graph, config=tf.ConfigProto(
            intra_op_parallelism_threads=2, inter_op_parallelism_threads=2,
            device_count={'GPU': 0}))
        saver.restore(self.session, str(checkpoint))
        reader = tf.train.load_checkpoint(str(checkpoint))
        self.key = reader.get_tensor('tformer_keys/weight').reshape(512, 128)
        self.value = reader.get_tensor('tformer_values/weight').reshape(512, 128)

    def decode(self, path):
        # Official decoder; errors propagate, with no substituted images.
        return self.session.run(self.decoded, {self.encoded: Path(path).read_bytes()})

    def extract(self, images, batch=8):
        result = np.concatenate([self.session.run(self.features, {self.images: images[i:i+batch]})
                                 for i in range(0, len(images), batch)])
        if result.shape[1:] != (14, 14, 512) or not np.isfinite(result).all():
            raise ValueError('Invalid feature output')
        return result

    def official_scores(self, support, query, labels):
        return self.session.run(self.logits, {self.support: support, self.query: query, self.labels: labels})


def pairing(model, support, query, labels):
    """Official head math with interventions; no query labels are accepted."""
    sf, qf = support.reshape(len(support), 196, 512), query.reshape(len(query), 196, 512)
    sk, qk, sv, qv = sf@model.key, qf@model.key, sf@model.value, qf@model.value
    scores, uniform, shifted, weights = [], [], [[] for _ in SHIFTS], []
    for c in np.unique(labels):
        keys, values = sk[labels == c].reshape(-1, 128), sv[labels == c].reshape(-1, 128)
        logits = qk @ keys.T / math.sqrt(128)
        a = np.exp(logits - logits.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        distance = lambda p: -((p-qv)**2).sum(-1).mean(-1)
        scores.append(distance(a@values))
        uniform.append(distance(values.mean(0)))
        for row, shift in zip(shifted, SHIFTS):
            broken_values = np.roll(sv[labels == c], shift, axis=1).reshape(-1, 128)
            row.append(distance(a@broken_values))
        weights.append(a)
    return {'ctx': np.stack(scores, -1), 'uniform': np.stack(uniform, -1),
            **{f'broken_{s}': np.stack(v, -1) for s, v in zip(SHIFTS, shifted)}}, weights


def known_geometry(model, support, flipped):
    rows = []
    p = np.arange(196)
    target = (p//14)*14 + 13 - p%14
    for a, b in zip(support, flipped):
        _, self_attention = pairing(model, a[None], a[None], np.array([0]))
        _, flip_attention = pairing(model, b[None], a[None], np.array([0]))
        own, flip = self_attention[0][0], flip_attention[0][0]
        top5 = np.argpartition(flip, -5, axis=-1)[:, -5:]
        rows.append({'identity_top1': float((own.argmax(-1)==p).mean()),
                     'flip_top1': float((flip.argmax(-1)==target).mean()),
                     'flip_top5': float((top5==target[:, None]).any(-1).mean())})
    return {'per_support': rows, 'mean': {k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
            'chance_top1': 1/196, 'chance_top5': 5/196,
            'limitation': 'Known same-image geometry, not cross-instance semantic ground truth.'}


def preview(path, support, query, attention, shot):
    # Fixed first query, four predetermined central patches; no outcome selection.
    points = (45, 90, 105, 150)
    canvas = Image.new('RGB', (744, len(points)*250), 'white')
    draw = ImageDraw.Draw(canvas)
    def native(x):
        return Image.fromarray(np.uint8(np.clip((x+1)*127.5, 0, 255)))
    for row, point in enumerate(points):
        y = row*250
        q = native(query[0]); d = ImageDraw.Draw(q)
        r, c = divmod(point, 14)
        d.rectangle((c*16, r*16, c*16+16, r*16+16), outline='red', width=3)
        canvas.paste(q, (0, y+24))
        draw.text((0, y+4), f'query 0 patch {point}', fill='black')
        for col, cl in enumerate((0, 1), 1):
            w = attention[cl][0, point]
            image_id, patch = divmod(int(w.argmax()), 196)
            image = native(support[cl*shot+image_id]); d = ImageDraw.Draw(image)
            r, c = divmod(patch, 14)
            d.rectangle((c*16, r*16, c*16+16, r*16+16), outline='red', width=3)
            canvas.paste(image, (col*248, y+24))
            draw.text((col*248, y+4), f'class {cl} image {image_id} p={w.max():.3f}', fill='black')
    canvas.save(path)


def evaluate(scores, labels):
    predicted = scores.argmax(-1)
    wrong = scores.copy(); wrong[np.arange(len(labels)), labels] = -np.inf
    return {'accuracy_pct': float((predicted == labels).mean()*100),
            'mean_true_class_margin': float((scores[np.arange(len(labels)), labels]-wrong.max(-1)).mean()),
            'predicted_class_rows': predicted.tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--shots', nargs='+', type=int, choices=(1, 5), default=[1, 5])
    p.add_argument('--queries-per-class', type=int, choices=(1, 15), default=15)
    args = p.parse_args()
    if not 1 <= args.episodes <= 10:
        p.error('Bounded reference pilot: 1 to 10 episodes per dataset/shot')
    tf.disable_eager_execution()
    started = time.time()
    out = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_official_ctx')
    out.mkdir(parents=True)
    weights = ROOT/'experiments/weights/official_ctx'
    meta = {'status': 'running', 'smoke': args.smoke, 'command': sys.argv,
            'settings': vars(args), 'checkpoint': 'official CTX; fixed before target evaluation',
            'source': 'https://storage.googleapis.com/dm_crosstransformer/ctx.zip',
            'source_training': 'ImageNet Meta-Dataset train-on-ILSVRC; official retrained checkpoint',
            'target_training': False, 'query_adaptation': False, 'seed': 0,
            'preprocessing': 'official ImageDecoder: bilinear 224x224 align_corners=True, RGB [-1,1]; no CLIP crop/normalization',
            'normalization': 'source EMA batch norm; no target statistic updates',
            'checkpoint_hashes': {f.name: sha(f) for f in weights.glob('ctx*')},
            'script_sha256': sha(__file__), 'official_code_sha256': {
                str(f.relative_to(VENDOR)): sha(f) for f in [
                    VENDOR/'meta_dataset/models/functional_backbones.py',
                    VENDOR/'meta_dataset/learners/metric_learners.py',
                    VENDOR/'meta_dataset/data/decoder.py']},
            'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'git_status': subprocess.check_output(['git', 'status', '--porcelain'], text=True),
            'python': sys.version, 'tensorflow': tf.__version__, 'numpy': np.__version__,
            'device': 'CPU, 2 intra/inter-op threads; no GPU run', 'conditions': []}
    (out/'git.diff').write_bytes(subprocess.check_output(['git', 'diff']))
    (out/'environment.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    (out/'script_snapshot.py').write_bytes(Path(__file__).read_bytes())
    save = lambda: (out/'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    save()
    try:
        model = OfficialModel(weights/'ctx.ckpt')
        frozen_before = [sha_array(v) for v in model.session.run(model.graph.get_collection(tf.GraphKeys.GLOBAL_VARIABLES))]
        meta['loaded_variables'] = model.loaded_variables
        for dataset in args.datasets:
            for shot in args.shots:
                for episode_id in range(1 if args.smoke else args.episodes):
                    begin = time.time()
                    index, manifests, data_meta = manifest(dataset, shot)
                    ep = manifests['episodes'][episode_id]
                    qpc = 1 if args.smoke else args.queries_per_class
                    support_ids = [i for row in ep['support'] for i in row]
                    query_ids = [i for row in ep['query'] for i in row[:qpc]]
                    if len(set(support_ids+query_ids)) != len(support_ids+query_ids):
                        raise ValueError('Repeated images or support/query overlap')
                    for c, rows in zip(ep['class_ids'], zip(ep['support'], ep['query'])):
                        if any(index['image_labels'][i] != c for row in rows for i in row):
                            raise ValueError('Class assignments do not match index')
                    images = {i: model.decode(index['image_names'][i]) for i in support_ids+query_ids}
                    support = np.stack([images[i] for i in support_ids])
                    query = np.stack([images[i] for i in query_ids])
                    sf, qf = model.extract(support), model.extract(query)
                    ff = model.extract(support[:, :, ::-1].copy()) if episode_id == 0 else None
                    labels = np.repeat(np.arange(5), shot).astype(np.int32)
                    all_scores = {k: [] for k in ['ctx', 'uniform']+[f'broken_{s}' for s in SHIFTS]}
                    entropy, mass_error, first_attention = [], 0., None
                    parity = 0.
                    for offset in range(0, len(qf), 5):
                        scores, attn = pairing(model, sf, qf[offset:offset+5], labels)
                        official = model.official_scores(sf, qf[offset:offset+5], labels)
                        np.testing.assert_allclose(scores['ctx'], official, rtol=2e-5, atol=2e-4)
                        parity = max(parity, float(np.max(np.abs(scores['ctx']-official))))
                        for k, values in scores.items(): all_scores[k].append(values)
                        for a in attn:
                            mass_error = max(mass_error, float(np.max(np.abs(a.sum(-1)-1))))
                            entropy.append(float(-(a*np.log(np.maximum(a, 1e-30))).sum(-1).mean()/math.log(a.shape[-1])))
                        if first_attention is None: first_attention = attn
                    all_scores = {k: np.concatenate(v) for k, v in all_scores.items()}
                    # Labels are introduced only now, for reporting fixed predictions.
                    qlabels = np.repeat(np.arange(5), qpc)
                    metrics = {k: evaluate(v, qlabels) for k, v in all_scores.items()}
                    original = all_scores['ctx'].argmax(-1) == qlabels
                    controls = {}
                    for k in all_scores:
                        if k == 'ctx': continue
                        other = all_scores[k].argmax(-1) == qlabels
                        controls[k] = {'ctx_rescues': int((original & ~other).sum()),
                                       'ctx_harms': int((~original & other).sum()),
                                       'prediction_disagreements': int((all_scores['ctx'].argmax(-1)!=all_scores[k].argmax(-1)).sum())}
                    record = {'dataset': DATASETS[dataset], 'shot': shot, 'episode_id': episode_id,
                              'assignments': ep, 'evaluated_query_ids': query_ids, 'query_count': len(query_ids),
                              **data_meta, 'selected_image_sha256': {index['image_names'][i]: sha(index['image_names'][i]) for i in images},
                              'scores': {k: v.tolist() for k, v in all_scores.items()}, 'metrics': metrics,
                              'paired_controls': controls, 'geometry': known_geometry(model, sf, ff) if ff is not None else None,
                              'normalized_attention_entropy': float(np.mean(entropy)),
                              'max_class_mass_error': mass_error, 'official_logits_parity_max_abs_error': parity,
                              'elapsed_seconds': time.time()-begin,
                              'semantic_correspondence_ground_truth': None}
                    name = f'{dataset}_{shot}shot_episode{episode_id}'
                    if episode_id == 0:
                        preview(out/(name+'_pairing.png'), support, query, first_attention, shot)
                    (out/(name+'.json')).write_text(json.dumps(record, indent=2)+'\n')
                    meta['conditions'].append({k: record[k] for k in ['dataset', 'shot', 'episode_id', 'query_count', 'metrics', 'paired_controls', 'geometry', 'normalized_attention_entropy', 'official_logits_parity_max_abs_error', 'elapsed_seconds']})
                    save()
                    print(json.dumps({'dataset': DATASETS[dataset], 'shot': shot,
                                      'accuracy': {k: v['accuracy_pct'] for k, v in metrics.items()},
                                      'geometry': record['geometry']['mean'] if record['geometry'] else None}), flush=True)
        frozen_after = [sha_array(v) for v in model.session.run(model.graph.get_collection(tf.GraphKeys.GLOBAL_VARIABLES))]
        if frozen_before != frozen_after:
            raise ValueError('Frozen official model state changed during inference')
        meta['model_state_unchanged'] = True
        meta['status'] = 'completed'
    except BaseException as e:
        meta['status'] = 'failed'; meta['error'] = repr(e)
        raise
    finally:
        meta['runtime_seconds'] = time.time()-started
        save(); print(str(out), flush=True)


if __name__ == '__main__': main()
