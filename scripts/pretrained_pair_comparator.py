"""Strict two-image port of pinned official Qwen reranker image formatting."""
import ast
import hashlib
import numpy as np
from PIL import Image
import torch

SYSTEM = 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'


def reference_formatter(path):
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'Qwen3VLReranker')
    node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in ['format_mm_content', 'format_mm_instruction']]
    assert len(node.body) == 2
    tree = ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), node], type_ignores=[]))
    scope = dict(Image=Image)
    exec(compile(tree, str(path), 'exec'), scope)
    ref = scope['Qwen3VLReranker']()
    ref.min_pixels = ref.max_pixels = 50176
    ref.default_instruction = ''
    return ref


def messages(a, b, instruction):
    return [dict(role='system', content=[dict(type='text', text=SYSTEM)]),
            dict(role='user', content=[dict(type='text', text='<Instruct>: ' + instruction),
                 dict(type='text', text='<Query>:'), dict(type='image', image=a, min_pixels=50176, max_pixels=50176),
                 dict(type='text', text='\n<Document>:'), dict(type='image', image=b, min_pixels=50176, max_pixels=50176)])]


def tokenize(processor, a, b, instruction, reference=None):
    mm = messages(a, b, instruction)
    text = processor.apply_chat_template([mm], tokenize=False, add_generation_prompt=True)
    if reference is not None:
        ref = reference.format_mm_instruction(query_image=a, doc_image=b, instruction=instruction)
        assert mm == ref
        assert text == processor.apply_chat_template([ref], tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=[a, b], do_resize=False, padding=True, return_tensors='pt')
    assert inputs['image_grid_thw'].tolist() == [[1, 14, 14], [1, 14, 14]]
    assert inputs['input_ids'].shape[0] == 1 and inputs['input_ids'].shape[1] < 512
    return inputs


def parameter_hash(model, projection):
    h = hashlib.sha256()
    for name, p in list(model.named_parameters()) + [('binary_projection', projection)]:
        a = p.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(a.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def ranking_summary(pair_logits, clip_logits, anchor_classes):
    classes = sorted(set(anchor_classes.tolist()))
    acc = {}
    for name, z in {**pair_logits, 'CLIP': clip_logits}.items():
        assert z.shape == (128, 2)
        acc[name] = (z[:, 0] > z[:, 1]).astype(float) + .5 * (z[:, 0] == z[:, 1])
    means = {k: float(v.mean() * 100) for k, v in acc.items()}
    by = {k: [float(v[anchor_classes == c].mean() * 100) for c in classes] for k, v in acc.items()}
    draw = np.random.default_rng(83862).integers(16, size=(4000, 16))
    delta = {}
    for other in ['Instruct', 'CLIP']:
        d = np.array(by['Reranker']) - by[other]
        delta[other] = dict(mean_pp=float(d.mean()), CI95_pp=np.quantile(d[draw].mean(1), [.025, .975]).tolist(), by_source_class_pp=d.tolist())
    count = int(np.sum(np.array(by['Reranker']) >= np.array(by['CLIP'])))
    gates = dict(Reranker_at_least75pp=means['Reranker'] >= 75,
                 gain_vs_Instruct_at_least5pp=delta['Instruct']['mean_pp'] >= 5,
                 gain_vs_CLIP_at_least3pp=delta['CLIP']['mean_pp'] >= 3,
                 paired_lower_vs_Instruct_positive=delta['Instruct']['CI95_pp'][0] > 0,
                 paired_lower_vs_CLIP_positive=delta['CLIP']['CI95_pp'][0] > 0,
                 twelve_source_classes_nonnegative=count >= 12, all_numeric_checks=True)
    return dict(accuracy_pp=means, by_source_class_accuracy_pp=by, comparisons=delta,
                nonnegative_source_classes_vs_CLIP=count, gates=gates, source_capability_gate_passed=all(gates.values()))
