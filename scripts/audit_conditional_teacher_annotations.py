"""Source annotation inventory, not a model or CDFSL accuracy experiment."""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
REVISION = '7cb263583a36a39a473c8fcf1482153050c1965f'
RAW = ROOT / 'experiments/runtime/conditional_teacher_annotations_20261026' / REVISION


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def inventory(records, include_overall):
    items = []
    for index, row in enumerate(records):
        factors = [f for f in row['factors'] if include_overall or f['name'].strip().lower() != 'overall']
        if not factors:
            continue
        valid_factors = [f for f in factors if f['label'] != 'uncertain']
        probs = [[Fraction(str(v)) for v in f['probs']] for f in valid_factors]
        winners = []
        for prob in probs:
            top = [j for j, v in enumerate(prob) if v == max(prob)]
            winners.append(top[0] if len(top) == 1 else None)
        eligible = [j for j, winner in enumerate(winners) if winner is not None]
        pairs = [(a,b) for a,b in itertools.combinations(eligible, 2)
                 if valid_factors[a]['name'].strip().lower() != valid_factors[b]['name'].strip().lower()]
        changed = sum(winners[a] != winners[b] for a, b in pairs)
        vote_sums = [sum((prob[j] for prob in probs), Fraction()) for j in range(3)]
        fixed = max(vote_sums) / len(probs) if probs else Fraction()
        conditioned = sum((max(prob) for prob in probs), Fraction()) / len(probs) if probs else Fraction()
        assert conditioned >= fixed
        items.append(dict(row_index=index, factors=len(factors), unique_top_factors=len(eligible),
                          valid_vote_factors=len(valid_factors),
                          uncertain_factors=len(factors)-len(valid_factors),
                          tied_top_factors=len(valid_factors)-len(eligible),
                          different_question_pairs=len(pairs), answer_switch_pairs=changed,
                          has_answer_switch=changed > 0,
                          best_fixed_vote_choice=float(fixed),
                          best_per_condition_vote_choice=float(conditioned),
                          annotated_conditioning_gap=float(conditioned-fixed)))
    count = len(items)
    assert count
    reference_items = [item for item in items if item['valid_vote_factors']]
    macro = {key: sum(item[key] for item in reference_items) / len(reference_items) for key in
             ['best_fixed_vote_choice', 'best_per_condition_vote_choice', 'annotated_conditioning_gap']}
    return dict(triplet_rows=count, factors=sum(item['factors'] for item in items),
                unique_top_factors=sum(item['unique_top_factors'] for item in items),
                uncertain_factors=sum(item['uncertain_factors'] for item in items),
                tied_top_factors=sum(item['tied_top_factors'] for item in items),
                triplets_with_answer_switch=sum(item['has_answer_switch'] for item in items),
                different_question_pairs=sum(item['different_question_pairs'] for item in items),
                answer_switch_pairs=sum(item['answer_switch_pairs'] for item in items),
                triplets_with_valid_vote_references=len(reference_items),
                triplet_equal_weight_vote_references=macro), items


def main():
    begin = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('60secondCPUcap')))
    signal.setitimer(signal.ITIMER_REAL, 60)
    source = RAW / 'val_split.jsonl'
    assert sha(source) == 'd05c391e6ffa425547335eed8874c9be6dd0ae7bd57adfd1d6e788649488dad2'
    assert (RAW / 'LICENSE').exists()
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_conditional_teacher_annotation_inventory')
    run.mkdir()
    shutil.copy2(__file__, run / 'source.py')
    write(run / 'registration.json', dict(
        UTC=datetime.now(timezone.utc).isoformat(),
        source='sywang/tpips-odd-one-out validation annotations only', revision=REVISION,
        primary='Inventory non-overall aspect pairs with distinct unique-top human answers on identical ordered image triplets.',
        secondary='Report all-factor inventory and annotation-derived vote-choice references,including tied human answers.',
        reference_definition='max_k mean_c p_human(k|images,c) versus mean_c max_k p_human(k|images,c). These are annotation-derived references,not human-consensus or model accuracy.',
        data_quality='Check finite3wayprobabilities,simplex tolerance1e-6 for answered rows,and explicit uncertain+[0,0,0] rows separately;canonical labels,unique-top label consistency,duplicate triplet paths and repeated question strings. Do not alter rows.',
        uncertain_handling='Keep and count uncertain records. Their zero vote mass is not a3wayprobability distribution. Exclude them only from defined-answer pairs and vote-choice references;do not normalize or relabel.',
        preserved_schema_failure='experiments/runs/20261026T094454_726989Z_conditional_teacher_annotation_inventory/failure.json',
        budget=dict(CPU_seconds=60,host_RSS_MiB=128,GPU_seconds=0),
        source_hashes={str(source): sha(source), str(RAW/'LICENSE'): sha(RAW/'LICENSE'), str(Path(__file__)): sha(__file__)},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command='CUDA_VISIBLE_DEVICES= python scripts/audit_conditional_teacher_annotations.py',
        model_forwards=0,images_loaded=0,test_split_opened=False,target_data=False,
        validation_annotations_become_development=True,no_method_selection_or_CI=True,goal_complete=False))
    records = []
    blank_lines = 0
    for line in source.read_text().splitlines():
        if not line.strip():
            blank_lines += 1
            continue
        records.append(json.loads(line))
    ordered = Counter()
    unordered = Counter()
    image_ids = set()
    duplicate_questions = 0
    factors = 0
    for row in records:
        paths = tuple(row[key] for key in ['p0_path','p1_path','p2_path'])
        assert len(set(paths)) == 3
        ordered[paths] += 1
        unordered[tuple(sorted(paths))] += 1
        image_ids.update(paths)
        assert row['factors']
        names = Counter()
        for factor in row['factors']:
            name = factor['name']
            assert isinstance(name,str) and name.strip()
            names[name.strip().lower()] += 1
            prob = factor['probs']
            assert len(prob) == 3 and all(math.isfinite(v) and 0 <= v <= 1 for v in prob)
            assert factor['label'] in ['p0','p1','p2','uncertain']
            if factor['label'] == 'uncertain':
                assert prob == [0.0,0.0,0.0]
            else:
                assert abs(sum(prob)-1) <= 1e-6
                top = [j for j, value in enumerate(prob) if value == max(prob)]
                assert int(factor['label'][1]) in top
            factors += 1
        duplicate_questions += sum(value-1 for value in names.values())
    primary, rows = inventory(records, False)
    secondary, _ = inventory(records, True)
    elapsed = time.monotonic()-begin
    peak = int(next(x for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmHWM:')).split()[1])/1024
    assert elapsed <= 60 and peak <= 128
    result = dict(status='completed_source_annotation_inventory_not_model_evaluation',UTC=datetime.now(timezone.utc).isoformat(),
                  run=str(run.relative_to(ROOT)),revision=REVISION,source_sha256=sha(source),script_sha256=sha(__file__),
                  source_rows=len(records),factors=factors,unique_image_path_ids=len(image_ids),
                  blank_lines=blank_lines,ordered_triplet_duplicates=sum(v-1 for v in ordered.values()),
                  unordered_triplet_duplicates=sum(v-1 for v in unordered.values()),duplicate_question_names=duplicate_questions,
                  non_overall=primary,all_factors=secondary,
                  boundaries=['Path identity is not verified pixel identity. No images or model weights loaded.',
                              'Switching human-majority answers checks whether the question matters;it does not establish clinical attributes,CDFSL classifier gains,or teacher transferability.',
                              'A question-insensitive answer is fixed within each image triplet. CoOp+LoRA alreadyconditions on support;this annotation reference is not an upperbound on that baseline.',
                              'Public validation labels are development material from this audit onward. No test split opened.'],
                  CPU_seconds=elapsed,peak_host_RSS_MiB=peak,new_GPU_seconds=0,new_model_forwards=0,
                  new_neural_fits=0,independent_CDFSL_confirmation=False,new_method_claim=False,goal_complete=False)
    write(run / 'per_triplet_inventory.json', rows)
    write(run / 'result.json', result)
    write(ROOT / 'experiments/results/conditional_teacher_annotation_inventory_20261026.json', result)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(result,ensure_ascii=False))


if __name__ == '__main__':
    main()
