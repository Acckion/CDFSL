"""Run the authorized paired diagnostic queue, one subprocess per shared GPU.

Status is durable, and failed jobs stop pending jobs without killing other users'
processes. --resume-study retries unfinished conditions from their first episode;
completed conditions are retained. No automatic hyperparameter/OOM retries.
"""
import argparse
import concurrent.futures
import json
import os
import queue
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def report(study_dir):
    status = json.loads((study_dir / 'status.json').read_text())
    for job in status['jobs']:
        files = sorted((study_dir / job['id']).glob('*/episodes.jsonl'))
        job['completed_episodes_latest_attempt'] = sum(1 for _ in files[-1].open()) if files else 0
    print(json.dumps(status, indent=2))


def aggregate(study_dir, status):
    """Report seed means separately; never promote the best seed to primary."""
    result = {'expected_conditions': len(status['jobs']), 'completed_conditions': 0,
              'accuracy_pct_by_dataset_shot': {},
              'note': 'Seed means and between-seed population std; episode CIs are in each run summary.'}
    for job in status['jobs']:
        if job['state'] != 'complete':
            continue
        summary = json.loads((Path(job['run_dir']) / 'summary.json').read_text())
        result['completed_conditions'] += 1
        key = f'{summary["dataset"]} / {summary["shot"]}-shot'
        group = result['accuracy_pct_by_dataset_shot'].setdefault(key, {})
        for mode in ['joint', 'lora_only', 'coop_only', 'joint_additive']:
            values = group.setdefault(mode, {'seed_means': {}})['seed_means']
            values[str(job['seed'])] = summary['metrics'][mode]['query']['accuracy_pct']['mean']
    for group in result['accuracy_pct_by_dataset_shot'].values():
        for values in group.values():
            numbers = list(values['seed_means'].values())
            mean = sum(numbers) / len(numbers)
            values['mean_across_completed_seeds'] = mean
            values['between_seed_population_std'] = (sum((v - mean)**2 for v in numbers) / len(numbers))**0.5
            values['n_seeds'] = len(numbers)
    target = study_dir / 'aggregate.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'experiments/configs/interaction_comparison.json')
    parser.add_argument('--resume-study', type=Path)
    parser.add_argument('--status', type=Path, help='Print progress and exit without launching anything')
    args = parser.parse_args()
    if args.status:
        report(args.status.resolve())
        return
    config = json.loads(args.config.read_text())
    weights = (ROOT / config['weights']).resolve()
    if not weights.is_file():
        parser.error(f'Missing official weight file: {weights}')
    if len(config['gpus']) != len(set(config['gpus'])) or not config['gpus']:
        parser.error('GPU list must be nonempty and unique')
    if args.resume_study:
        study_dir = args.resume_study.resolve()
        if json.loads((study_dir / 'config.json').read_text()) != config:
            parser.error('Resume configuration differs from the recorded study')
        status = json.loads((study_dir / 'status.json').read_text())
        for job in status['jobs']:
            if job['state'] != 'complete':
                job['state'] = 'pending'
    else:
        study_dir = ROOT / 'experiments/runs' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ_interaction_study')
        study_dir.mkdir(parents=True, exist_ok=False)
        (study_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        jobs = [{'id': f'{dataset}_{shot}shot_seed{seed}', 'dataset': dataset, 'shot': shot,
                 'seed': seed, 'state': 'pending'}
                for seed in config['seeds'] for dataset in config['datasets'] for shot in config['shots']]
        status = {'study_dir': str(study_dir), 'created_at': timestamp(), 'jobs': jobs}
    status['launcher_pid'] = os.getpid()
    status['launcher_command'] = sys.argv
    lock = threading.Lock()
    stop = threading.Event()
    pending = queue.Queue()
    for job in status['jobs']:
        if job['state'] == 'pending':
            pending.put(job)

    def save():
        status['updated_at'] = timestamp()
        temporary = study_dir / 'status.tmp'
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(study_dir / 'status.json')
        aggregate(study_dir, status)

    def worker(gpu):
        while not stop.is_set():
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            output_root = study_dir / job['id']
            output_root.mkdir(exist_ok=True)
            command = ['bash', str(ROOT / 'scripts/run_python.sh'), str(ROOT / 'scripts/compare_adaptation.py'),
                       '--weights', str(weights), '--device', 'cuda', '--datasets', job['dataset'],
                       '--shots', str(job['shot']), '--seeds', str(job['seed']),
                       '--episodes', str(config['episodes']), '--steps', str(config['steps']),
                       '--eval-batch-size', str(config['eval_batch_size']),
                       '--gpu-memory-limit-gib', str(config['gpu_memory_limit_gib']),
                       '--output-root', str(output_root)]
            if config['save_logits']:
                command.append('--save-logits')
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            log = output_root / f'attempt_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")}.log'
            with log.open('x') as stream:
                process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
                with lock:
                    job.update(state='running', gpu=gpu, pid=process.pid, command=command,
                               log=str(log), started_at=timestamp())
                    save()
                    print(f'Started {job["id"]} GPU={gpu} PID={process.pid}', flush=True)
                code = process.wait()
            summaries = sorted(output_root.glob('*/summary.json'))
            valid_summary = False
            if code == 0 and summaries:
                summary = json.loads(summaries[-1].read_text())
                valid_summary = (summary['status'] == 'complete' and summary['seed'] == job['seed'] and
                                 summary['shot'] == job['shot'] and
                                 summary['metrics']['joint']['query']['accuracy_pct']['n'] == config['episodes'])
            with lock:
                job.update(state='complete' if valid_summary else 'failed', exit_code=code, finished_at=timestamp())
                if valid_summary:
                    job['run_dir'] = str(summaries[-1].parent)
                else:
                    stop.set()
                save()
                print(f'{job["state"]}: {job["id"]}', flush=True)
            pending.task_done()

    with lock:
        save()
    print(f'STUDY_DIR={study_dir}', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(config['gpus'])) as pool:
        futures = [pool.submit(worker, gpu) for gpu in config['gpus']]
        for future in futures:
            try:
                future.result()
            except Exception:
                stop.set()
                raise
    with lock:
        status['launcher_finished_at'] = timestamp()
        status['state'] = 'failed' if stop.is_set() else 'complete'
        save()
    if stop.is_set():
        sys.exit(1)


if __name__ == '__main__':
    main()
