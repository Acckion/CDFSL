"""Freeze disjoint support/query assignments for paired method comparisons."""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--way', type=int, default=5)
    parser.add_argument('--shot', type=int, default=5)
    parser.add_argument('--query', type=int, default=15)
    parser.add_argument('--episodes', type=int, default=600)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if min(args.way, args.shot, args.query, args.episodes) < 1:
        parser.error('Sampling counts must be positive')
    raw = args.index.read_bytes()
    metadata = json.loads(raw)
    groups = defaultdict(list)
    if len(metadata['image_names']) != len(metadata['image_labels']):
        parser.error('Image/label lengths differ')
    if len(set(metadata['image_names'])) != len(metadata['image_names']):
        parser.error('Duplicate image paths')
    for i, label in enumerate(metadata['image_labels']):
        groups[label].append(i)
    if len(groups) < args.way or min(map(len, groups.values())) < args.shot + args.query:
        parser.error('Insufficient classes or images for disjoint sampling')
    rng = random.Random(args.seed)
    episodes = []
    for _ in range(args.episodes):
        classes = rng.sample(sorted(groups), args.way)
        sampled = [rng.sample(groups[label], args.shot + args.query) for label in classes]
        episodes.append({'class_ids': classes, 'support': [v[:args.shot] for v in sampled], 'query': [v[args.shot:] for v in sampled]})
    result = {'index_sha256': hashlib.sha256(raw).hexdigest(), 'seed': args.seed, 'way': args.way, 'shot': args.shot, 'query_per_class': args.query, 'episodes': episodes}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream)
        stream.write('\n')
    print(f'Wrote {len(episodes)} episodes to {args.output}')


if __name__ == '__main__':
    main()
