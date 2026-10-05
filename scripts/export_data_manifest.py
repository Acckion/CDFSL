"""Export verified local data provenance without committing images or paths."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/data-manifest.json')
    args = parser.parse_args()
    result = {}
    for dataset in ['CropDiseases', 'EuroSAT', 'ISIC', 'ChestX']:
        folder = ROOT / 'datasets' / dataset
        audit = json.loads((folder / 'audit.json').read_text())
        index = (folder / 'novel.json').read_bytes()
        if not audit['image_decode_verified'] or hashlib.sha256(index).hexdigest() != audit['index_sha256']:
            raise ValueError(f'{dataset}: missing or stale image validation')
        metadata = json.loads(index)
        audit['class_names'] = metadata['label_names']
        audit['episode_manifests_sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(folder.glob('episodes_*.json'))}
        result[dataset] = audit
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f'Exported verified provenance for {len(result)} datasets: {args.output}')


if __name__ == '__main__':
    main()
