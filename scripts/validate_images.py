"""Decode every indexed image before running experiments. Requires Pillow."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image


def validate(name):
    with Image.open(name) as image:
        image.convert('RGB').load()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    metadata = json.loads(args.index.read_text())
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(validate, metadata['image_names']):
            pass
    audit_path = args.index.parent / 'audit.json'
    audit = json.loads(audit_path.read_text())
    audit['image_decode_verified'] = True
    audit_path.write_text(json.dumps(audit, indent=2) + '\n')
    print(f"Decoded {len(metadata['image_names'])} images successfully")


if __name__ == '__main__':
    main()
