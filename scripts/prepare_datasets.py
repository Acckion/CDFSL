"""Prepare target pools for the imported JSON-based loader; standard library only."""
import argparse
import ast
import csv
import hashlib
import json
import tarfile
import shutil
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def unpack(path, destination, prefix=None):
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            if prefix and not item.filename.startswith(prefix):
                continue
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError('Unsafe archive member')
            archive.extract(item, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['EuroSAT', 'ISIC', 'CropDiseases', 'ChestX'])
    parser.add_argument('--root', type=Path, default=ROOT / 'datasets')
    args = parser.parse_args()
    root = args.root.resolve()
    destination = root / args.dataset
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / 'novel.json'
    if output.exists():
        raise FileExistsError(f'Index already exists: {output}; review before replacing')
    names, labels, archives = [], [], []
    if args.dataset in ('EuroSAT', 'CropDiseases'):
        filename = 'EuroSAT_RGB.zip' if args.dataset == 'EuroSAT' else 'PlantVillage.zip'
        path = root / 'raw' / filename
        archives.append(path)
        prefix = None if args.dataset == 'EuroSAT' else 'PlantVillage-Dataset-master/raw/color/'
        unpack(path, destination, prefix)
        folders = sorted({p.parent for p in destination.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')})
        class_names = [p.name for p in folders]
        expected = 10 if args.dataset == 'EuroSAT' else 38
        if len(folders) != expected:
            raise ValueError(f'Expected {expected} classes, found {len(folders)}')
        if args.dataset == 'CropDiseases':
            tree = ast.parse((ROOT / 'clip_baseline/network_test_coop_lora.py').read_text())
            lists = [ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.List) and len(n.value.elts) == 38]
            if len(lists) != 1 or lists[0] != class_names:
                raise ValueError('Crop class order does not match baseline prompts')
        for label, folder in enumerate(folders):
            for image in sorted(folder.iterdir()):
                if image.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                    names.append(str(image.resolve()))
                    labels.append(label)
        if args.dataset == 'EuroSAT' and len(names) != 27000:
            raise ValueError(f'Expected 27000 RGB images, found {len(names)}')
    elif args.dataset == 'ISIC':
        for filename in ('ISIC2018_Task3_Training_Input.zip', 'ISIC2018_Task3_Training_GroundTruth.zip'):
            path = root / 'raw' / filename
            archives.append(path)
            unpack(path, destination)
        class_names = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']
        csv_path = destination / 'ISIC2018_Task3_Training_GroundTruth/ISIC2018_Task3_Training_GroundTruth.csv'
        with csv_path.open(newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ['image'] + class_names:
                raise ValueError('Unexpected ISIC columns')
            for row in reader:
                active = [i for i, key in enumerate(class_names) if float(row[key]) != 0]
                if len(active) != 1:
                    raise ValueError('ISIC label is not one-hot')
                names.append(str(destination / 'ISIC2018_Task3_Training_Input' / (row['image'] + '.jpg')))
                labels.append(active[0])
        if len(names) != 10015:
            raise ValueError('Expected 10015 ISIC images')
    else:
        class_names = ['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 'Pneumothorax']
        image_dir = destination / 'images'
        image_dir.mkdir(exist_ok=True)
        for path in sorted((root / 'raw').glob('images_*.tar.gz')):
            archives.append(path)
            with tarfile.open(path) as archive:
                for member in archive:
                    if not member.isfile() or not member.name.endswith('.png'):
                        continue
                    target = image_dir / Path(member.name).name
                    if target.exists():
                        continue
                    with archive.extractfile(member) as source, target.open('wb') as output_image:
                        shutil.copyfileobj(source, output_image)
        csv_path = root / 'raw/Data_Entry_2017_v2020.csv'
        shutil.copyfile(csv_path, destination / 'Data_Entry_2017.csv')
        images = {}
        for image in destination.rglob('*.png'):
            if image.name in images:
                raise ValueError(f'Duplicate image basename: {image.name}')
            images[image.name] = image
        if len(images) != 112120:
            raise ValueError(f'Expected complete NIH pool of 112120 images, found {len(images)}')
        archives.append(csv_path)
        with csv_path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                label = row['Finding Labels']
                if label in class_names:
                    names.append(str(images[row['Image Index']].resolve()))
                    labels.append(class_names.index(label))
    if len(set(names)) != len(names) or not names:
        raise ValueError('Empty or duplicate image pool')
    if any(not Path(name).is_file() for name in names):
        raise ValueError('Missing images')
    counts = Counter(labels)
    if len(counts) != len(class_names) or min(counts.values()) < 65:
        raise ValueError('Insufficient images for 50-shot + 15-query episodes')
    metadata = {'label_names': class_names, 'image_names': names, 'image_labels': labels}
    encoded = json.dumps(metadata, indent=2) + '\n'
    output.write_text(encoded)
    audit = {'dataset': args.dataset, 'images': len(names), 'class_counts': dict(counts), 'index_sha256': sha256(output), 'sources_sha256': {p.name: sha256(p) for p in archives}, 'image_decode_verified': False}
    (destination / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
