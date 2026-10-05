"""Download public target datasets using curl, with resumable partial files."""
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOX = 'https://nihcc.app.box.com/index.php?rm=box_download_shared_file&vanity_name=ChestXray-NIHCC&file_id=f_'
CHEST_IDS = [219764235225, 219767703471, 219770039352, 221185642661, 219776556743, 219777758783, 220610700915, 219776273384, 219782291318, 219781375034, 219777519815, 219778785923]
SOURCES = {
    'EuroSAT': [('EuroSAT_RGB.zip', 'https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip')],
    'ISIC': [(name + '.zip', 'https://isic-archive.s3.amazonaws.com/challenges/2018/' + name + '.zip') for name in ['ISIC2018_Task3_Training_Input', 'ISIC2018_Task3_Training_GroundTruth']],
    'CropDiseases': [('PlantVillage.zip', 'https://codeload.github.com/spMohanty/PlantVillage-Dataset/zip/refs/heads/master')],
    'ChestX': [('Data_Entry_2017_v2020.csv', BOX + '219760887468')] + [(f'images_{i:03d}.tar.gz', BOX + str(file_id)) for i, file_id in enumerate(CHEST_IDS, 1)],
}


def download(item):
    name, url = item
    destination = ROOT / 'datasets/raw' / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print(f'Existing: {name}; validate before use', flush=True)
        return
    partial = destination.with_name(name + '.part')
    print(f'Downloading: {name}', flush=True)
    subprocess.run(['curl', '-fL', '--retry', '3', '--connect-timeout', '30', '--speed-limit', '1024', '--speed-time', '120', '-sS', '-C', '-', '-o', str(partial), url], check=True)
    partial.rename(destination)
    print(f'Complete: {name} ({destination.stat().st_size} bytes)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', nargs='+', choices=list(SOURCES), default=list(SOURCES))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 8:
        parser.error('workers must be between 1 and 8')
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(download, [item for name in args.dataset for item in SOURCES[name]]))


if __name__ == '__main__':
    main()
