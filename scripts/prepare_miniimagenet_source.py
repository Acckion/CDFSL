"""Download and audit the version-pinned learn2learn miniImageNet source splits."""
import argparse
import csv
import hashlib
import io
import json
import pickle
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'datasets/raw/miniImageNet_learn2learn_7978538'
OUT=ROOT/'datasets/miniImageNet_source'
FILES={
    'train':('mini-imagenet-cache-train.pkl',1145461190,'ee4e80dc7b716f3ceec891d199b5277a',64),
    'validation':('mini-imagenet-cache-validation.pkl',292661258,'c1145a80890b88d54a67d6e0022d53a5',16),
    'test':('mini-imagenet-cache-test.pkl',353647539,'389b6c59d348b2e1ae9610f00a5e6724',20)}


def digest(path,algorithm='sha256'):
    h=hashlib.new(algorithm)
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def fetch(name,url):
    path=RAW/name
    if path.exists():return path
    part=path.with_name(path.name+'.part')
    subprocess.run(['curl','-fLsS','--retry','3','--connect-timeout','30','--max-time','1800',
                    '--speed-time','120','--speed-limit','1024','-C','-','-o',str(part),url],check=True)
    part.rename(path)
    print('Downloaded '+name,flush=True)
    return path


def download(split):
    name,size,md5,_=FILES[split]
    p=fetch(name,'https://zenodo.org/records/7978538/files/'+name)
    if p.stat().st_size!=size or digest(p,'md5')!=md5:raise ValueError('Archive mismatch: '+name)
    csv_name='val.csv' if split=='validation' else split+'.csv'
    fetch(csv_name,'https://raw.githubusercontent.com/twitter-research/meta-learning-lstm/master/data/miniImagenet/'+csv_name)
    return split


class ArrayUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        allowed={('numpy.core.multiarray','_reconstruct'):np.core.multiarray._reconstruct,
                 ('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype,
                 ('_codecs','encode'):__import__('codecs').encode}
        if (module,name) not in allowed:raise ValueError('Unexpected archive object '+module+'.'+name)
        return allowed[module,name]


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    audit={'dataset':'miniImageNet','role':'independent source domain',
           'source':'https://zenodo.org/records/7978538','record_version':'1.0.0',
           'split_reference':'https://github.com/twitter-research/meta-learning-lstm/tree/master/data/miniImagenet',
           'native_resolution':[84,84],'preprocessing_note':'84x84 RGB cached source; resizing to 224 does not restore original fine detail',
           'license_note':'ImageNet-derived research data; learn2learn software license is not an image license',
           'splits':{}}
    class_sets={};all_hashes={};duplicates=[]
    for split,(name,size,md5,nclasses) in FILES.items():
        p=RAW/name
        if p.stat().st_size!=size or digest(p,'md5')!=md5:raise ValueError('Archive mismatch: '+name)
        with p.open('rb') as f:data=ArrayUnpickler(f,encoding='latin1').load()
        images=data['image_data'];classes=data['class_dict']
        assert images.shape==(nclasses*600,84,84,3) and images.dtype==np.uint8
        assert len(classes)==nclasses and all(len(ids)==600 for ids in classes.values())
        ids=[int(i) for row in classes.values() for i in row]
        assert sorted(ids)==list(range(len(images)))
        csv_path=RAW/('val.csv' if split=='validation' else split+'.csv')
        rows=list(csv.DictReader(csv_path.open()))
        assert len(rows)==len(images) and {r['label'] for r in rows}==set(classes)
        class_sets[split]=set(classes)
        hashes=[]
        for i,image in enumerate(images):
            h=hashlib.sha256(image.tobytes()).hexdigest();hashes.append(h)
            if h in all_hashes:duplicates.append({'first':all_hashes[h],'second':[split,i]})
            else:all_hashes[h]=[split,i]
        array_path=OUT/(split+'.npy');index_path=OUT/(split+'.json')
        # Preserve existing prepared arrays rather than silently replacing them.
        if array_path.exists():
            existing=np.load(array_path,mmap_mode='r');assert np.array_equal(existing,images)
        else:np.save(array_path,images)
        index={'dataset':'miniImageNet','split':split,'array_path':str(array_path),
               'native_shape':list(images.shape),'class_names':sorted(classes),
               'class_indices':{c:[int(i) for i in classes[c]] for c in sorted(classes)},
               'archive_sha256':digest(p),'array_sha256':digest(array_path),
               'image_sha256':hashes,'ravi_csv_sha256':digest(csv_path)}
        text=json.dumps(index,indent=2)+'\n'
        if index_path.exists():assert index_path.read_text()==text
        else:index_path.write_text(text)
        audit['splits'][split]={'classes':nclasses,'images':len(images),'images_per_class':600,
            'archive_bytes':size,'archive_md5':md5,'archive_sha256':index['archive_sha256'],
            'array_sha256':index['array_sha256'],'index_sha256':digest(index_path),
            'ravi_csv_sha256':index['ravi_csv_sha256'],'rgb_uint8_shape_verified':True}
        del images,data
        print('Prepared '+split,flush=True)
    assert not any(class_sets[a]&class_sets[b] for a,b in [('train','validation'),('train','test'),('validation','test')])
    audit['class_splits_disjoint']=True
    audit['duplicate_pixel_images']=duplicates
    audit['cross_split_pixel_duplicates']=[d for d in duplicates if d['first'][0]!=d['second'][0]]
    audit['status']='verified' if not audit['cross_split_pixel_duplicates'] else 'cross_split_duplicates_require_review'
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({'status':audit['status'],'images':60000,'duplicates':len(duplicates),'cross_split_duplicates':len(audit['cross_split_pixel_duplicates'])}),flush=True)


def clean_indices():
    audit=json.loads((OUT/'audit.json').read_text())
    excluded={'train':[],'validation':[],'test':[]}
    for duplicate in audit['cross_split_pixel_duplicates']:
        split,i=duplicate['second']
        excluded[split].append(i)
    clean={'status':'verified','policy':'source_dedup_v1: retain earlier split in train/validation/test order; exclude later exact-pixel duplicates from derived indices only',
           'original_audit_sha256':digest(OUT/'audit.json'),'class_splits_disjoint':True,
           'exclusions':excluded,'splits':{}}
    pixel_sets={}
    for split in FILES:
        original=OUT/(split+'.json');index=json.loads(original.read_text())
        index['class_indices']={c:[i for i in ids if i not in excluded[split]] for c,ids in index['class_indices'].items()}
        index['filter_version']='source_dedup_v1';index['excluded_array_ids']=excluded[split]
        index['original_index_sha256']=digest(original)
        path=OUT/(split+'_dedup_v1.json');path.write_text(json.dumps(index,indent=2)+'\n')
        allowed=[i for ids in index['class_indices'].values() for i in ids]
        pixel_sets[split]={index['image_sha256'][i] for i in allowed}
        clean['splits'][split]={'classes':len(index['class_names']),'images':len(allowed),'index_sha256':digest(path),'array_sha256':index['array_sha256']}
    assert not any(pixel_sets[a]&pixel_sets[b] for a,b in [('train','validation'),('train','test'),('validation','test')])
    clean['cross_split_pixel_duplicates']=[]
    (OUT/'audit_dedup_v1.json').write_text(json.dumps(clean,indent=2)+'\n')
    print('Derived source_dedup_v1 indices verified; raw arrays unchanged',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--clean-indices',action='store_true')
    args=parser.parse_args()
    if not (args.download or args.prepare or args.clean_indices):parser.error('Choose download, prepare or clean indices')
    RAW.mkdir(parents=True,exist_ok=True)
    if args.download:
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(download,FILES))
    if args.prepare:prepare()
    if args.clean_indices:clean_indices()


if __name__=='__main__':main()
