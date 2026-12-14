"""Bounded range delivery of one pinned public checkpoint; accept only full LFS hash."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'experiments/weights/FGAesQ_reference_75df5481'
SIZE=599232198;DIGEST='7249cd7066aae7067258cc28d13fef1a369693e557c2fd9ac172edfaebd1af65'
URL='https://huggingface.co/yzc002/FGAesQ/resolve/75df5481b05bf6d086df017aa2fb04be00aa39f9/FGAesQ.pt?download=true'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    start=time.monotonic();deadline=start+460;chunks=DEST/'ranges';chunks.mkdir(exist_ok=True)
    block=4*1024**2;n=(SIZE+block-1)//block
    meta=dict(status='downloading',source=URL,revision='75df5481b05bf6d086df017aa2fb04be00aa39f9',expected_bytes=SIZE,expected_sha256=DIGEST,block_bytes=block,network_workers=12,budget_wall_seconds=480,GPU_count=0,prior_download_seconds=573.6066090767272,completed_chunks={},failures=[])
    def save():
        meta['wall_seconds']=time.monotonic()-start;p=DEST/'download_ranges.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(meta,indent=2)+'\n');tmp.replace(p)
    save()
    # Retain previous artifacts. Any reused prefix remains untrusted until whole-file SHA passes.
    previous=DEST/'FGAesQ.pt.partial';reuse=min(previous.stat().st_size//block,4) if previous.exists() else 0
    if reuse:
        with previous.open('rb') as f:
            for i in range(reuse):
                p=chunks/f'{i:04d}.chunk';p.write_bytes(f.read(block));meta['completed_chunks'][str(i)]=dict(bytes=block,sha256=sha(p),reused_unverified_prefix=True)
    save()
    def fetch(i):
        lo=i*block;hi=min(SIZE,(i+1)*block)-1;expected=hi-lo+1;p=chunks/f'{i:04d}.chunk';header=chunks/f'{i:04d}.headers';errors=[]
        for attempt in range(3):
            left=deadline-time.monotonic()
            if left<3:break
            cap=min(45,int(left)-1);u=URL+f'&cdfsl_range={lo}_{hi}&attempt={attempt}'
            tick=time.monotonic()
            try:
                r=subprocess.run(['curl','-fsSL','--connect-timeout','10','--max-time',str(cap),'--range',f'{lo}-{hi}','--max-filesize',str(expected),'-D',str(header),'-w','%{http_code}',u,'-o',str(p)],capture_output=True,text=True,timeout=cap+1)
                text=header.read_text(errors='replace') if header.exists() else '';ranges=re.findall(r'(?im)^content-range:\s*([^\r\n]+)',text)
                if r.returncode==0 and r.stdout.strip()=='206' and ranges and ranges[-1]==f'bytes {lo}-{hi}/{SIZE}' and p.stat().st_size==expected:
                    return i,dict(bytes=expected,sha256=sha(p),attempt=attempt,seconds=time.monotonic()-tick,content_range=ranges[-1],reused_unverified_prefix=False)
                errors.append(dict(attempt=attempt,exit_code=r.returncode,http_status=r.stdout.strip(),seconds=time.monotonic()-tick))
            except subprocess.TimeoutExpired:errors.append(dict(attempt=attempt,timeout=True,seconds=time.monotonic()-tick))
        return i,dict(failed=True,errors=errors)
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures=[pool.submit(fetch,i) for i in range(reuse,n)]
        for future in as_completed(futures):
            i,record=future.result()
            if record.get('failed'):meta['failures'].append(dict(chunk=i,**record))
            else:meta['completed_chunks'][str(i)]=record
            save()
    if len(meta['completed_chunks'])==n:
        out=DEST/'FGAesQ.pt.assembled'
        with out.open('wb') as f:
            for i in range(n):
                part=chunks/f'{i:04d}.chunk';assert sha(part)==meta['completed_chunks'][str(i)]['sha256'];f.write(part.read_bytes())
        digest=sha(out);meta.update(actual_sha256=digest,actual_bytes=out.stat().st_size)
        if digest==DIGEST and out.stat().st_size==SIZE:out.rename(DEST/'FGAesQ.pt');meta['status']='verified'
        else:meta['status']='failed_full_hash'
    else:meta['status']='incomplete'
    save();assert meta['wall_seconds']<=480
    print(json.dumps(dict(status=meta['status'],chunks=len(meta['completed_chunks']),required=n,wall_seconds=meta['wall_seconds'],sha256=meta.get('actual_sha256'))),flush=True)

if __name__=='__main__':main()
