"""Reconstruct support-only role profiles from frozen fold scores."""
import argparse
from pathlib import Path
import time

import numpy as np

from run_kd_readout_replication import read, write, sha


def main(run):
    begin=time.monotonic();profiles=read(run/'support_profiles.json')
    ids=np.arange(25);truth=ids//5;maximum=0.
    def direction(v):
        q=v-v.mean(1,keepdims=True);return q/np.linalg.norm(q,axis=1,keepdims=True)
    with np.load(run/'profiles_and_scores.npz',allow_pickle=False) as z:
        for tid in profiles:
            teacher=z[tid+'__teacher_logits'][ids%5,ids]
            base=z[tid+'__frozen_fold_logits'][ids%5,ids]
            a=base.argmax(1);b=(direction(base)+direction(teacher)).argmax(1)
            p=profiles[tid]['profiles']
            assert abs(float((teacher.argmax(1)==truth).mean())-p['teacher_accuracy'])<1e-12
            assert int(((a!=truth)&(b==truth)).sum())==p['rescues']
            assert int(((a==truth)&(b!=truth)).sum())==p['breaks']
            matrix=z[tid+'__role_logLR']
            for aa in range(5):
                for bb in range(5):
                    if aa==bb:continue
                    favor=teacher[:,bb]>teacher[:,aa]
                    nb=int((favor&(truth==bb)).sum());na=int((favor&(truth==aa)).sum())
                    maximum=max(maximum,abs(np.log((nb+.5)/(na+.5))-matrix[aa,bb]))
    assert maximum<1e-12
    write(run/'runnable_support_profile_audit.json',dict(status='passed',source_sha256=sha(Path(__file__)),
        tasks=80,held_support_assignments=2000,ordered_pair_profiles=1600,max_pair_logLR_error=maximum,
        CPU_wall_seconds=time.monotonic()-begin,GPU_seconds=0,new_fits=0))
    print('support_profile_replay_passed',run)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);main(Path(parser.parse_args().run))
