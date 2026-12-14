"""Test optimizer-state semantics; skipping a gradient must also skip AdamW decay."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from adaptation_order import paused,image_parameter


def test_matched_schedules_and_none_semantics():
    patterns={c:[paused(c,i) for i in range(100)] for c in ('prefix','tail','spread')}
    assert all(sum(mask)==20 for mask in patterns.values())
    assert patterns['prefix'][:20]==[True]*20 and patterns['tail'][-20:]==[True]*20
    assert [i for i,v in enumerate(patterns['spread']) if v]==list(range(4,100,5))
    p=torch.nn.Parameter(torch.tensor([1.,-1.]));q=torch.nn.Parameter(p.detach().clone());opt=torch.optim.AdamW([p,q],lr=.1,weight_decay=.2)
    p.grad=torch.ones_like(p);q.grad=None;before=q.detach().clone();opt.step()
    assert torch.equal(q,before) and q not in opt.state and int(opt.state[p]['step'])==1
    assert image_parameter('image_encoder.transformer.resblocks.1.attn.q_proj.w_lora_A')
    assert not image_parameter('text_encoder.transformer.resblocks.1.attn.q_proj.w_lora_A')


if __name__=='__main__':
    test_matched_schedules_and_none_semantics();print('matched80/100counts, exactpausepositions, optimizer None skips moments+decay, encoder isolation: passed')
