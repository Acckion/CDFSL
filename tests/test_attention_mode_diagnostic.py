"""Meaningful parity/isolation checks against the actual imported attention routine."""
from types import SimpleNamespace
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import compare_adaptation
from attention_mode_diagnostic import attention, row_scales, intervention
from loralib.layers import PlainMultiheadAttentionLoRA


def test_imported_attention_parity_and_inductive_randomness():
    torch.manual_seed(14);torch.set_num_threads(2)
    module = PlainMultiheadAttentionLoRA(torch.nn.MultiheadAttention(16, 2), r=0)
    module.eval()  # Imported MHA.train does not return self.
    q,k,v = [torch.randn(2,2,197,8) for _ in range(3)]
    x = torch.randn(197,2,16)
    params = SimpleNamespace(visual_attn_drop_rate=0., aux_container={'visual_block_id':0,'x_beforeattn':x})
    for mode in ('native','high'):
        # Toggle the MHA flag directly; child modules stay in eval.
        module.training = mode == 'high'
        expected = module.scaled_dot_product_attention(q,k,v,params=params)
        module.training = False
        actual = attention(q,k,v,row_scales(x,mode,['a','b'])[0])[0]
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    whole = row_scales(x,'random',['a','b'])[0]
    single = row_scales(x[:,1:],'random',['b'])[0]
    torch.testing.assert_close(whole[:,1:],single,atol=0,rtol=0)
    for mode in ('high','low','random'):
        scales,_=row_scales(x,mode,['a','b'])
        assert torch.equal((scales==.5).sum(0),torch.tensor([39,39]))
    original = module.scaled_dot_product_attention
    try:
        with intervention(module,'high',['a','b'],[]):
            assert all(not c.training for c in module.modules())
            raise ValueError('test restoration')
    except ValueError:
        pass
    assert module.scaled_dot_product_attention == original
    torch.testing.assert_close(module.scaled_dot_product_attention(q,k,v,params=params),attention(q,k,v,row_scales(x,'native',['a','b'])[0])[0],atol=0,rtol=0)


if __name__=='__main__':
    test_imported_attention_parity_and_inductive_randomness()
    print('imported parity, exact selection counts, per-image random invariance, exception cleanup: passed')
