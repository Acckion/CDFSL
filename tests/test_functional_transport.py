import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from functional_transport import delivered_delta,complete_block


class DeliveredControls(unittest.TestCase):
    def test_mass_is_matched_after_summation_not_token_count(self):
        c=torch.tensor([[[1.,0.],[0.,2.],[-1.,1.]]])
        reference=torch.tensor([[3.,4.]])
        for mask in [torch.tensor([[1,0,0]]),torch.tensor([[1,1,1]])]:
            d,target,valid=delivered_delta(c,mask,reference,.05)
            torch.testing.assert_close(d.norm(dim=-1),target)
            self.assertTrue(bool(valid.all()))

    def test_cancelled_direction_keeps_example_and_zero_update(self):
        c=torch.tensor([[[1.,0.],[-1.,0.]]])
        d,target,valid=delivered_delta(c,torch.ones(1,2),torch.tensor([[1.,1.]]),.05)
        self.assertEqual(tuple(d.shape),(1,2))
        self.assertFalse(bool(valid.any()))
        self.assertTrue(bool(torch.isfinite(d).all()))
        self.assertEqual(float(d.abs().sum()),0.)

    def test_factorial_residual_and_attention_inputs_are_independent(self):
        block=SimpleNamespace(ln_2=torch.nn.Identity(),mlp=lambda z:2*z)
        residual=torch.tensor([1.]);attention=torch.tensor([3.])
        torch.testing.assert_close(complete_block(block,residual,attention),torch.tensor([12.]))
        torch.testing.assert_close(complete_block(block,2*residual,attention),torch.tensor([15.]))
        torch.testing.assert_close(complete_block(block,residual,2*attention),torch.tensor([21.]))


if __name__=='__main__':unittest.main()
