import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose_adapted_units import adapt_discovery, readouts, evaluate_folds
from predictive_units import split_ids, METHODS, vote_scores


class AdaptedTests(unittest.TestCase):
    def test_training_never_sees_validation_or_outer_images(self):
        support=torch.arange(25).float().reshape(25,1)
        for f in range(5):
            with patch('diagnose_adapted_units.base.train_support',return_value={}) as train:
                adapt_discovery(None,None,support,f,0,2)
            images,labels=train.call_args.args[2:4]
            d,v,h=split_ids(f)
            self.assertEqual(images[:,0].tolist(),d.float().tolist())
            torch.testing.assert_close(labels,d//5)
            altered=support.clone();altered[torch.cat([v,h])]=9999
            with patch('diagnose_adapted_units.base.train_support',return_value={}) as train2:
                adapt_discovery(None,None,altered,f,0,2)
            torch.testing.assert_close(train2.call_args.args[2],images)

    def test_global_pair_recovery_and_fixed_fusion(self):
        g=torch.Generator().manual_seed(42)
        native=torch.randn(10,5,generator=g)
        margins={(a,b):native[:,a]-native[:,b] for a in range(5) for b in range(a+1,5)}
        votes,pred=vote_scores(margins,native)
        fold={'methods':{n:{'all_votes':votes.clone(),'all_global_scores':native.clone()} for n in METHODS}}
        scores=readouts(fold,native)
        torch.testing.assert_close(scores['Global4'][2],pred)
        torch.testing.assert_close(scores['Fused_Global4'].argmax(-1),native.argmax(-1))
        result=evaluate_folds([{'readouts':scores}],1)
        self.assertEqual(result['Global4']['query_predictions'],pred[5:].tolist())

    def test_fusion_does_not_use_other_query_rows(self):
        from relation_features import standardize_scores
        a=torch.tensor([[1.,2.,3.,4.,5.],[0.,0.,0.,0.,0.]])
        before=standardize_scores(a)
        a[1]=torch.tensor([100.,-10.,50.,20.,0.])
        torch.testing.assert_close(before[0],standardize_scores(a)[0])
        self.assertTrue(torch.isfinite(before).all())


if __name__=='__main__': unittest.main()
