import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from predictive_units import split_ids, validation_choice, vote_scores, fold_predict
from unittest.mock import patch


class PredictiveTests(unittest.TestCase):
    def test_outer_image_excluded_from_discovery_and_selection(self):
        for f in range(5):
            d,v,h=split_ids(f)
            self.assertEqual(len(d),15)
            self.assertFalse(set(d.tolist())&set(v.tolist()))
            self.assertFalse(set(h.tolist())&(set(d.tolist())|set(v.tolist())))
            self.assertEqual(set(d.tolist())|set(v.tolist())|set(h.tolist()),set(range(25)))

    def test_validation_chooses_transferable_not_first_unit(self):
        prototypes=torch.zeros(5,2,2);prototypes[0,:,0]=1;prototypes[1,:,1]=1
        features=torch.zeros(5,2,2)
        features[0,0]=torch.tensor([0.,1.]);features[1,0]=torch.tensor([1.,0.])
        features[0,1]=torch.tensor([1.,0.]);features[1,1]=torch.tensor([0.,1.])
        selected,score=validation_choice([(0,10.),(1,1.)],features,torch.ones(5,2,dtype=torch.bool),prototypes,0,1)
        self.assertEqual(selected,1);self.assertEqual(score['validation_pair_correct_fraction'],1.)
        selected,_=validation_choice([(0,10.),(1,1.)],features,torch.zeros(5,2,dtype=torch.bool),prototypes,0,1)
        self.assertIsNone(selected)

    def test_global_pair_votes_recover_global_classifier(self):
        scores=torch.tensor([[.2,.5,.3,.1,.4],[.5,.5,.1,.2,.3]])
        margins={(a,b):scores[:,a]-scores[:,b] for a in range(5) for b in range(a+1,5)}
        _,pred=vote_scores(margins,scores)
        torch.testing.assert_close(pred,scores.argmax(-1))

    def test_outer_and_query_changes_cannot_change_selected_units(self):
        tokens=torch.zeros(25,16,16)
        tokens[:,:8,0]=1;tokens[:,8:,1]=1
        for i in range(25): tokens[i,:,2+i//5]=.1
        features=torch.eye(5).repeat_interleave(5,0)
        centers=torch.cat([torch.eye(16)[:2],-torch.eye(16)[:10]])
        query=tokens[::5].clone();qfeatures=torch.eye(5)
        with patch('predictive_units.fit_dictionary',return_value=centers):
            before=fold_predict(tokens,features,query,qfeatures,0,0)
            altered=tokens.clone();altered[torch.arange(5)*5]=torch.randn(5,16,16)
            after=fold_predict(altered,features,torch.randn_like(query),qfeatures,0,0)
        self.assertTrue(any(x['selected_unit'] is not None for x in before['choices']))
        self.assertEqual([(x['selected_unit'],x['top_candidates'],x['validation']) for x in before['choices']],
                         [(x['selected_unit'],x['top_candidates'],x['validation']) for x in after['choices']])


if __name__=='__main__':unittest.main()
