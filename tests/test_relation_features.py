import sys
import unittest
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from relation_features import descriptors, edges, fit_support_pca, project, prototype_scores


class RelationDiagnosticTests(unittest.TestCase):
    def test_spatial_shuffle_preserves_attribute_and_covariance(self):
        torch.manual_seed(9)
        z = torch.randn(5, 196, 32)
        perm = torch.randperm(196)
        a = descriptors(z, edges(196), 20)
        b = descriptors(z[:, perm], edges(196), 20)
        for name in ['B1_attribute', 'B2_covariance']:
            torch.testing.assert_close(a[name], b[name], atol=2e-6, rtol=2e-6)
        self.assertGreater(float((a['B3_organization']-b['B3_organization']).abs().max()), .01)

    def test_organization_detects_content_identical_layouts(self):
        stripe = torch.tensor([(-1. if i%14<7 else 1.) for i in range(196)])
        z = torch.stack([stripe, stripe.square()], -1)[None]
        gen = torch.Generator().manual_seed(21)
        scattered = z[:, torch.randperm(196, generator=gen)]
        a, b = [descriptors(x, edges(196), 30) for x in [z, scattered]]
        torch.testing.assert_close(a['B1_attribute'], b['B1_attribute'])
        torch.testing.assert_close(a['B2_covariance'], b['B2_covariance'])
        self.assertFalse(torch.allclose(a['B3_organization'], b['B3_organization']))

    def test_pca_support_standardization(self):
        torch.manual_seed(3)
        x = torch.randn(5,196,40)
        z = project(x, fit_support_pca(x))
        torch.testing.assert_close(z.flatten(0,1).mean(0), torch.zeros(32), atol=1e-6, rtol=0)
        torch.testing.assert_close(z.flatten(0,1).std(0, unbiased=False), torch.ones(32), atol=1e-6, rtol=1e-6)

    def test_prototypes_order_invariance_and_degenerate_finite(self):
        torch.manual_seed(8)
        support, query = torch.randn(10,64), torch.randn(6,64)
        labels = torch.arange(5).repeat_interleave(2)
        order = torch.randperm(10)
        torch.testing.assert_close(prototype_scores(support, query, labels), prototype_scores(support[order],query,labels[order]))
        result = descriptors(torch.zeros(5,196,32), edges(196), 10)
        self.assertTrue(all(torch.isfinite(v).all() for v in result.values()))


if __name__=='__main__': unittest.main()
