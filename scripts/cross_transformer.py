"""CrossTransformers Eq. (1)-(3), independent of the imported CLIP baseline.

Query/key share one linear head. Support/query share a separate value head.
Softmax spans ALL support images and spatial positions WITHIN each class.
No cosine normalization, multihead splitting, CLS token, or text fusion.
Reference: google-research/meta-dataset CrossTransformerLearner.
"""
import math

import torch
from torch import nn


class CrossTransformer(nn.Module):
    def __init__(self, input_dim, key_dim=128, value_dim=128):
        super().__init__()
        self.key = nn.Linear(input_dim, key_dim)
        self.value = nn.Linear(input_dim, value_dim)

    def forward(self, support, query, support_labels):
        """S,M,D and Q,P,D -> negative distances Q,C and attention Q,C,P,Nc*M.

        Classes can have different numbers of support images. No query labels.
        Returning per-class attention avoids padding/masking artificial tokens.
        """
        if support.ndim != 3 or query.ndim != 3 or support.shape[-1] != query.shape[-1]:
            raise ValueError('Expected support/query spatial feature tensors S,M,D / Q,P,D')
        if support_labels.ndim != 1 or len(support_labels) != len(support):
            raise ValueError('One support label per support image required')
        classes = torch.unique(support_labels, sorted=True)
        if not len(classes) or not support.shape[1] or not query.shape[1]:
            raise ValueError('Empty support class or spatial grid')
        sk, qk = self.key(support), self.key(query)
        sv, qv = self.value(support), self.value(query)
        distances, uniform_distances, hard_distances = [], [], []
        attention, prototypes = [], []
        for label in classes:
            chosen = support_labels == label
            keys = sk[chosen].flatten(0, 1)
            values = sv[chosen].flatten(0, 1)
            weights = (qk @ keys.T / math.sqrt(keys.shape[-1])).softmax(-1)
            aligned = weights @ values
            # SUM value channels, MEAN query spatial positions, as Eq. (3).
            distances.append((aligned - qv).square().sum(-1).mean(-1))
            uniform_distances.append((values.mean(0) - qv).square().sum(-1).mean(-1))
            hard = values[weights.argmax(-1)]
            hard_distances.append((hard - qv).square().sum(-1).mean(-1))
            attention.append(weights)
            prototypes.append(aligned)
        return {'scores': -torch.stack(distances, dim=1),
                'uniform_scores': -torch.stack(uniform_distances, dim=1),
                'hard_scores': -torch.stack(hard_distances, dim=1),
                'classes': classes, 'attention': attention,
                'prototypes': torch.stack(prototypes, dim=1)}

    @classmethod
    def from_clip_block(cls, block):
        """Copy pretrained CLIP Q as SHARED query/key, and V as shared value.

        This is an explicit initialization port, not a source-trained CTX head.
        Dimensions are CLIP width (768), not the paper's 128. Call model.eval()
        before copying so imported LoRA contributions have been merged.
        """
        attn = block.attn
        width = block.ln_1.normalized_shape[0]
        result = cls(width, width, width).to(block.ln_1.weight.device)
        with torch.no_grad():
            if hasattr(attn, 'q_proj'):
                for target, source in [(result.key, attn.q_proj), (result.value, attn.v_proj)]:
                    target.weight.copy_(source.weight.float())
                    target.bias.zero_() if source.bias is None else target.bias.copy_(source.bias.float())
            else:
                result.key.weight.copy_(attn.in_proj_weight[:width].float())
                result.value.weight.copy_(attn.in_proj_weight[2 * width:].float())
                for target, start in [(result.key, 0), (result.value, 2 * width)]:
                    target.bias.zero_() if attn.in_proj_bias is None else target.bias.copy_(attn.in_proj_bias[start:start + width].float())
        return result
