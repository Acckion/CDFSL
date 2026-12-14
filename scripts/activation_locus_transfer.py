"""Zero-valued bottleneck VJPs at two fixed visual intervention loci."""
import numpy as np
import torch
import torch.nn.functional as F
from relation_interaction_vjp_exact import parameter_hash


class Locus:
    def __init__(self, model, params, kind):
        assert kind in ['post_MLP', 'post_block']
        self.model, self.params, self.kind = model, params, kind
        self.up, self.down, self.handles = [], [], []
        self.capture, self.captured = False, {}
        for i, block in enumerate(model.image_encoder.transformer.resblocks):
            r = np.random.default_rng(83880+i).standard_normal((16, 768))/np.sqrt(768)
            self.down.append(torch.tensor(r.astype(np.float32), device='cuda'))
            self.up.append(torch.zeros((768, 16), device='cuda', dtype=torch.float32, requires_grad=True))
            module = block if kind == 'post_block' else block.mlp
            self.handles.append(module.register_forward_hook(self.hook(i)))

    def hook(self, i):
        def apply(module, args, out):
            assert torch.is_tensor(out) and out.ndim == 3 and out.shape[0] == 197 and out.shape[-1] == 768
            h = F.linear(out, self.down[i])
            z = F.linear(h, self.up[i]).to(out.dtype)
            if self.capture:
                self.captured[i] = dict(latent=h.detach().cpu().numpy().copy())
                def record(g):
                    self.captured[i]['cotangent'] = g.detach().cpu().numpy().copy()
                z.register_hook(record)
            return out+z
        return apply

    def forward(self, x):
        self.params.aux_container = {}
        with torch.amp.autocast('cuda', dtype=torch.float16):
            return self.model.image_encoder(x, self.params)

    def close(self):
        for h in self.handles: h.remove()
        self.params.aux_container = {}


def probe(model, params, x, inputs, smoke):
    model.eval(); model.requires_grad_(False)
    assert all(not m.training for m in model.modules())
    before = parameter_hash(model)
    arrays, info = {}, {}
    scale = 1024.
    for kind in ['post_MLP', 'post_block']:
        controller = Locus(model, params, kind)
        try:
            groups = {}
            for group in ['support', 'query']:
                gradient = inputs[group+'_raw_gradient']
                cast = (gradient*scale).astype(np.float16).astype(np.float64)/scale
                relative = float(np.linalg.norm(cast-gradient)/np.linalg.norm(gradient))
                assert relative <= .002
                if group == 'support':
                    batches = [(start, 5, inputs['support_raw'][start:start+5], gradient[start:start+5]) for start in range(0, 25, 5)]
                else:
                    allg = np.r_[np.zeros((25, 512)), gradient]
                    batches = [(start, 10, inputs['query_raw'][start:start+10], allg[start:start+10]) for start in range(20, 100, 10)]
                vectors, forwards = [], []
                for start, count, reference, grad in batches:
                    controller.capture = smoke and group == 'support' and start == 0
                    r = controller.forward(x[start:start+count])
                    raw = r.detach().float().cpu().numpy().copy()
                    np.testing.assert_array_equal(raw, reference)
                    grads = torch.autograd.grad(r, controller.up, grad_outputs=torch.tensor(grad*scale, device='cuda', dtype=r.dtype))
                    vector = np.concatenate([g.detach().cpu().numpy().reshape(-1) for g in grads])/scale
                    assert np.isfinite(vector).all()
                    vectors.append(vector); forwards.append(raw)
                    if controller.capture:
                        for i in range(12):
                            arrays[kind+'__smoke_latent_'+str(i)] = controller.captured[i]['latent']
                            arrays[kind+'__smoke_cotangent_'+str(i)] = controller.captured[i]['cotangent']
                        arrays[kind+'__smoke_gradient'] = vector.copy()
                    del r, grads
                    params.aux_container = {}
                batch = np.stack(vectors)
                arrays[kind+'__'+group+'_batches'] = batch
                arrays[kind+'__'+group+'_gradient'] = batch.astype(np.float64).sum(0)
                arrays[kind+'__'+group+'_raw'] = np.concatenate(forwards)
                groups[group+'_cotangent_cast_error'] = relative
            controller.capture = False
            with torch.no_grad():
                repeated = controller.forward(x[:5]).float().cpu().numpy().copy()
            np.testing.assert_array_equal(repeated, inputs['support_raw'][:5])
            if smoke:
                r = controller.forward(x[:5]); z = r.double(); t = torch.tensor(inputs['text'], dtype=torch.float64, device='cuda')
                logits = 4*(z/z.norm(dim=1, keepdim=True)) @ t.T
                loss = F.cross_entropy(logits, torch.zeros(5, dtype=torch.long, device='cuda'))/5
                direct = torch.autograd.grad(loss*scale, controller.up)
                dv = np.concatenate([g.detach().cpu().numpy().reshape(-1) for g in direct])/scale
                chain = arrays[kind+'__support_batches'][0]
                error = float(np.linalg.norm(dv.astype(np.float64)-chain)/np.linalg.norm(chain.astype(np.float64)))
                assert error <= .0002
                groups['direct_chain_relative_error'] = error
                arrays[kind+'__smoke_direct'] = dv
                del r, z, loss, direct
            assert all(torch.count_nonzero(u).item() == 0 and u.grad is None for u in controller.up)
            assert len(controller.up) == 12 and sum(u.numel() for u in controller.up) == 147456
            info[kind] = dict(**groups, zero_adapter_native_forward_exact=True, repeated_forward_exact=True,
                              up_parameters=147456, up_values_unchanged=True, no_assigned_up_gradients=True)
        finally:
            controller.close()
    after = parameter_hash(model)
    assert before == after and all(p.grad is None for p in model.parameters())
    return arrays, dict(placements=info, parameter_hash_before=before, parameter_hash_after=after,
                        parameters_unchanged=True, no_assigned_model_gradients=True,
                        new_training_steps=0, query_labels_passed_to_encoder=False,
                        reused_query_cotangents_for_diagnostic_only=True)


def metric(s, q):
    s, q = np.asarray(s, np.float64), np.asarray(q, np.float64)
    ss, qq, sq = float(s@s), float(q@q), float(s@q)
    assert ss > 1e-24 and qq > 1e-24
    return dict(gamma=sq/ss, cosine=sq/np.sqrt(ss*qq), support_gradient_norm=np.sqrt(ss),
                query_gradient_norm=np.sqrt(qq), dot_product=sq)


def aggregate(tasks, rows, datasets):
    import itertools
    names = ['post_block', 'post_MLP', 'native_QKV']
    def stat(values):
        a = np.array([[values[t['task_id']] for t in tasks if t['dataset'] == d] for d in datasets])
        assert a.shape == (4, 2)
        indices = np.array(list(itertools.product([0, 1], repeat=8))).reshape(256, 4, 2)
        draws = a[np.arange(4)[None, :, None], indices].mean((1, 2))
        return dict(mean=float(a.mean()), CI95=np.quantile(draws, [.025, .975], method='linear').tolist(),
                    by_dataset={d: float(a[i].mean()) for i, d in enumerate(datasets)})
    metrics = {name: stat({r['task_id']: r['metrics'][name]['gamma'] for r in rows}) for name in names}
    delta = {name: stat({r['task_id']: r['metrics']['post_block']['gamma']-r['metrics'][name]['gamma'] for r in rows})
             for name in ['post_MLP', 'native_QKV']}
    gates = dict(primary_mean_gamma_at_least_point05=metrics['post_block']['mean'] >= .05-1e-12)
    for name, d in delta.items():
        gates[name+'_point'] = d['mean'] >= .05-1e-12
        gates[name+'_CI'] = d['CI95'][0] > 1e-12
        gates[name+'_three_domains'] = sum(v > 1e-12 for v in d['by_dataset'].values()) >= 3
        gates[name+'_worst_domain'] = min(d['by_dataset'].values()) >= -.05-1e-12
    return dict(gamma=metrics, differences=delta, gates=gates, locus_transfer_prerequisite_passed=all(gates.values()),
                episodes=rows, accuracy_gain_measured=False)
