"""Removable TIR hooks and fixed support-only frozen-token probes."""
import hashlib
import numpy as np
import torch
import torch.nn.functional as F

TRAIN = np.array([i for i in range(25) if i % 5 != 0])
AUDIT = np.arange(0, 25, 5)
SUPPORT_LABELS = np.repeat(np.arange(5), 5)
ALL_LABELS = np.r_[SUPPORT_LABELS, np.repeat(np.arange(5), 15)]


def selector(x, text, ln_post, projection, ratio=.3, strength=.5):
    """Match the official TIR arithmetic, including its epsilon normalization."""
    v = (ln_post(x.permute(1, 0, 2)) @ projection)[:, 1:]
    t = text.to(x.dtype)
    sim = t.div(t.norm(dim=-1, keepdim=True)+1e-8).unsqueeze(0) @ \
          v.div(v.norm(dim=-1, keepdim=True)+1e-8).transpose(1, 2)
    binary = torch.zeros_like(sim)
    binary.scatter_(2, torch.topk(sim, int(v.shape[1]*ratio), dim=-1).indices, 1)
    total = binary.sum(1)
    weights = torch.where(total == 0, torch.ones_like(total), 1-strength*(total-3))
    return weights, total, binary.argmax(1), sim, binary


def apply_weights(x, weights):
    # Official autocast sum produces float32 weights, promoting the residual
    # tokens to float32. Preserve that promotion instead of recasting to half.
    patches = x[1:].permute(1, 0, 2).float()*weights.float().unsqueeze(-1)
    return torch.cat([x[:1], patches.permute(1, 0, 2)], dim=0)


class TIRController:
    """Use hooks, without adding parameters or changing imported model source."""
    def __init__(self, model, mode="full", capture=False):
        self.model, self.mode, self.capture = model, mode, capture
        self.enabled, self.suspended = True, False
        self.parts, self.sums, self.owners, self.base_weights = [], [], [], []
        self.similarities, self.binary = [], []
        self.text, self.selector_text = None, None
        self.handles = [model.image_encoder.transformer.resblocks[i].register_forward_pre_hook(self.hook(i))
                        for i in [8, 10]]

    def hook(self, number):
        def callback(_module, args):
            if not self.enabled or self.suspended:
                return None
            x, _visual, params = args
            assert _visual and params.aux_container["visual_block_id"] == number
            text = params.aux_container["txt_block_feats"][10]
            weights, total, owner, sim, binary = selector(x, text, self.model.image_encoder.ln_post,
                                                          self.model.image_encoder.proj)
            if self.mode == "no_amplify":
                weights = torch.where(total == 1, torch.ones_like(weights), weights)
            elif self.mode == "half_strength":
                weights = torch.where(total == 1, torch.full_like(weights, 1.5), weights)
            else:
                assert self.mode == "full"
            if self.capture and number == 10:
                self.parts.append(x.detach().cpu())
                self.sums.append(total.detach().cpu())
                self.owners.append(owner.detach().cpu())
                self.base_weights.append(weights.detach().cpu())
                self.similarities.append(sim.detach().cpu())
                self.binary.append(binary.detach().cpu())
                self.text = params.aux_container["txt_feat"].detach().cpu()
                self.selector_text = text.detach().cpu()
            return (apply_weights(x, weights), *args[1:])
        return callback

    def captured(self):
        return {"prefix": torch.cat(self.parts, dim=1).numpy(),
                "sum": torch.cat(self.sums).numpy(), "owner": torch.cat(self.owners).numpy(),
                "weights_full": torch.cat(self.base_weights).numpy(), "text": self.text.numpy(),
                "selector_text": self.selector_text.numpy(), "class_sim": torch.cat(self.similarities).numpy(),
                "binary": torch.cat(self.binary).numpy()}

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


@torch.no_grad()
def suffix_scores(model, params, prefix, weights, text, batch_size=10):
    """No controller hooks may be active on this direct suffix execution."""
    model.eval()
    output = []
    # CustomCLIP ends autocast before normalization and classification. Keeping
    # these operations inside it promotes norm to float32 and changes scores.
    t = torch.as_tensor(text, device="cuda")
    t = t/t.norm(dim=-1, keepdim=True)
    for start in range(0, prefix.shape[1], batch_size):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            x = torch.as_tensor(prefix[:, start:start+batch_size], device="cuda")
            w = torch.as_tensor(weights[start:start+batch_size], device="cuda")
            x = apply_weights(x, w)
            params.aux_container = {}
            for index in [10, 11]:
                params.aux_container["visual_block_id"] = index
                x = model.image_encoder.transformer.resblocks[index](x, True, params)
            z = model.image_encoder.ln_post(x.permute(1, 0, 2)[:, 0]) @ model.image_encoder.proj
        z = z/z.norm(dim=-1, keepdim=True)
        output.append((4*z@t.t()).float().cpu().numpy())
    params.aux_container = {}
    return np.concatenate(output)


@torch.no_grad()
def replication_scores(prefix, owner):
    """No held/query labels accepted; support class order is fixed by manifest."""
    z = torch.as_tensor(prefix[1:].transpose(1, 0, 2).copy(), device="cuda").float()
    z = F.normalize(z, dim=-1)
    bank = z[torch.as_tensor(TRAIN, device="cuda")]
    by_class = torch.as_tensor(SUPPORT_LABELS[TRAIN], device="cuda")
    result = []
    for i in range(len(z)):
        sim = torch.einsum("pd,nqd->npq", z[i], bank).max(-1).values
        valid = torch.ones(len(TRAIN), device="cuda", dtype=torch.bool)
        valid[torch.as_tensor(TRAIN == i, device="cuda")] = False
        owners = torch.as_tensor(owner[i], device="cuda").long()
        own = (by_class[:, None] == owners[None, :]) & valid[:, None]
        other = (by_class[:, None] != owners[None, :]) & valid[:, None]
        values = (sim*own).sum(0)/own.sum(0) - (sim*other).sum(0)/other.sum(0)
        result.append(values.cpu().numpy())
    return np.stack(result)


def probe_weights(total, owner, replication, norms, image_keys, random_seeds):
    """Construct label-free selections. Exact additive mass is matched in float64."""
    total, norms = np.asarray(total), np.asarray(norms, np.float64)
    full = np.where(total == 0, 1, 1-.5*(total-3)).astype(np.float64)
    base = np.where(total == 1, 1., full)
    weights = {k: base.copy() for k in ["no_amplify", "high_half", "low_half", "uniform"]}
    weights["full"] = full
    for seed in random_seeds:
        weights[f"random_{seed}"] = base.copy()
    selected = np.zeros_like(total, dtype=bool)
    low = selected.copy()
    strata = np.full(total.shape, -1, dtype=np.int16)
    random_masks = np.zeros((len(random_seeds), *total.shape), dtype=bool)
    target_mass, count = [], []
    for i in range(len(total)):
        ids = np.flatnonzero(total[i] == 1)
        k = len(ids)//2
        count.append(k)
        order = ids[np.lexsort((ids, -replication[i, ids]))]
        high_ids = order[:k]
        low_ids = ids[np.lexsort((ids, replication[i, ids]))][:k]
        selected[i, high_ids] = True
        low[i, low_ids] = True
        weights["high_half"][i, high_ids] += 1
        weights["low_half"][i, low_ids] += 1
        target = norms[i, high_ids].sum()
        target_mass.append(target)
        if k == 0:
            continue
        weights["uniform"][i, ids] += target/norms[i, ids].sum()
        for c in range(5):
            group = ids[owner[i, ids] == c]
            group = group[np.lexsort((group, norms[i, group]))]
            for tier, members in enumerate(np.array_split(group, 3)):
                strata[i, members] = c*3+tier
        for si, seed in enumerate(random_seeds):
            h = hashlib.sha256(f"{seed}:{image_keys[i]}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
            picked = []
            for stratum in np.unique(strata[i, ids]):
                group = np.flatnonzero(strata[i] == stratum)
                number = int(selected[i, group].sum())
                if number:
                    picked.extend(rng.choice(group, number, replace=False).tolist())
            assert len(picked) == k
            random_masks[si, i, picked] = True
            weights[f"random_{seed}"][i, picked] += target/norms[i, picked].sum()
    for key, w in weights.items():
        assert np.isfinite(w).all()
        np.testing.assert_array_equal(w[total != 1], full[total != 1])
        if key in ["uniform", *[f"random_{s}" for s in random_seeds]]:
            np.testing.assert_allclose(((w-base)*norms).sum(1), target_mass, atol=1e-8, rtol=1e-10)
    return weights, {"high_mask": selected, "low_mask": low, "random_masks": random_masks,
                     "strata": strata, "target_mass": np.asarray(target_mass),
                     "retained_count": np.asarray(count)}


def metrics(scores, labels):
    x = np.asarray(scores, np.float64)
    y = np.asarray(labels, int)
    maximum = x.max(1)
    nll = np.log(np.exp(x-maximum[:, None]).sum(1))+maximum-x[np.arange(len(y)), y]
    wrong = x.copy()
    wrong[np.arange(len(y)), y] = -np.inf
    return {"accuracy_pct": float(100*np.mean(x.argmax(1) == y)), "nll": float(nll.mean()),
            "mean_margin": float(np.mean(x[np.arange(len(y)), y]-wrong.max(1)))}
