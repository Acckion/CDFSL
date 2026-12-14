"""Atomic continuation state for a fixed source fit, never for checkpoint selection.

The caller reconstructs the same frozen model and data schedule from pinned inputs.
Only trainable parameters are stored; this does not support mutable model buffers.
"""
import copy
import os
from pathlib import Path
import random

import numpy as np
import torch


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu(item) for item in value)
    return copy.deepcopy(value)


def _groups(named, optimizer):
    names = {id(parameter): name for name, parameter in named.items()}
    result = [[names[id(p)] for p in group['params']]
              for group in optimizer.param_groups]
    flattened = [name for group in result for name in group]
    assert len(flattened) == len(set(flattened)) == len(named)
    assert set(flattened) == set(named)
    return result


def _rng():
    state = np.random.get_state()
    return {
        'python': random.getstate(),
        'numpy': [state[0], state[1].tolist(), int(state[2]),
                  int(state[3]), float(state[4])],
        'torch_CPU': torch.get_rng_state().clone(),
        'torch_CUDA': ([s.cpu().clone() for s in torch.cuda.get_rng_state_all()]
                       if torch.cuda.is_initialized() else None),
    }


def _restore_rng(state):
    random.setstate(state['python'])
    ns = state['numpy']
    np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32),
                         ns[2], ns[3], ns[4]))
    torch.set_rng_state(state['torch_CPU'])
    if state['torch_CUDA'] is not None:
        assert torch.cuda.is_initialized(), 'Initialize the authorized device first'
        assert len(state['torch_CUDA']) == torch.cuda.device_count()
        torch.cuda.set_rng_state_all(state['torch_CUDA'])


def save(path, named, optimizer, next_step, histories, binding):
    """Save immediately after a complete optimizer update and batch cleanup."""
    assert isinstance(next_step, int) and next_step >= 0
    assert all(len(values) == next_step for values in histories.values())
    assert named and all(p.requires_grad for p in named.values())
    payload = {
        'version': 1, 'binding': copy.deepcopy(binding),
        'next_step': next_step, 'histories': copy.deepcopy(histories),
        'named_groups': _groups(named, optimizer),
        'parameters': {name: _cpu(p) for name, p in named.items()},
        'optimizer': _cpu(optimizer.state_dict()), 'rng': _rng(),
    }
    path = Path(path)
    temporary = path.with_name(path.name + '.writing')
    # A prior interrupted write cannot replace the last complete checkpoint.
    with temporary.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def restore(path, named, optimizer, binding):
    """Restore RNG last, after rebuilding the model, optimizer and data objects."""
    payload = torch.load(path, map_location='cpu', weights_only=True)
    assert payload['version'] == 1
    assert payload['binding'] == binding, 'Frozen scientific inputs changed'
    assert payload['named_groups'] == _groups(named, optimizer)
    assert set(payload['parameters']) == set(named)
    step = payload['next_step']
    assert isinstance(step, int) and step >= 0
    assert all(len(values) == step for values in payload['histories'].values())
    for name, parameter in named.items():
        saved = payload['parameters'][name]
        assert saved.shape == parameter.shape and saved.dtype == parameter.dtype
        assert bool(torch.isfinite(saved).all())
    for state in payload['optimizer']['state'].values():
        if 'step' in state:
            assert int(state['step']) == step
    if payload['rng']['torch_CUDA'] is not None:
        assert torch.cuda.is_initialized()
        assert len(payload['rng']['torch_CUDA']) == torch.cuda.device_count()
    with torch.no_grad():
        for name, parameter in named.items():
            parameter.copy_(payload['parameters'][name])
    optimizer.load_state_dict(payload['optimizer'])
    _restore_rng(payload['rng'])
    return step, copy.deepcopy(payload['histories'])
