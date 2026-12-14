"""Process-local safetensors reader releasing file mappings after each tensor.

The model, tensor values, devices and quantizer remain unchanged. This adapter
implements only the PyTorch interface used by the pinned Transformers loader.
"""
from contextlib import contextmanager

from safetensors import safe_open as original_safe_open


class StreamingSlice:
    def __init__(self, reader, key):
        self.reader=reader;self.key=key

    def get_shape(self):
        with original_safe_open(self.reader.path,**self.reader.kwargs) as f:
            return f.get_slice(self.key).get_shape()

    def get_dtype(self):
        with original_safe_open(self.reader.path,**self.reader.kwargs) as f:
            return f.get_slice(self.key).get_dtype()

    def __getitem__(self, selection):
        with original_safe_open(self.reader.path,**self.reader.kwargs) as f:
            value=f.get_slice(self.key)[selection]
            # CPU views otherwise retain their underlying file mapping. CUDA
            # tensors already own device storage after the synchronous copy.
            return value.clone() if value.device.type=='cpu' else value


class StreamingOpen:
    def __init__(self, filename, framework, device='cpu'):
        assert framework=='pt'
        self.path=str(filename);self.kwargs=dict(framework=framework,device=device)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def metadata(self):
        with original_safe_open(self.path,**self.kwargs) as f:
            return f.metadata()

    def keys(self):
        with original_safe_open(self.path,**self.kwargs) as f:
            return f.keys()

    def get_slice(self,key):
        return StreamingSlice(self,key)

    def get_tensor(self,key):
        with original_safe_open(self.path,**self.kwargs) as f:
            value=f.get_tensor(key)
            return value.clone() if value.device.type=='cpu' else value


@contextmanager
def streamed_transformers_loader():
    import transformers.modeling_utils as module
    old=module.safe_open
    assert old is original_safe_open
    module.safe_open=StreamingOpen
    try:
        yield
    finally:
        module.safe_open=old
