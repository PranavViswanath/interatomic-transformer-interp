"""Read a PyTorch checkpoint without running any code it contains. Everything that isn't a tensor or a plain container becomes an inert placeholder."""
import collections, io, pickle, zipfile
import torch

DTYPE = dict(FloatStorage=torch.float32, DoubleStorage=torch.float64, HalfStorage=torch.float16, BFloat16Storage=torch.bfloat16, LongStorage=torch.int64, IntStorage=torch.int32, ByteStorage=torch.uint8, BoolStorage=torch.bool)
Array = collections.namedtuple('Array', 'key dtype offset shape stride')            # where a tensor sits inside the zip


class Placeholder:
    def __init__(self, *a, **k): pass
    def __setstate__(self, state): pass
    def __call__(self, *a, **k): return Placeholder()


def read(path, tensors=True):
    """the checkpoint's contents, with real tensors or, if tensors=False, with their positions in the file"""
    with zipfile.ZipFile(path) as z:
        root = next(n for n in z.namelist() if n.endswith('data.pkl'))[:-len('data.pkl')]

        def build(where, offset, shape, stride, *_):
            key, dtype = where
            if not tensors: return Array(key, dtype, offset, tuple(shape), tuple(stride))
            raw = bytearray(z.read(f'{root}data/{key}'))
            return torch.as_strided(torch.frombuffer(raw, dtype=dtype), tuple(shape), tuple(stride), offset).clone() if raw else torch.empty(tuple(shape), dtype=dtype)

        class Reader(pickle.Unpickler):
            def find_class(self, module, name):
                if (module, name) == ('collections', 'OrderedDict'): return collections.OrderedDict
                if (module, name) == ('torch._utils', '_rebuild_tensor_v2'): return build
                if (module, name) == ('torch._utils', '_rebuild_parameter'): return lambda data, *_: data
                return DTYPE[name] if module == 'torch' and name in DTYPE else type(name, (Placeholder,), {})

            def persistent_load(self, pid): return pid[2], pid[1] if isinstance(pid[1], torch.dtype) else torch.uint8

        return Reader(io.BytesIO(z.read(root + 'data.pkl'))).load()


def arrays(path):
    """every tensor in the file by its full name: {name: Array}"""
    out = {}
    def walk(x, name):
        if isinstance(x, Array): out[name] = x
        elif isinstance(x, dict): [walk(v, f'{name}/{k}') for k, v in x.items()]
    walk(read(path, tensors=False), ''); return out
