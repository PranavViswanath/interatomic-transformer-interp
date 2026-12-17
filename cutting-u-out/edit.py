"""Write an edited PET-OMat-XS checkpoint that the official code (metatrain, upet) loads like the original.

    python edit.py checkpoints/pet-omat-xs-v1.0.0.ckpt checkpoints/pet-omat-xs-no-u.ckpt

The checkpoint is a zip of raw arrays. This copies it and sets six columns of 512 numbers to zero, 3 in each of two matrices, in every copy of the weights the file holds.
Nothing is unpickled, so no code from the file runs. Needs only numpy and torch."""
import sys, zipfile, numpy as np
from six.reader import arrays
from six.lab import SIX


def edit(source, target):
    where = {}                                                       # array inside the zip -> neurons to zero
    for name, (key, _, offset, shape, stride) in arrays(source).items():
        for matrix, u in SIX:
            if name.endswith(matrix): assert shape == (512, 1024) and stride == (1024, 1); where.setdefault(key, (offset, set()))[1].add(u)
    assert where, 'this is not PET-OMat-XS'; changed = 0
    with zipfile.ZipFile(source) as a, zipfile.ZipFile(target, 'w', zipfile.ZIP_STORED) as b:
        for item in a.infolist():
            raw = a.read(item); key = item.filename.rsplit('/', 1)[-1] if '/data/' in item.filename else None
            if key in where:
                offset, us = where[key]; x = np.frombuffer(raw, '<f4').copy(); w = x[offset:offset + 512 * 1024].reshape(512, 1024)
                for u in us: changed += int((w[:, u] != 0).sum()); w[:, u] = 0
                raw = x.tobytes()
            pad = -(b.fp.tell() + 30 + len(item.filename.encode()) + 4) % 64; info = zipfile.ZipInfo(item.filename, item.date_time); info.extra = b'FB' + pad.to_bytes(2, 'little') + b'Z' * pad     # torch keeps arrays on 64-byte boundaries
            b.writestr(info, raw)
    return len(where), changed


if __name__ == '__main__':
    n, changed = edit(sys.argv[1], sys.argv[2]); print(f'wrote {sys.argv[2]}: {changed} numbers set to zero in {n} arrays')
