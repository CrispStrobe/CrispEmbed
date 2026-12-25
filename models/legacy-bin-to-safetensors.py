#!/usr/bin/env python3
"""Re-save an old pytorch_model.bin as model.safetensors without running its pickle.

Checkpoints saved before PyTorch 1.6 (awesome-align, for one) are plain pickles,
which `torch.load(weights_only=True)` refuses. Unpickling a downloaded file can
run any code, so this reads them with an unpickler that knows only what a
state_dict consists of and refuses everything else.

    python models/legacy-bin-to-safetensors.py MODEL_DIR OUT_DIR

The other files of MODEL_DIR (config, vocabulary) are copied to OUT_DIR.
"""

import argparse
import collections
import pickle
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

LEGACY_MAGIC = 0x1950A86A20F9469CFC6C
DTYPES = {
    "FloatStorage": np.dtype("<f4"),
    "HalfStorage": np.dtype("<f2"),
    "DoubleStorage": np.dtype("<f8"),
    "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"),
}


class _Tensor:
    """Where a tensor lies in its storage; the data comes later in the file."""

    def __init__(self, storage, offset, size, stride, *_unused):
        self.storage, self.offset, self.size, self.stride = storage, offset, tuple(size), tuple(stride)


class _StateDictUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _Tensor
        if module == "torch" and name in DTYPES:
            return name
        raise pickle.UnpicklingError(f"refused: {module}.{name} does not belong in a state_dict")

    def persistent_load(self, pid):
        kind, dtype, key, _location, numel, view = pid
        if kind != "storage" or view is not None:
            raise pickle.UnpicklingError(f"unsupported storage {pid!r}")
        return key, dtype, numel


def read_legacy(path: Path) -> dict:
    with open(path, "rb") as f:
        if _StateDictUnpickler(f).load() != LEGACY_MAGIC:
            raise ValueError(f"{path} is not a checkpoint from before PyTorch 1.6")
        _StateDictUnpickler(f).load()  # protocol version
        if not _StateDictUnpickler(f).load().get("little_endian", True):
            raise ValueError("big-endian checkpoint")
        tensors = _StateDictUnpickler(f).load()
        keys = _StateDictUnpickler(f).load()
        dtypes = {t.storage[0]: DTYPES[t.storage[1]] for t in tensors.values()}
        storages = {}
        for key in keys:
            numel = int(np.frombuffer(f.read(8), "<i8")[0])
            data = np.fromfile(f, dtypes[key], numel)
            if data.size != numel:
                raise ValueError(f"{path} is cut short")
            storages[key] = data
    out = {}
    for name, t in tensors.items():
        data = storages[t.storage[0]]
        need = t.offset + 1 + sum((n - 1) * s for n, s in zip(t.size, t.stride)) if all(t.size) else 0
        if t.offset < 0 or any(s < 0 for s in t.stride) or need > data.size:
            raise ValueError(f"{name} reaches past its storage")
        strides = tuple(s * data.itemsize for s in t.stride)
        out[name] = np.ascontiguousarray(np.lib.stride_tricks.as_strided(data[t.offset :], t.size, strides))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    source = args.model_dir / "pytorch_model.bin"
    if zipfile.is_zipfile(source):
        parser.error("this checkpoint is in the current format; torch.load(weights_only=True) reads it")

    from safetensors.numpy import save_file

    tensors = read_legacy(source)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for f in args.model_dir.iterdir():
        if f.is_file() and f.suffix in (".json", ".txt", ".model"):
            shutil.copy(f, args.out_dir / f.name)
    save_file(tensors, args.out_dir / "model.safetensors", metadata={"format": "pt"})
    print(f"{len(tensors)} tensors -> {args.out_dir / 'model.safetensors'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
