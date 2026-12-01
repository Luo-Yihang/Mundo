"""File helpers shared by the reconstruction stages: JSON and array archives written atomically, and fast loading
of model weights."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def sha256(path):
    """Hex digest of a file's contents."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_default(value):
    """JSON form of the numpy and path values that the stages put in their records."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def json_text(value, *, indent=2):
    return json.dumps(value, default=json_default, ensure_ascii=False, indent=indent, allow_nan=False)


def fingerprint(value):
    """Hex digest of a JSON-like value, independent of the order of its keys."""
    return hashlib.sha256(json.dumps(value, default=json_default, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    """Write a JSON file through a temporary file, so a reader never sees half of it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(json_text(value) + "\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text())


def save_arrays(path, arrays):
    """Write an uncompressed .npz through a temporary file; returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez(temporary, **arrays)
    os.replace(temporary, path)
    return path


def load_arrays(path):
    """All arrays of an .npz in memory (an open NpzFile reads a member again on every access)."""
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def link_or_copy(source, target):
    """Give an existing file a second name: a hard link where the file system allows it, else a copy."""
    import shutil

    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.exists() and target.exists() and source.samefile(target):
        return target
    with tempfile.TemporaryDirectory(prefix=f"{target.name}.", dir=target.parent) as directory:
        temporary = Path(directory) / target.name
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    return target


_SAFETENSORS_DTYPES = {
    "F64": "float64",
    "F32": "float32",
    "F16": "float16",
    "BF16": "bfloat16",
    "I64": "int64",
    "I32": "int32",
    "I16": "int16",
    "I8": "int8",
    "U8": "uint8",
    "BOOL": "bool",
}


def read_file_parallel(path, *, threads=16, chunk=32 << 20):
    """A whole file in memory, read in concurrent ranges: network storage serves parallel requests much faster
    than one sequential read, and a local disk loses nothing."""
    from concurrent.futures import ThreadPoolExecutor

    path = Path(path)
    size = path.stat().st_size
    buffer = bytearray(size)
    view = memoryview(buffer)
    fd = os.open(path, os.O_RDONLY)
    try:

        def fill(offset):
            done = 0
            length = min(chunk, size - offset)
            while done < length:
                n = os.preadv(fd, [view[offset + done : offset + length]], offset + done)
                if n <= 0:
                    raise OSError(f"Short read in {path}")
                done += n

        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(fill, range(0, size, chunk)))
    finally:
        os.close(fd)
    return buffer


def load_safetensors(path, device="cpu"):
    """The state dict of a .safetensors file on `device`: the same tensors as safetensors' own loader, read with
    read_file_parallel."""
    import torch

    buffer = read_file_parallel(path)
    header_size = int.from_bytes(buffer[:8], "little")
    header = json.loads(bytes(buffer[8 : 8 + header_size]))
    base = 8 + header_size
    state = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        start, end = entry["data_offsets"]
        dtype = getattr(torch, _SAFETENSORS_DTYPES[entry["dtype"]])
        count = (end - start) // max(torch.empty((), dtype=dtype).element_size(), 1)
        tensor = (
            torch.frombuffer(buffer, dtype=dtype, count=count, offset=base + start).reshape(entry["shape"])
            if count
            else torch.empty(entry["shape"], dtype=dtype)
        )
        state[name] = tensor.to(device) if str(device) != "cpu" else tensor.clone()
    return state


class no_weight_init:
    """Context in which torch.nn.init does nothing, so a network is built without its random initialisation.
    Only for a network whose every parameter is then overwritten by a strict state-dict load."""

    names = (
        "uniform_",
        "normal_",
        "trunc_normal_",
        "constant_",
        "ones_",
        "zeros_",
        "eye_",
        "dirac_",
        "xavier_uniform_",
        "xavier_normal_",
        "kaiming_uniform_",
        "kaiming_normal_",
        "orthogonal_",
        "sparse_",
    )

    def __enter__(self):
        import torch

        self.saved = {name: getattr(torch.nn.init, name) for name in self.names if hasattr(torch.nn.init, name)}
        for name in self.saved:
            setattr(torch.nn.init, name, lambda tensor, *args, **kwargs: tensor)
        return self

    def __exit__(self, *exc):
        import torch

        for name, function in self.saved.items():
            setattr(torch.nn.init, name, function)
