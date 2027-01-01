#!/usr/bin/env python3
"""Read back an original capture and write a versioned per-tensor manifest."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from nuqta_ocr_dump import UPSTREAM, check, digest, original_profile, profile, validate_ids


def restore(root):
    """Recover the typed NPZ from an earlier verified GGUF and its tap manifest."""
    import gguf
    import numpy as np

    target = root / "reference.npz"
    if target.exists():
        raise FileExistsError(target)
    receipt = json.loads((root / "capture.json").read_text())
    check(root, {name: receipt["artifacts"][name] for name in ("official-delta.gguf", "reference.json")})
    report = json.loads((root / "reference.json").read_text())
    manifest = json.loads((root / "taps.json").read_text())
    if manifest["version"] != 1 or manifest["layout"] != "numpy C":
        raise ValueError("Incompatible manifest")
    tensors = {t.name: t.data for t in gguf.GGUFReader(root / "official-delta.gguf").tensors}
    arrays = {}
    for key in report["stages"]:
        spec = manifest["tensors"][key]
        data = tensors[key] if spec["gguf"] else report["cpu_controls"][key.split(".")[0]]["generated_ids"]
        if spec["dtype"] not in ("float32", "uint8", "int32", "int64"):
            raise ValueError(key)
        arrays[key] = np.asarray(data, dtype=spec["dtype"])
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        pending = Path(tmp) / target.name
        np.savez(pending, **arrays)
        check(pending.parent, {target.name: receipt["artifacts"][target.name]})
        target.hardlink_to(pending)


def verify(root, *, large=False):
    import gguf
    import numpy as np

    receipt = json.loads((root / "capture.json").read_text())
    model_id, revision, pins, depths = original_profile(large)
    if (receipt["source"] != model_id or receipt["revision"] != revision or receipt["source_hashes"] != pins
            or receipt["upstream_hashes"] != UPSTREAM or receipt["upstream"] != profile.PREPROCESS_REVISION):
        raise ValueError("Unexpected capture pins")
    required = {"prepared.png", "reference.json", "reference.npz", "official-delta.gguf", "bf16.npz"}
    if not required.issubset(receipt["artifacts"]):
        raise ValueError("Incomplete artifact hashes")
    check(root, {name: receipt["artifacts"][name] for name in required})
    report = json.loads((root / "reference.json").read_text())
    if ((report["vision_layers"], report["decoder_layers"]) != depths
            or report["missing_stages"] or report["generated_ids"] != [receipt["f32"]["ids"]]):
        raise ValueError("Incomplete original stages")
    reader = gguf.GGUFReader(root / "official-delta.gguf")
    tensors = {t.name: t for t in reader.tensors}
    controls = {"backend_off.generated.ids", "patch_chunked.generated.ids"}
    names = set(report["stages"])
    if (len(tensors) != len(reader.tensors) or set(tensors) != names - controls
            or not controls.issubset(names) or len(names) != receipt["npz_stages"]):
        raise ValueError("Unexpected GGUF coverage")
    manifest = {}
    with np.load(root / "reference.npz") as arrays:
        if set(arrays.files) != names or len(arrays.files) != len(names):
            raise ValueError("Unexpected NPZ coverage")
        for name in sorted(names):
            a = arrays[name]
            if list(a.shape) != report["stages"][name] or not a.size or not np.isfinite(a).all():
                raise ValueError(name)
            if name in controls:
                np.testing.assert_array_equal(a, arrays["generated.ids"])
            else:
                b = tensors[name].data
                if b.dtype != np.float32 or b.shape != a.shape or not np.array_equal(a, b):
                    raise ValueError(f"GGUF readback mismatch for {name}")
            manifest[name] = dict(shape=list(a.shape), dtype=str(a.dtype), gguf=name in tensors,
                                  sha256=hashlib.sha256(a.tobytes(order="C")).hexdigest())
        validate_ids(arrays["generated.ids"][0].tolist(), sum(k.startswith("generated.scores.") for k in names))
    with np.load(root / "bf16.npz") as bf:
        ids = bf["ids"].tolist()
        validate_ids(ids, len(bf["scores"]))
        if (ids != receipt["bf16"]["ids"] or not np.isfinite(bf["scores"]).all()
                or bf["scores"].shape != (len(ids), 248320) or bf["scores"].argmax(1).tolist() != ids):
            raise ValueError("Invalid BF16 scores")
    path = root / "taps.json"
    path.write_text(json.dumps(dict(version=1, layout="numpy C", tensors=manifest), sort_keys=True) + "\n")
    print(f"Verified {len(tensors)} GGUF tensors, {len(names)} NPZ arrays, manifest {digest(path)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--restore", action="store_true", help="restore an absent NPZ before verification")
    parser.add_argument("--4b", dest="large", action="store_true", help="expect the pinned 4B capture")
    args = parser.parse_args()
    if args.restore:
        restore(args.directory)
    verify(args.directory, large=args.large)
