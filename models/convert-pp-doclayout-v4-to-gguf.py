#!/usr/bin/env python3
"""Convert verified PP-DocLayoutV4 weights to a source archive or native F32 GGUF.

--runtime stores the original names in a metadata array. Short tensor keys
avoid the ggml name limit. The source archive remains a distinct format.
Both modes validate the exact source pin and byte-check all emitted tensors.
"""
import argparse
import collections
import hashlib
import json
import math
import os
import pathlib
import struct
import tempfile

MODEL = "PaddlePaddle/PP-DocLayoutV4_safetensors"
REVISION = "129c3f7aa406953441d56d443ac6883733d69f24"
MODEL_SHA = "93a2f6c7a0bdfe5c1d362d8494f042529fe62418967adeaa9126450a48cc38ee"
CONFIG_SHA = "e127db48760be55219b4873cd0e01e2284f4a6539193967b50dbf81014cf0aae"
PREPROCESSOR_SHA = "48755e11ce7ce77d0a9438cc85d1f2350ec3d37d2fbacff82f38e0150d747f29"
HEADER_SHA = "89fbae046790856fcfaa32a23fd3e9892a8d08d5fa98fdf458fd4022ea22dac1"
MODEL_BYTES = 137713624
HEADER_BYTES = 121896
ARCH = "pp_doclayout_v4_source"
INVENTORY_FILE = pathlib.Path(__file__).with_name("pp-doclayout-v4-source-inventory.json")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def strict_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key}")
        result[key] = value
    return result


def read_header(path):
    """Read only the length prefix + JSON. No model payload download/read."""
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError("missing safetensors header length")
        length, = struct.unpack("<Q", prefix)
        if not 2 <= length <= 1024 * 1024 or length % 8:
            raise ValueError(f"invalid safetensors header size: {length}")
        header = f.read(length)
        if len(header) != length:
            raise ValueError("incomplete safetensors header")
    return prefix + header


def tensor_records(header, full_size):
    """Strictly validate the expected PP-DocLayoutV4 tensor storage contract."""
    if len(header) < 10 or struct.unpack("<Q", header[:8])[0] != len(header) - 8:
        raise ValueError("inconsistent header length")
    data = json.loads(header[8:], object_pairs_hook=strict_keys)
    if not isinstance(data, dict):
        raise ValueError("expected safetensors header object")
    metadata = data.pop("__metadata__", None)
    if metadata != {"format": "pt"}:
        raise ValueError("unexpected safetensors metadata")
    records = []
    for name, info in data.items():
        if not name.startswith("model.") or not 1 <= len(name.encode()) < 128 or "\x00" in name:
            raise ValueError(f"invalid source tensor name: {name!r}")
        if not isinstance(info, dict) or set(info) != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"malformed tensor {name}")
        dtype, shape, offsets = info["dtype"], info["shape"], info["data_offsets"]
        if not isinstance(shape, list) or not all(type(v) is int and v > 0 for v in shape):
            raise ValueError(f"invalid shape {name}")
        if (not isinstance(offsets, list) or len(offsets) != 2 or
                not all(type(v) is int and v >= 0 for v in offsets)):
            raise ValueError(f"invalid offsets {name}")
        if dtype == "F32" and len(shape) in (1, 2, 4) and not name.endswith(".num_batches_tracked"):
            byte_count, role, archive_shape = 4 * math.prod(shape), "source_f32", shape
        elif dtype == "I64" and shape == [] and name.endswith(".num_batches_tracked"):
            byte_count, role, archive_shape = 8, "batchnorm_counter", [1]
        else:
            raise ValueError(f"unsupported source tensor contract: {name}, {dtype}, {shape}")
        if offsets[1] - offsets[0] != byte_count:
            raise ValueError(f"wrong payload size {name}")
        records.append([name, dtype, shape, offsets, archive_shape, role])
    records.sort(key=lambda r: r[3][0])
    cursor = 0
    for name, _, _, offsets, _, _ in records:
        if offsets[0] != cursor:
            raise ValueError(f"payload gap or overlap at {name}")
        cursor = offsets[1]
    if cursor + len(header) != full_size:
        raise ValueError("tensor payload coverage differs from model size")
    return metadata, records


def verify_inventory(header, full_size, inventory):
    if (full_size != MODEL_BYTES or len(header) != HEADER_BYTES or
            hashlib.sha256(header).hexdigest() != HEADER_SHA):
        raise ValueError("unexpected pinned model header/size")
    expect = dict(schema="crispembed.pp_doclayout_v4.source_inventory.v1",
                  record_fields=["source_name_and_archive_name", "dtype", "source_shape",
                                 "data_offsets", "archive_shape", "archive_role"],
                  source_repo=MODEL, source_revision=REVISION, source_license="Apache-2.0",
                  model_sha256=MODEL_SHA, model_bytes=MODEL_BYTES, config_sha256=CONFIG_SHA,
                  preprocessor_sha256=PREPROCESSOR_SHA, header_bytes=HEADER_BYTES,
                  header_sha256=HEADER_SHA, archive_arch=ARCH)
    if any(inventory.get(key) != value for key, value in expect.items()):
        raise ValueError("inventory provenance drift")
    metadata, records = tensor_records(header, full_size)
    if metadata != inventory["header_metadata"] or records != inventory["tensors"]:
        raise ValueError("inventory tensor mapping drift")
    if collections.Counter(r[1] for r in records) != {"F32": 889, "I64": 42}:
        raise ValueError("unexpected tensor dtype/count inventory")
    return records


def array_sha(array):
    # NumPy's contiguous little-endian arrays have a byte view. Avoid a
    # whole-model in-memory copy merely to hash the original/readback bytes.
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def write_verified_archive(model_path, header, records, output_dir, provenance, runtime=False):
    """Internal archive writer; the CLI always calls it after full pin checks.

    A test-only tiny fixture can exercise this byte protocol independently.
    Only the runtime format is consumed by the native forward path.
    """
    import gguf
    import numpy as np

    if os.sys.byteorder != "little":
        raise RuntimeError("archive writer currently supports little-endian hosts only")
    output_dir = pathlib.Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pp-doclayout-v4-", dir=output_dir.parent) as temp:
        temp_dir = pathlib.Path(temp)
        arch = "pp_doclayout_v4" if runtime else ARCH
        archive = temp_dir / ("pp-doclayout-v4-f32.gguf" if runtime else "pp-doclayout-v4-source.gguf")
        archive_format = "native-f32-v1" if runtime else "source-tensor-archive-v1"
        if runtime:
            records = [r for r in records if r[1] == "F32"]
        names = [r[0] for r in records]
        keys = [f"v4.{i}" for i in range(len(names))] if runtime else names
        writer = gguf.GGUFWriter(archive, arch)
        if runtime:
            writer.add_array(f"{arch}.names", names)
        writer.add_name("PP-DocLayoutV4 F32" if runtime else "PP-DocLayoutV4 source archive (not inference-ready)")
        writer.add_string("general.source", provenance["source_repo"])
        writer.add_string(f"{arch}.revision", provenance["source_revision"])
        writer.add_string(f"{arch}.model_sha256", provenance["model_sha256"])
        writer.add_string(f"{arch}.header_sha256", provenance["header_sha256"])
        writer.add_string(f"{arch}.config_sha256", provenance["config_sha256"])
        writer.add_string(f"{arch}.preprocessor_sha256", provenance["preprocessor_sha256"])
        writer.add_string(f"{arch}.source_license", provenance["source_license"])
        if "inventory_sha256" in provenance:
            writer.add_string(f"{arch}.inventory_sha256", provenance["inventory_sha256"])
        writer.add_string(f"{arch}.archive_format", archive_format)
        writer.add_bool(f"{arch}.native_inference_supported", runtime)
        ledger = {}
        try:
            for name, dtype, shape, offsets, archive_shape, role in records:
                data = np.memmap(model_path, dtype="<f4" if dtype == "F32" else "<i8",
                                 mode="r", offset=len(header) + offsets[0], shape=tuple(archive_shape))
                if dtype == "F32" and not np.all(np.isfinite(data)):
                    raise ValueError(f"non-finite checkpoint value in {name}")
                digest = array_sha(data)
                writer.add_tensor(keys[len(ledger)], data)
                ledger[name] = dict(source_shape=shape, archive_shape=archive_shape, dtype=dtype,
                                    source_offsets=offsets, role=role, source_tensor_sha256=digest)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()

        reader = gguf.GGUFReader(archive)
        if (reader.get_field("general.architecture").contents() != arch or
                reader.get_field(f"{arch}.native_inference_supported").contents() is not runtime):
            raise ValueError("archive architecture or inference gate changed")
        metadata_map = {"general.source": "source_repo", f"{arch}.revision": "source_revision"}
        metadata_map.update({f"{arch}.{k}": k for k in ("model_sha256", "header_sha256",
                            "config_sha256", "preprocessor_sha256", "source_license", "inventory_sha256")
                            if k in provenance})
        for field, key in metadata_map.items():
            if reader.get_field(field).contents() != provenance[key]:
                raise ValueError(f"archive metadata changed: {field}")
        if reader.get_field(f"{arch}.archive_format").contents() != archive_format:
            raise ValueError("archive format changed")
        if runtime and reader.get_field(f"{arch}.names").contents() != names:
            raise ValueError("runtime mapping changed")
        if [t.name for t in reader.tensors] != keys or len(ledger) != len(names):
            raise ValueError("archive tensor name or count drift")
        for name, t in zip(names, reader.tensors):
            expected = ledger[name]
            if runtime:
                expected["runtime_key"] = t.name
            expected_type = gguf.GGMLQuantizationType[expected["dtype"]]
            if (t.tensor_type != expected_type or list(t.data.shape) != expected["archive_shape"] or
                    list(t.shape) != list(reversed(expected["archive_shape"]))):
                raise ValueError(f"archive tensor type/shape changed: {t.name}")
            digest = array_sha(t.data)
            if digest != expected["source_tensor_sha256"]:
                raise ValueError(f"archive tensor payload changed: {t.name}")
            expected["gguf_tensor_sha256"] = digest
        del reader
        receipt = dict(provenance, archive_arch=arch, native_inference_supported=runtime,
                       archive_file=archive.name, archive_sha256=sha256_file(archive),
                       archive_bytes=archive.stat().st_size, tensors=len(ledger), tensor_ledger=ledger)
        if runtime:
            receipt["archive_layout"] = "Source F32 bytes and shape, compact keys, names in pp_doclayout_v4.names"
        (temp_dir / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        if output_dir.exists():
            raise FileExistsError(output_dir)
        temp_dir.rename(output_dir)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--header-only", type=pathlib.Path, help="Audit exact 121896-byte header range; no weights")
    source.add_argument("--source-dir", type=pathlib.Path, help="Full pinned safetensors snapshot")
    parser.add_argument("--output-dir", type=pathlib.Path, help="Fresh archive+receipt directory")
    parser.add_argument("--runtime", action="store_true", help="Write the experimental native F32 model")
    args = parser.parse_args()
    inventory = json.loads(INVENTORY_FILE.read_bytes(), object_pairs_hook=strict_keys)
    if args.header_only:
        if args.output_dir or args.runtime:
            parser.error("--header-only does not export an archive")
        if args.header_only.stat().st_size != HEADER_BYTES:
            raise ValueError("header-only file must contain only the exact length prefix + JSON")
        records = verify_inventory(read_header(args.header_only), MODEL_BYTES, inventory)
        print(f"Verified pinned header: {len(records)} tensor names/shapes/offsets (payloads NOT verified)")
        return
    if not args.output_dir:
        parser.error("--source-dir requires --output-dir")
    model_path = args.source_dir / "model.safetensors"
    header = read_header(model_path)
    records = verify_inventory(header, model_path.stat().st_size, inventory)
    for name, sha in (("model.safetensors", MODEL_SHA), ("config.json", CONFIG_SHA),
                      ("preprocessor_config.json", PREPROCESSOR_SHA)):
        if sha256_file(args.source_dir / name) != sha:
            raise ValueError(f"wrong pinned source bytes: {name}")
    provenance = {k: v for k, v in inventory.items() if k not in ("tensors", "record_fields")}
    provenance["inventory_sha256"] = sha256_file(INVENTORY_FILE)
    receipt = write_verified_archive(model_path, header, records, args.output_dir, provenance, args.runtime)
    print(f"Verified {receipt['tensors']} archive tensor payloads; GGUF SHA256 {receipt['archive_sha256']}")
    if not args.runtime:
        print("Source archive only; not native layout inference")


if __name__ == "__main__":
    main()
