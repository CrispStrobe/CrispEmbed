#!/usr/bin/env python3
"""Replay pinned PaddleX correction and CropByBoxes against native RGB8 crops.

Pass --sources pointing at PaddleX's paddlex/inference/pipelines/components/common
directory. Only the two SHA-256 verified files below are used. With --layout and
--gguf also evaluate real V4 predictions on two transforms of the CC0 table.
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image, __version__ as pillow_version

from pp_doclayout_v4_reference import sha256_file

ROOT = Path(__file__).resolve().parents[1]
PADDLEX = "42321d9c436de6ed7f4df34ae84c472eba54da00"
FILES = {
    "page_rectify.py": "b98a5dd0bd7c8967d672129d8c06cb99e13717ed93753966e48c666f7a411910",
    "crop_image_regions.py": "050dc0489a15a427db408d5f9a3f5b09de97482f5a29353198ba5e82c772c75e",
}


def original(sources):
    # Deliberately load only approved modules. Extract the cropper to avoid
    # importing the full PaddleX pipeline and its unrelated native packages.
    data = {name: (sources / name).read_bytes() for name in FILES}
    for name, blob in data.items():
        if hashlib.sha256(blob).hexdigest() != FILES[name]:
            raise ValueError(f"{name} must match PaddlePaddle/PaddleX@{PADDLEX}")
    page = {}
    exec(compile(data["page_rectify.py"], "page_rectify.py", "exec"), page)
    names = {"rectify_shape_crop", "_rot90_matrix", "CropByBoxes"}
    nodes = []
    for node in ast.parse(data["crop_image_regions.py"]).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            node.decorator_list = []  # PaddleX dependency guards, no algorithm changes
            nodes.append(node)
    scope = dict(cv2=cv2, np=np, math=math, BaseOperator=object, List=List, Optional=Optional)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "crop_image_regions.py", "exec"), scope)
    return page["plan_page_correction"], scope["CropByBoxes"]()


def reference(ops, rgb, params, points):
    plan, crop_by_boxes = ops
    corr = plan(rgb.shape, params)
    homography = corr.homography if corr else None
    rotation = corr.rot90_k if corr else 0
    height, width = rgb.shape[:2]
    box = np.concatenate((points.min(axis=0), points.max(axis=0)))
    # Bound the enclosing box to valid NumPy slice coordinates. Keep the
    # unmodified quad for mask rasterization and perspective sampling.
    box = np.clip(box, 0, [width, height, width, height]).astype(int)
    block = dict(cls_id=22, coordinate=box.tolist(), quad=points.tolist())
    result = crop_by_boxes(rgb, [block], page_homography=homography, rot90_k=rotation)[0]
    crop = result["img"]
    matrix = result.get("crop_matrix")
    h, w = crop.shape[:2]
    corners = np.float64([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    if matrix is None:
        corners += box[:2]
    else:
        corners = cv2.perspectiveTransform(corners[None, :, :], np.linalg.inv(matrix))[0]
    return rotation, homography, matrix, corners, crop


def native(binary, temp, rgb, params, points):
    height, width = rgb.shape[:2]
    source, dest = temp / "input.rgb", temp / "crop.rgb"
    rgb.tofile(source)
    dest.unlink(missing_ok=True)
    spec = [width, height, *params.tolist(), *points.ravel().tolist()]
    output = subprocess.run([binary, "--probe", source, dest], input=" ".join(map(str, spec)),
                            text=True, capture_output=True, timeout=30)
    if output.returncode:
        raise RuntimeError(f"native probe failed for {spec}: {output.stderr}")
    info, plan, transform, quad = output.stdout.splitlines()
    turns, w, h = map(int, info.split())

    def parse(line):
        if line.strip():
            return np.fromstring(line, sep=" ").reshape(3, 3)
        return None

    corners = np.fromstring(quad, sep=" ").reshape(4, 2)
    return turns, parse(plan), parse(transform), corners, np.fromfile(dest, np.uint8).reshape(h, w, 3)


def compare(name, ops, binary, temp, rgb, params, quad):
    points = np.float32(quad).reshape(4, 2)
    params = np.float32(params).reshape(5)
    k, hom, mat, corners, pixels = reference(ops, rgb, params, points)
    nk, nhom, nmat, ncorners, actual = native(binary, temp, rgb, params, points)

    def difference(a, b):
        if a is None or b is None:
            return 0.0 if a is b else None
        return float(np.max(np.abs(a - b)))

    errors = [difference(a, b) for a, b in ((hom, nhom), (mat, nmat), (corners, ncorners))]
    pixel_max = pixel_count = None
    if pixels.shape == actual.shape:
        delta = np.abs(pixels.astype(np.int16) - actual)
        pixel_max = int(delta.max())
        pixel_count = int(np.count_nonzero(delta.any(axis=-1)))
    ok = k == nk and pixel_count == 0 and all(
        error is not None and error <= limit for error, limit in zip(errors, (1e-8, 1e-8, 1e-4))
    )
    return dict(name=name, warp=params.tolist(), quad=points.tolist(), rotation_k=k, native_rotation_k=nk,
                uses_homography=hom is not None, size=list(pixels.shape[:2][::-1]),
                native_size=list(actual.shape[:2][::-1]), page_max_abs=errors[0], matrix_max_abs=errors[1],
                inverse_corner_max_abs=errors[2], max_byte_error=pixel_max, differing_pixels=pixel_count,
                reference_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                native_sha256=hashlib.sha256(actual.tobytes()).hexdigest(), match=ok)


def synthetic():
    y, x = np.indices((67, 93))
    rgb = np.stack((x * 53 + y * 17, x ^ y, x * y + 23), axis=2).astype(np.uint8)
    quad = [7.6, 8.3, 76.2, 4.1, 82.4, 47.8, 13.1, 52.3]
    for name, params in [
        ("low-confidence", [92, .85, 6, .3, -.3]),
        ("small-residual", [-1.9, .99, 1.99, .01, -.01]),
        ("clockwise", [90, .95, .4, .001, -.003]),
        ("counterclockwise", [-89.8, .97, .8, -.001, 0]),
        ("upside-down", [180, .999, 0, 0, 0]),
        ("roll-threshold", [2, .99, 0, 0, 0]),
        ("shear-threshold", [0, .99, -2, 0, 0]),
        ("keystone", [0, .99, 0, .12, 0]),
        ("tilt-shear", [5.4, .98, -3.1, .2, -.09]),
        ("mixed-quarter", [-96.2, .99, 2.4, .07, .04]),
        ("denominator-floor", [4.1, .99, 2, .99, -.95]),
        ("over-limit-keystone", [-7, .99, 1.1, 1.6, -.2]),
    ]:
        yield name, rgb, params, quad
    yield "tiny-fallback", rgb, [2, .99, 0, 0, 0], [10, 10, 11, 10, 11, 14, 10, 14]
    outside = [-3.6, 13, 74, 5, 95, 55, 9.5, 70]
    yield "clipped-plain", rgb, [0, .99, 0, 0, 0], outside
    yield "out-of-page-warp", rgb, [4.9, .99, .2, -.13, .08], outside


def stress(ops, binary, temp):
    # Exercise clipped endpoints, shallow mask edges and both rotation paths.
    seed = 20261219
    rng = np.random.default_rng(seed)
    rgb = next(synthetic())[1]
    cases = []
    for i in range(160):
        quad = np.array([[7, 6], [82, 9], [84, 58], [11, 61]]) + rng.uniform(-13, 13, (4, 2))
        if i % 2:
            warp = [rng.uniform(-170, 170), .999, rng.uniform(-15, 15), *rng.uniform(-.3, .3, 2)]
        else:
            warp = [rng.integers(-2, 3) * 90, .99, 0, 0, 0]
        cases.append(compare(str(i), ops, binary, temp, rgb, warp, quad))
    return dict(seed=seed, count=len(cases), failures=[c for c in cases if not c["match"]],
                max_byte_error=max(c["max_byte_error"] or 0 for c in cases),
                max_matrix_error=max(c["matrix_max_abs"] or 0 for c in cases),
                max_inverse_corner_error=max(c["inverse_corner_max_abs"] or 0 for c in cases))


def live(layout, gguf, temp):
    from pp_doclayout_v4_forward import native as layout_forward

    path = ROOT / "tests/regression/images/cc0/simple_table.jpg"
    src = np.asarray(Image.open(path).convert("RGB"))
    h, w = src.shape[:2]
    tilted = cv2.warpAffine(src, cv2.getRotationMatrix2D((w / 2, h / 2), 8, 1), (w, h),
                            borderValue=(255, 255, 255))
    for name, rgb in [("quarter-turn", np.rot90(src)), ("tilted", tilted)]:
        image = temp / "table.rgb"
        rgb.tofile(image)
        outputs = layout_forward(layout, gguf, image, rgb.shape[1], rgb.shape[0], .5, temp / "trace.bin")
        if not any(row[0] == 21 for row in outputs["regions"]):
            raise ValueError(f"missing table on {name} page")
        for idx, row in enumerate(outputs["regions"]):
            yield f"live-{name}-{idx}", rgb, outputs["warp"][0], row[3:11]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.layout) != bool(args.gguf):
        parser.error("--layout and --gguf must be supplied together")
    cv2.setNumThreads(1)
    ops = original(args.sources)
    binary = args.binary.resolve()
    subprocess.run([binary], check=True, timeout=30)
    files = ("src/paddle_rectify.cpp", "src/paddle_rectify.h", "tests/test_paddle_rectify.cpp",
             "tools/paddle_rectify_reference.py")
    report = dict(schema="crispembed.paddle_rectify.v1", paddlex=PADDLEX, upstream_sha256=FILES,
                  opencv=cv2.__version__, numpy=np.__version__, pillow=pillow_version,
                  source_sha256={k: sha256_file(ROOT / k) for k in files}, binary_sha256=sha256_file(binary))
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        cases = [compare(name, ops, binary, temp, rgb, warp, quad) for name, rgb, warp, quad in synthetic()]
        panel = stress(ops, binary, temp)
        if args.layout:
            report.update(layout_sha256=sha256_file(args.layout), gguf_sha256=sha256_file(args.gguf),
                          input_sha256=sha256_file(ROOT / "tests/regression/images/cc0/simple_table.jpg"))
            for name, rgb, warp, quad in live(args.layout, args.gguf, temp):
                case = compare(name, ops, binary, temp, rgb, warp, quad)
                case["rgb_sha256"] = hashlib.sha256(rgb.tobytes()).hexdigest()
                if "quarter-turn" in name:
                    case["match"] &= case["rotation_k"] == 3 and not case["uses_homography"]
                else:
                    case["match"] &= case["uses_homography"]
                cases.append(case)
    report.update(cases=cases, stress=panel,
                  match=not panel["failures"] and all(case["match"] for case in cases))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for case in cases:
        if not case["match"]:
            print("mismatch:", case)
    total = len(cases) + panel["count"]
    failures = sum(not case["match"] for case in cases) + len(panel["failures"])
    print(f"{total - failures}/{total} PaddleX crops matched")
    return 0 if report["match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
