#!/usr/bin/env python3
"""Align the same sentence pairs on the CPU and on a GPU and compare the links.

    python tests/word_align_backends.py --cli build/crispembed --backend metal \
        --model awesome-align-co-q8_0.gguf --pairs enfr.src-tgt --gold enfr.gold

Fails if the GPU was not used, if more than --max-changed percent of the links
differ, or if the alignment error rate moves by more than --max-aer.

For quantized weights the CPU also rounds the activations to 8 bits and a GPU does
not. That alone changes 0.2 to 0.4 % of the links with Q8_0 and 0.8 to 1.1 % with
Q4_K, measured on one CPU with the weights unpacked to F32, so allow Q4_K more.
"""

import argparse
import json
import os
import subprocess
import sys
import time


def align(args, backend):
    command = [args.cli, "-m", args.model, "--gpu-backend", backend, "--json", "--align", "-f", args.pairs]
    started = time.time()
    run = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=1200)
    seconds = time.time() - started
    if run.returncode != 0:
        sys.exit(f"{backend}: exit code {run.returncode}\n{run.stderr[-3000:]}")
    used = [line for line in run.stderr.splitlines() if " backend" in line]
    return json.loads(run.stdout), used, seconds


def error_rate(found, gold):
    both = sure_total = hits = 0
    for ours, line in zip(found, gold):
        sure, possible = set(), set()
        for item in line.split():
            s, t = map(int, item.replace("p", "-").split("-"))
            possible.add((s - 1, t - 1))
            if "p" not in item:
                sure.add((s - 1, t - 1))
        both += len(ours)
        sure_total += len(sure)
        hits += len(ours & sure) + len(ours & possible)
    return 100 * (1 - hits / (both + sure_total))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cli", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--backend", required=True, help="metal, cuda or vulkan")
    p.add_argument("--pairs", required=True, help="one 'source ||| target' per line, words separated by spaces")
    p.add_argument("--gold", help="links per line, counted from 1; 'p' marks the possible ones")
    p.add_argument("--max-changed", type=float, default=0.5, help="percent of the links")
    p.add_argument("--max-aer", type=float, default=0.1, help="points of the alignment error rate")
    args = p.parse_args()

    cpu, _, cpu_time = align(args, "cpu")
    gpu, used, gpu_time = align(args, args.backend)
    a, b = ([{(k["src"], k["tgt"]) for k in pair["links"]} for pair in pairs] for pairs in (cpu, gpu))
    if len(a) != len(b) or not a:
        sys.exit(f"{len(a)} pairs on the CPU, {len(b)} on the GPU")
    total = sum(map(len, a))
    changed = sum(len(x ^ y) for x, y in zip(a, b))
    percent = 100 * changed / max(total, 1)
    print(f"{os.path.basename(args.model)}: {len(a)} pairs, {total} links, {changed} differ ({percent:.2f} %)")
    print(f"  time with loading: CPU {cpu_time:.1f} s, {args.backend} {gpu_time:.1f} s")
    problems = []
    if percent > args.max_changed:
        problems.append("too many links differ")
    if args.gold:
        with open(args.gold, encoding="utf-8") as f:
            gold = f.read().splitlines()
        rates = error_rate(a, gold), error_rate(b, gold)
        print(f"  error rate: CPU {rates[0]:.2f}, {args.backend} {rates[1]:.2f}")
        if abs(rates[0] - rates[1]) > args.max_aer:
            problems.append("the error rate moved")
    print("\n".join("  | " + line for line in used))
    if not any("using" in line and "CPU backend" not in line for line in used):
        problems.append(f"{args.backend} was not used")
    if problems:
        sys.exit("FAILED: " + ", ".join(problems))
    print("  ok")


if __name__ == "__main__":
    main()
