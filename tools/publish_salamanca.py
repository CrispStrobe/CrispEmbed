#!/usr/bin/env python3
"""Stage and verify the Salamanca F16 and Q8_0 releases from hosted compute."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

from huggingface_hub import CommitOperationAdd, HfApi
import requests

MODELS = {
    "byt5": (
        "byt5-salamanca-abbr",
        "byt5-salamanca-abbr-GGUF",
        "google/byt5-base",
        "ee7a37cfcf3f7ef06e8de23e6e6a982c26319662",
        "10.57967/hf/8641",
    ),
    "canine": (
        "canine-salamanca-boundary-classifier",
        "canine-salamanca-boundary-GGUF",
        "google/canine-s",
        "5502953e716422f146b277b7f8967d33fef011f3",
        "10.57967/hf/8275",
    ),
}


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def byt5_metrics(path):
    rows = read_json(path)["cases"]
    stage = min(
        (entry for row in rows for entry in row["stages"]),
        key=lambda entry: entry["cos_min"],
    )
    return {
        "cases": len(rows),
        "exact": sum(
            row["generated_ids_exact"]
            and row["text_exact"]
            and row["native_eos"]
            and row["reference_eos"]
            for row in rows
        ),
        "final_cosine": min(row["stages"][-1]["cos_min"] for row in rows),
        "worst_stage": stage["stage"],
        "worst_stage_cosine": stage["cos_min"],
        "max_final_abs": max(row["stages"][-1]["max_abs_error"] for row in rows),
        "strict_absolute_failures": sum(
            row["first_strict_absolute_failure"] is not None for row in rows
        ),
    }


def canine_metrics(path):
    report = path.read_text()
    stage_rows = re.findall(
        r"^CANINE (\S+) cos_min=(\S+) cos_global=\S+ max_abs=(\S+)", report, re.M
    )
    final = re.search(
        r"^CANINE parity stages=18 minimum_stage_cosine=(\S+) final_cosine=(\S+) "
        r"maximum_logit_error=(\S+) sign_mismatches=(\d+) decision_mismatches=(\d+) PASS$",
        report,
        re.M,
    )
    cases = int(re.search(r"^CANINE pairs=(\d+) ", report, re.M)[1])
    if len(stage_rows) != 18 or not final:
        raise ValueError(f"{path} lacks the complete successful CANINE parity trace")
    name, cosine, _ = min(
        (r for r in stage_rows if r[0] != "logits"), key=lambda r: float(r[1])
    )
    return {
        "cases": cases,
        "exact": cases - int(final[5]),
        "final_cosine": float(final[2]),
        "worst_stage": name,
        "worst_stage_cosine": float(cosine),
        "max_final_abs": float(final[3]),
        "sign_mismatches": int(final[4]),
        "f32_strict_abs_limit": 0.0002,
    }


def bundle(model, root):
    source, repo, backbone, revision, doi = MODELS[model]
    output = root / f"{model}-out"
    if not (root / f"{model}.qualified").is_file():
        raise ValueError(f"{model} has no completed qualification")
    evidence = root / "evidence"
    report = {
        "release_scope": "Portable CPU conversion parity on a development panel",
        "cpu": next(
            line.split(":", 1)[1].strip()
            for line in (evidence / "cpu.txt").read_text().splitlines()
            if line.startswith("Model name:")
        ),
        "build": {
            "crispembed": (evidence / "crispembed-revision.txt").read_text().strip(),
            "ggml": (evidence / "ggml-revision.txt").read_text().strip(),
            "GGML_NATIVE": False,
            "native_threads": 2,
        },
        "source": {
            "repo": f"mpilhlt/{source}",
            "revision": revision,
            "doi": doi,
            "license": "CC-BY-4.0",
        },
        "variants": {},
    }
    if model == "byt5":
        report["source"]["checkpoint_sha256"] = (
            (evidence / "byt5-source-sha256.txt").read_text().split()[0]
        )
        report["source"]["framework"] = read_json(root / "byt5-reference/source.json")
        panel = root / "byt5-release-cases.json"
    else:
        # The converter verifies this digest before it loads the checkpoint.
        report["source"]["checkpoint_sha256"] = (
            "6fecd146edea5865f484cb6c5ced7c7083daa275bbf1e2ea569688487c6dd50a"
        )
        panel = root / "canine-native-pairs.json"
    report["panel_sha256"] = sha256(panel)
    for precision, threshold in (("f16", 0.98), ("q8_0", 0.97)):
        suffix = ".json" if model == "byt5" else ".log"
        metrics = (byt5_metrics if model == "byt5" else canine_metrics)(
            evidence / f"{model}-{precision}{suffix}"
        )
        if (
            metrics["exact"] != metrics["cases"]
            or metrics["cases"] != (9 if model == "byt5" else 52)
            or metrics["final_cosine"] <= threshold
        ):
            raise ValueError(f"{model} {precision} failed the release parity gate")
        tensor_receipt = f"audit/{precision}-tensors.json"
        audit = read_json(output / tensor_receipt)
        file = audit["candidate"]
        candidate = output / file["name"]
        if (
            audit["failures"]
            or candidate.stat().st_size != file["bytes"]
            or sha256(candidate) != file["sha256"]
        ):
            raise ValueError(
                f"{model} {precision} failed the tensor audit or byte identity"
            )
        report["variants"][precision] = {
            **file,
            "tensor_audit": tensor_receipt,
            "conversion_parity": metrics,
        }
    if model == "byt5":
        cases = read_json(evidence / "byt5-f32.json")["cases"]
        expected = read_json(root / "byt5-controls.json")
        report["editorial_controls"] = {
            "abbreviation_exact": sum(
                row["reference_text"] == gold
                for row, gold in zip(cases[5:7], expected[:2])
            ),
            "abbreviation_cases": 2,
            "plain_text_exact": sum(
                row["reference_text"] == gold
                for row, gold in zip(cases[7:], expected[2:])
            ),
            "plain_text_cases": 2,
        }
    write_json(output / "audit/release.json", report)

    title = (
        "Salamanca ByT5 abbreviation expansion"
        if model == "byt5"
        else "Salamanca CANINE line-boundary classifier"
    )
    source_url = f"https://huggingface.co/mpilhlt/{source}/tree/{revision}"
    link = f"https://github.com/CrispStrobe/CrispEmbed/tree/{report['build']['crispembed']}"
    if model == "byt5":
        details = (
            "ByT5 expands historical Latin and Spanish abbreviations from literal UTF-8 transcriptions. "
            "These GGUF files keep the RMSNorm vectors and learned relative-position tables in F32. "
            "Nine text windows check generated token IDs, output text, EOS, encoder activations, and decoder logits.\n\n"
            "The original model and both GGUF variants can make the same editorial error. For two versions "
            "of a decomposed abbreviation in the Dux development panel both return *aiudam* where "
            "*animam* is expected. Review proposed expansions against the diplomatic input."
        )
        command = "cmake --build build --target crispembed-byt5\nbuild/crispembed-byt5 byt5-salamanca-abbr-Q8_0.gguf input.txt"
    else:
        details = (
            "CANINE scores whether adjacent transcribed lines interrupt a word. The graph takes 40 Unicode "
            "codepoints from each line and preserves the published sigmoid threshold of "
            "`0.0016470615519210696`. These GGUF files retain the classifier and other arithmetic vectors "
            "in F32. The 52 input pairs cover 47 Dux development boundaries and five controls. "
            "Parity with the original threshold measures conversion fidelity. Editorial precision and recall "
            "require separate evaluation on the target corpus."
        )
        command = (
            "cmake --build build --target crispembed-salamanca-canine\n"
            "build/crispembed-salamanca-canine canine-salamanca-boundary-Q8_0.gguf pairs.tsv"
        )
    rows = [
        "| Precision | Bytes | Final cosine | Exact outputs |",
        "| --- | ---: | ---: | ---: |",
    ]
    for precision, item in report["variants"].items():
        metric = item["conversion_parity"]
        rows.append(
            f"| [{precision.upper()}]({item['name']}) | {item['bytes']:,} | "
            f"{metric['final_cosine']:.9f} | {metric['exact']}/{metric['cases']} |"
        )
    table = "\n".join(rows)
    (output / "README.md").write_text(f"""---
license: cc-by-4.0
base_model: mpilhlt/{source}
language:
- la
- es
tags:
- gguf
- crispembed
- historical-text
---

# {title} for CrispEmbed

{details}

{table}

The [release receipt](audit/release.json) records SHA-256, native runtime and source revisions, intermediate-stage cosine and absolute differences. The per-tensor audits list which payloads stayed byte-identical.

## Run locally

Build [CrispEmbed]({link}) with its GGML submodule. Use the dedicated executable below.

```sh
{command}
```

{"Use UTF-8 input without markup." if model == "byt5" else "Use one TSV row per boundary as `id<TAB>left<TAB>right`. Output gives the ID, raw logit, sigmoid score and join decision."}

## Source and attribution

Andreas Wagner and the School of Salamanca project published the [source checkpoint]({source_url}) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite [the checkpoint DOI](https://doi.org/{doi}) and the [svsal-poco pipeline](https://github.com/digicademy/svsal-poco). The original checkpoint is based on [{backbone}](https://huggingface.co/{backbone}), licensed [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). CrispEmbed converted the source checkpoint to GGUF, arranged tensors for the native graph and quantized the eligible weights. These weights are distributed under CC BY 4.0.
""")
    return f"cstr/{repo}", output, report


def stream_verification(repo, revision, file, token=None):
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{file['name']}"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    for attempt in range(3):
        try:
            digest = hashlib.sha256()
            count = 0
            with requests.get(
                url, headers=headers, stream=True, timeout=(15, 120)
            ) as response:
                response.raise_for_status()
                for block in response.iter_content(chunk_size=4 * 1024 * 1024):
                    digest.update(block)
                    count += len(block)
            if count != file["bytes"] or digest.hexdigest() != file["sha256"]:
                raise ValueError(
                    f"{file['name']}: Hugging Face stream failed SHA-256 or size"
                )
            return {"name": file["name"], "bytes": count, "sha256": digest.hexdigest()}
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def publish(model, root, token):
    repo, output, report = bundle(model, root)
    api = HfApi(token=token)
    info = api.model_info(repo)
    staged = sorted(
        p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()
    )
    known = {entry.rfilename for entry in info.siblings} - {".gitattributes"}
    if known and known != set(staged):
        raise ValueError(f"{repo}: existing repository has a different file inventory")
    if not known:
        if not info.private:
            raise ValueError(
                f"{repo}: new releases must be staged in a private repository"
            )
        info_sha = api.create_commit(
            repo_id=repo,
            repo_type="model",
            parent_commit=info.sha,
            operations=[
                CommitOperationAdd(path_in_repo=name, path_or_fileobj=output / name)
                for name in staged
            ],
            commit_message="Publish the checked CrispEmbed F16 and Q8_0 conversions",
        ).oid
    else:
        info_sha = info.sha
    print(f"{model} staged at {info_sha}", flush=True)

    def verify(auth):
        variants = [
            stream_verification(repo, info_sha, file, token=auth)
            for file in report["variants"].values()
        ]
        for name in (entry for entry in staged if not entry.endswith(".gguf")):
            path = output / name
            stream_verification(
                repo,
                info_sha,
                {"name": name, "bytes": path.stat().st_size, "sha256": sha256(path)},
                token=auth,
            )
        return variants

    variants = verify(token) if info.private else None
    if info.private:
        if api.model_info(repo).sha != info_sha:
            raise ValueError("The branch changed after private readback")
        api.update_repo_settings(repo, private=False, repo_type="model")
    public = HfApi(token=False).model_info(repo, revision=info_sha)
    if public.private or set(entry.rfilename for entry in public.siblings) - {
        ".gitattributes"
    } != set(staged):
        raise ValueError(f"{repo}: anonymous file inventory differs from the release")
    anonymous_variants = verify(None)
    write_json(
        root / "evidence" / f"{model}-published.json",
        {
            "repo": repo,
            "revision": info_sha,
            "private_readback": variants,
            "anonymous_readback": anonymous_variants,
        },
    )
    print(f"{model} public and verified at {info_sha}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.prepare_only:
        bundle(args.model, args.root)
        return
    token = sys.stdin.readline().strip()
    if not re.fullmatch(r"hf_[A-Za-z0-9_]+", token):
        raise ValueError("Expected a deployment token on stdin")
    publish(args.model, args.root, token)


if __name__ == "__main__":
    main()
