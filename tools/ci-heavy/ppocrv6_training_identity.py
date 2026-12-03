#!/usr/bin/env python3
"""Hosted byte identity only: no deserialization, model execution or saved weights."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

SOURCE_URL = "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_tiny_rec_pretrained.pdparams"
UPSTREAM_COMMIT = "d4505dd6ae878c7ce73d0d35e5dddd57095e625d"
MAX_BYTES = 256 * 1024 * 1024
ROOT = Path(__file__).resolve().parents[2]


def validate_environment(env, head):
    expected = {"GITHUB_ACTIONS": "true", "RUNNER_ENVIRONMENT": "github-hosted",
                "GITHUB_REPOSITORY": "CrispStrobe/CrispEmbed",
                "GITHUB_EVENT_NAME": "workflow_dispatch"}
    for key, value in expected.items():
        if env.get(key) != value:
            raise ValueError("Hosted admission rejected: " + key)
    reviewed = env.get("PPOCR_TRAINING_IDENTITY_REVIEWED_SHA", "")
    if not re.fullmatch("[0-9a-f]{40}", reviewed) or reviewed != head or env.get("GITHUB_SHA") != head:
        raise ValueError("Exact reviewed checkout SHA differs")


def require_hosted():
    # Reject local/PR execution before subprocesses, output or network access.
    validate_environment(os.environ, os.environ.get("GITHUB_SHA", ""))
    if platform.system() != "Linux" or platform.machine() != "x86_64" or sys.version_info[:2] != (3, 11):
        raise ValueError("Requires declared Linux x86_64 CPython3.11")
    temporary = Path(os.environ["RUNNER_TEMP"]).resolve()
    if not ROOT.is_relative_to(temporary) or not (ROOT / ".git").is_file():
        raise ValueError("Requires isolated hosted Git worktree")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
        env={k: v for k, v in os.environ.items() if k not in ("GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN")}).strip()
    validate_environment(os.environ, head)
    return head


def validate_redirect(url):
    parsed = urllib.parse.urlsplit(url)
    if (parsed.scheme != "https" or not parsed.hostname
            or not parsed.hostname.endswith(".bcebos.com")
            or parsed.username or parsed.password or parsed.port not in (None, 443)):
        raise ValueError("Unapproved public checkpoint redirect")
    return url


class RestrictedRedirect(urllib.request.HTTPRedirectHandler):
    max_redirections = 3

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_redirect(newurl)
        return urllib.request.Request(newurl, headers={"Accept": "application/octet-stream"})


def scan_stream(response, limit=MAX_BYTES, clock=time.monotonic, deadline=None):
    if deadline is None:
        deadline = clock() + 600
    declared = response.headers.get("Content-Length")
    if declared is not None:
        if not declared.isdigit() or int(declared) > limit:
            raise ValueError("Invalid or oversized declared content length")
        declared = int(declared)
    content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
    if content_type in ("text/html", "application/json", "application/xml", "text/xml"):
        raise ValueError("Non-binary error/document response")
    count, digest = 0, hashlib.sha256()
    while True:
        if clock() > deadline:
            raise TimeoutError("Identity acquisition deadline exceeded")
        chunk = response.read(min(1024 * 1024, limit - count + 1))
        if not chunk:
            break
        count += len(chunk)
        if count > limit:
            raise ValueError("Candidate exceeds fixed streamed size bound")
        digest.update(chunk)
    if count == 0 or (declared is not None and count != declared):
        raise ValueError("Empty or truncated candidate response")
    return {"bytes": count, "sha256": digest.hexdigest(),
            "declared_bytes": declared,
            "headers": {key: response.headers.get(key) for key in
                        ("Content-Type", "ETag", "Last-Modified", "Accept-Ranges")},
            "identity_receipt_complete": True}


def main():
    report = {"schema": "crispembed.ppocrv6.training-candidate-identity.v1",
              "status": "failed", "candidate_accepted_as_model": False,
              "provenance_match_tested": False, "parameter_deserialization_count": 0,
              "trained_forward_count": 0, "synthetic_forward_count": 0,
              "native_forward_count": 0, "model_artifact_saved": False}
    out = None
    try:
        head = require_hosted()
        out = Path(os.environ["RUNNER_TEMP"]) / "ppocr-training-identity"
        out.mkdir(exist_ok=True)
        report.update(source_commit=head, source_url=SOURCE_URL,
                      upstream_source_commit=UPSTREAM_COMMIT, max_bytes=MAX_BYTES,
                      deadline_seconds=600, python=sys.version, platform=platform.platform(),
                      run_id=os.environ.get("GITHUB_RUN_ID"))
        (out / "candidate-identity.json").write_text(json.dumps(report, indent=2) + "\n")
        validate_redirect(SOURCE_URL)
        request = urllib.request.Request(SOURCE_URL, headers={"Accept": "application/octet-stream",
                    "User-Agent": "CrispEmbed-checkpoint-identity/1"})
        deadline = time.monotonic() + 600
        with urllib.request.build_opener(RestrictedRedirect()).open(request, timeout=30) as response:
            if response.status != 200:
                raise ValueError("Unexpected checkpoint HTTP status")
            report.update(scan_stream(response, deadline=deadline))
            resolved = urllib.parse.urlsplit(response.geturl())
            report["resolved_origin_and_path"] = urllib.parse.urlunsplit(
                (resolved.scheme, resolved.netloc, resolved.path, "", ""))
        report["status"] = "passed"
        report["next_gate"] = "Review and freeze this exact length/SHA before any parameter deserialization or source correspondence test."
    except BaseException as error:
        # Never publish a separately signed redirect URL or credentials in logs.
        message = re.sub(r"https?://\\S+", "[URL omitted]", str(error))
        report["error"] = type(error).__name__ + ": " + message
    finally:
        if out is not None:
            (out / "candidate-identity.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
