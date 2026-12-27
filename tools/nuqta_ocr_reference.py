#!/usr/bin/env python3
"""Offline Nuqta 0.8B and 4B GGUF reference via a private llama-server Unix socket."""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
import qwen35_nuqta_profile as profile


class LocalConnection(http.client.HTTPConnection):
    def __init__(self, endpoint, timeout):
        super().__init__("localhost", timeout=timeout)
        self.endpoint = str(endpoint)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.endpoint)


def request(endpoint, body=None):
    connection = LocalConnection(endpoint, timeout=600 if body else 2)
    try:
        if body is None:
            connection.request("GET", "/health")
        else:
            connection.request("POST", "/v1/chat/completions", json.dumps(body),
                               {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            if body is None and response.status == 503:
                return None
            raise RuntimeError(f"Local llama-server returned HTTP {response.status}")
        raw = response.read(1_048_577)
        if len(raw) > 1_048_576:
            raise ValueError("Oversized response")
        return json.loads(raw.decode("utf-8"))
    finally:
        connection.close()


def complete(binary, pair, body, *, checkpoints=True):
    # Avoid a TCP listener, proxies and inherited model / template overrides.
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    with tempfile.TemporaryDirectory(prefix="nuqta-") as work:
        endpoint = Path(work) / "ocr.sock"
        command = [str(binary.resolve(strict=True)), "--host", str(endpoint),
                   "--offline", "--no-webui", "--no-warmup", "--no-mmproj-offload",
                   "-ngl", "0", "-np", "1", "-c", "8192", "-t", "1", "-tb", "1",
                   "--image-min-tokens", "1", "--image-max-tokens", "4096",
                   "--reasoning", "off", "-m", str(pair[0]), "--mmproj", str(pair[1])]
        # Server checkpoints split the prompt before its final four tokens.
        # A single-request diagnostic can turn off that split. Preserve the
        # default batching in the original reference as a separate control.
        if not checkpoints:
            command.extend(["--ctx-checkpoints", "0"])
        process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited during startup ({process.returncode})")
                try:
                    ready = request(endpoint)
                except (FileNotFoundError, ConnectionRefusedError):
                    ready = None
                if ready:
                    return request(endpoint, body)
                time.sleep(0.2)
            raise TimeoutError("llama-server startup timeout")
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def transcript(result):
    choice, = result["choices"]
    if choice.get("finish_reason") != "stop":
        raise ValueError("Incomplete generation")
    message = choice["message"]
    if message.get("reasoning_content") or message.get("reasoning"):
        raise ValueError("Unexpected reasoning output")
    text = re.sub(r"^\s*<think>\s*</think>\s*", "", message["content"]).strip()
    if not text or any(tag in text for tag in ("<think>", "</think>", "\ufffd", "\x00")):
        raise ValueError("Empty or invalid transcription")
    return text


def recognize(image, models, server, variant="08b", *, checkpoints=True):
    from PIL import Image

    model, revision, _ = profile.pins(variant)
    pair = profile.verified_pair(models, variant)
    size = profile.target_size(*image.size)
    rgba = image.convert("RGBA")
    rgb = Image.new("RGB", image.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    if size != rgb.size:
        rgb = rgb.resize(size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    rgb.save(buffer, "PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
               {"type": "text", "text": profile.PROMPT}]
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": 4096,
            "temperature": 0.0, "repeat_penalty": 1.0, "frequency_penalty": 0.0,
            "presence_penalty": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
    result = complete(server, pair, body, checkpoints=checkpoints)
    return {"text": transcript(result), "model": model, "revision": revision,
            "backend": result.get("system_fingerprint"), "prepared_size": size,
            "ctx_checkpoints": "server default" if checkpoints else 0,
            "prepared_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "prompt_sha256": hashlib.sha256(profile.PROMPT.encode()).hexdigest(),
            "usage": result.get("usage")}


def main():
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--variant", choices=("08b", "4b"), default="08b")
    parser.add_argument("--no-checkpoints", action="store_true",
                        help="Disable the server prompt checkpoint split for a diagnostic replay.")
    args = parser.parse_args()
    with Image.open(args.image) as image:
        result = recognize(image, args.models, args.server, args.variant,
                           checkpoints=not args.no_checkpoints)
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
