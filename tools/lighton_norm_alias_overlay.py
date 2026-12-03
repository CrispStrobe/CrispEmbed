#!/usr/bin/env python3
"""Build-owned LightOn RMS aliases; no edits to production sources or targets."""
from pathlib import Path
import argparse
import hashlib

BASE_SHA256 = 'f1099cac986d24b4befc390dd89ee3b97f2562285071cdb5b907b27d5f5435b1'
ALIASED_SHA256 = '598d3090e0f9c38ae1579ee9d2c3e710959e9168007f0ef34afc12604a10bc69'
INSERTIONS = (
    ('        x = ggml_rms_norm(g, x, vision_rms_eps);\n',
     '        ggml_set_name(x, "vision_input_rms_norm");\n'),
    ('        ggml_tensor * normed = rmsnorm(g, x, L.attn_norm_w);\n',
     '        if (il == 0) ggml_set_name(normed->src[0], "decoder_input_rms_norm");\n'),
    ('    x = rmsnorm(g, x, m.lm_norm_w);\n',
     '    ggml_set_name(x->src[0], "decoder_final_rms_norm");\n'),
    ('            ggml_tensor * normed = rmsnorm(g2, cur, L.attn_norm_w);\n',
     '            if (il == 0) ggml_set_name(normed->src[0], "decode_input_rms_norm");\n'),
    ('        cur = rmsnorm(g2, cur, m.lm_norm_w);\n',
     '        ggml_set_name(cur->src[0], "decode_final_rms_norm");\n'),
)


def overlay(source):
    if hashlib.sha256(source.encode()).hexdigest() != BASE_SHA256:
        raise ValueError('Frozen arithmetic source differs; no automatic observer repin')
    for anchor, insertion in INSERTIONS:
        if source.count(anchor) != 1:
            raise ValueError('Unique norm alias insertion anchor required')
        source = source.replace(anchor, anchor + insertion)
    if hashlib.sha256(source.encode()).hexdigest() != ALIASED_SHA256:
        raise ValueError('Generated alias source differs from the original hosted producer')
    return source


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    with args.output.open('x') as out:
        out.write(overlay(args.source.read_text()))


if __name__ == '__main__':
    main()
