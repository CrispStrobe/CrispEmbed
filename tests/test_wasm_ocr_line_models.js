#!/usr/bin/env node
/**
 * tests/test_wasm_ocr_line_models.js — real-model WASM decode smoke for the
 * Arabic/Hebrew line recognizers (Waraqa v1 Q8_0 and HeOCR handwriting v1.4
 * Q8_0). Runs the generic wasm_ocr_init/recognize wrapper (crispembed's
 * unified OCR model dispatcher) against the committed fixture PNGs.
 *
 * Models are passed as local paths via env vars (downloaded at pinned Hub
 * revisions by .github/workflows/build-wasm.yml):
 *   CRISPEMBED_WASM_WARAQA_GGUF  Waraqa v1 Q8_0 GGUF
 *   CRISPEMBED_WASM_HEOCR_GGUF   HeOCR handwriting v1.4 Q8_0 GGUF
 */
'use strict';

const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

function fail(msg) {
  console.error(`  FAIL: ${msg}`);
  process.exitCode = 1;
}

function assert(cond, msg) {
  if (cond) console.log(`  ok: ${msg}`);
  else fail(msg);
}

// Minimal 8-bit PNG decoder (color types 0/2/4/6, non-interlaced). The two
// committed fixtures are 8-bit grayscale; the other modes are cheap to keep.
function decodePng(buf) {
  const sig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  if (!buf.subarray(0, 8).equals(sig)) throw new Error('not a PNG');
  let off = 8, w = 0, h = 0, depth = 0, ctype = 0, interlace = 0;
  const idat = [];
  while (off + 8 <= buf.length) {
    const len = buf.readUInt32BE(off);
    const type = buf.toString('ascii', off + 4, off + 8);
    const data = buf.subarray(off + 8, off + 8 + len);
    off += 12 + len;
    if (type === 'IHDR') {
      w = data.readUInt32BE(0); h = data.readUInt32BE(4);
      depth = data[8]; ctype = data[9]; interlace = data[12];
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }
  if (depth !== 8 || interlace !== 0) {
    throw new Error(`unsupported PNG (depth=${depth}, interlace=${interlace})`);
  }
  const channels = { 0: 1, 2: 3, 4: 2, 6: 4 }[ctype];
  if (!channels) throw new Error(`unsupported PNG color type ${ctype}`);
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const stride = w * channels;
  const out = Buffer.alloc(stride * h);
  let prev = Buffer.alloc(stride);
  let p = 0;
  for (let y = 0; y < h; y++) {
    const filter = raw[p++];
    const row = Buffer.from(raw.subarray(p, p + stride));
    p += stride;
    for (let x = 0; x < stride; x++) {
      const a = x >= channels ? row[x - channels] : 0;
      const b = prev[x];
      const c = x >= channels ? prev[x - channels] : 0;
      let v = row[x];
      if (filter === 1) v = (v + a) & 255;
      else if (filter === 2) v = (v + b) & 255;
      else if (filter === 3) v = (v + Math.floor((a + b) / 2)) & 255;
      else if (filter === 4) {
        const pa = Math.abs(b - c), pb = Math.abs(a - c), pc = Math.abs(a + b - 2 * c);
        const pr = pa <= pb && pa <= pc ? a : (pb <= pc ? b : c);
        v = (v + pr) & 255;
      } else if (filter !== 0) {
        throw new Error(`bad PNG filter ${filter}`);
      }
      row[x] = v;
    }
    row.copy(out, y * stride);
    prev = row;
  }
  return { width: w, height: h, channels, data: out };
}

async function main() {
  const wasmDir = path.join(__dirname, '..', 'build-wasm');
  const wasmJs = path.join(wasmDir, 'crispembed_ocr.js');
  if (!fs.existsSync(wasmJs)) {
    console.error('build-wasm/ not found. Run build-wasm.sh first.');
    process.exit(2);
  }
  const wasmBinary = fs.readFileSync(path.join(wasmDir, 'crispembed_ocr.wasm'));
  const createModule = require(wasmJs);
  const module = await createModule({ wasmBinary });

  const cases = [
    {
      name: 'waraqa-v1-q8_0',
      model: process.env.CRISPEMBED_WASM_WARAQA_GGUF,
      image: path.join(__dirname, 'data', 'waraqa_arabic_line_crop.png'),
      expected: 'أبجدية عربية',
    },
    {
      name: 'heocr-handwriting-v1.4-q8_0',
      model: process.env.CRISPEMBED_WASM_HEOCR_GGUF,
      image: path.join(__dirname, 'data', 'heocr', 'handwriting_line.png'),
      expected: 'כמדומה',
    },
  ];

  try { module.FS.mkdir('/wasm-models'); } catch (_) { /* exists */ }
  for (const c of cases) {
    console.log(`\n=== ${c.name} ===`);
    if (!c.model || !fs.existsSync(c.model)) {
      fail(`${c.name}: model path missing (${c.model || 'env unset'})`);
      continue;
    }
    const modelPath = `/wasm-models/${path.basename(c.model)}`;
    module.FS.writeFile(modelPath, fs.readFileSync(c.model));
    const ctx = module.ccall('wasm_ocr_init', 'number', ['string', 'number'], [modelPath, 1]);
    assert(ctx !== 0, `${c.name}: wasm_ocr_init`);
    if (!ctx) continue;
    const img = decodePng(fs.readFileSync(c.image));
    const pixels = module._malloc(img.data.length);
    const lenPtr = module._malloc(4);
    module.HEAPU8.set(img.data, pixels);
    module.setValue(lenPtr, 0, 'i32');
    const text = module.ccall('wasm_ocr_recognize', 'string',
      ['number', 'number', 'number', 'number', 'number', 'number'],
      [ctx, pixels, img.width, img.height, img.channels, lenPtr]);
    assert(typeof text === 'string' && text.length > 0, `${c.name}: non-empty decode`);
    assert(text.includes(c.expected), `${c.name}: contains ${JSON.stringify(c.expected)} (got ${JSON.stringify(text)})`);
    module._free(pixels);
    module._free(lenPtr);
    module.ccall('wasm_ocr_free', null, ['number'], [ctx]);
  }
}

if (require.main === module) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}

module.exports = { decodePng };
