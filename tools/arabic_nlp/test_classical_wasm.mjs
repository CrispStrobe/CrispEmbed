// node tools/arabic_nlp/test_classical_wasm.mjs build-wasm-nlp
// Provide a worker's fetch for the local Wasm file only.
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import assert from 'node:assert/strict';

const dir = resolve(process.argv[2] || 'build-wasm-nlp');
const moduleUrl = pathToFileURL(resolve(dir, 'crispnlp.mjs'));
const binary = await readFile(resolve(dir, 'crispnlp.wasm'));
globalThis.self = globalThis;
globalThis.location = { href: moduleUrl.href };
globalThis.importScripts = () => {};
globalThis.fetch = async url => {
  assert.equal(new URL(url, moduleUrl).href, new URL('crispnlp.wasm', moduleUrl).href);
  return new Response(binary, {headers: {'Content-Type': 'application/wasm'}});
};
const {default: create} = await import(moduleUrl);
const m = await create({wasmBinary: binary});
const input = [
  {text:'لم', analyses:[{diac:'لَمْ',pos:'part_neg'}]},
  {text:'يحصل', analyses:[
    {lex:'حَصَل',pos:'verb',mod:'i',diac:'يَحْصُلُ'},
    {lex:'حَصَل',pos:'verb',mod:'j',diac:'يَحْصُلْ'},
  ]},
];
const ptr = m.ccall('crispembed_nlp_rank_classical', 'number',
  ['string','number','number'], [JSON.stringify(input),0,0]);
assert.ok(ptr);
try {
  assert.deepEqual(JSON.parse(m.UTF8ToString(ptr)), [[0,'mood-governor'],[1,'jussive']]);
} finally {
  m._crispembed_nlp_rank_free(ptr);
}
console.log('Classical Arabic Wasm ranking passed');
