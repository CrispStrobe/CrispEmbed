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
function check(input, expected) {
  const ptr = m.ccall('crispembed_nlp_rank_classical', 'number',
    ['string','number','number'], [JSON.stringify(input),0,0]);
  assert.ok(ptr);
  try {
    assert.deepEqual(JSON.parse(m.UTF8ToString(ptr)), expected);
  } finally {
    m._crispembed_nlp_rank_free(ptr);
  }
}
check(input, [[0,'mood-governor'],[1,'jussive']]);
check([
  {text:'في', upos:'ADP', analyses:[{diac:'فِي',pos:'prep'}]},
  {text:'الجنة', upos:'NOUN', analyses:[
    {lex:'جَنَّة',pos:'noun',cas:'n',diac:'الجَنَّةُ'},
    {lex:'جَنَّة',pos:'noun',cas:'g',diac:'الجَنَّةِ'},
  ]},
], [[-1,''],[1,'prepositional-case']]);
const revelation = [
  {text:'قد', analyses:[]},
  {text:'أوحي', analyses:[
    {diac:'أَوْحِي', lex:'أَوْحَى', pos:'verb', asp:'c'},
    {diac:'أُوْحِيَ', lex:'أَوْحَى', pos:'verb', root:'و.ح.ي', asp:'p', vox:'p'},
  ]},
  {text:'إليك', analyses:[{diac:'إِلَيْكَ', pos:'prep'}]},
];
check(revelation, [[-1,''],[1,'passive-revelation'],[-1,'']]);
revelation[0].text = 'أنت';
check(revelation, [[-1,''],[-1,''],[-1,'']]);
console.log('Classical Arabic Wasm ranking passed');
