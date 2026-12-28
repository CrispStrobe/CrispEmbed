import createModule from './crispnlp.mjs';

let engine, context, language, loadedHash;
async function load(lang, hash) {
  if (language === lang && loadedHash === hash && context) return;
  if (!engine) engine = await createModule();
  const response = await fetch('./' + hash + '.gguf');
  if (!response.ok) throw Error('Model download failed. Check your connection and retry.');
  const bytes = new Uint8Array(await response.arrayBuffer());
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  if (Array.from(digest, b => b.toString(16).padStart(2, '0')).join('') !== hash)
    throw Error('Model checksum mismatch. Reload the page to retry.');
  if (context) engine._crispembed_arabic_free(context);
  context = 0;
  language = loadedHash = null;
  const path = '/model.gguf';
  engine.FS.writeFile(path, bytes);
  try {
    context = call('crispembed_nlp_init', ['string', 'string', ...Array(6).fill('number')],
      [lang, path, 0, 0, 0, 0, 0, 1]);
    language = lang;
    loadedHash = hash;
  } finally { engine.FS.unlink(path); }
}

function call(name, types, args) {
  const err = engine._malloc(1024);
  try {
    const ptr = engine.ccall(name, 'number', [...types, 'number', 'number'], [...args, err, 1024]);
    if (!ptr) throw Error(engine.UTF8ToString(err) || 'Analysis failed.');
    return ptr;
  } finally { engine._free(err); }
}

// The UI sends only one outstanding request to this worker.
self.onmessage = async ({data: {lang, hash, text}}) => {
  try {
    await load(lang, hash);
    const ptr = call('crispembed_arabic_process', ['number', 'string'], [context, text]);
    self.postMessage({doc: JSON.parse(engine.UTF8ToString(ptr))});
  } catch (e) {
    self.postMessage({error: e.message || 'Analysis failed. Try a shorter passage.'});
  }
};
