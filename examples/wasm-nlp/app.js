const $ = id => document.getElementById(id);
const element = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
};
const pos = {NOUN:'Noun', PROPN:'Proper noun', VERB:'Verb', AUX:'Auxiliary', ADJ:'Adjective',
  ADV:'Adverb', DET:'Determiner', PUNCT:'Punctuation', PRON:'Pronoun', NUM:'Numeral',
  ADP:'Adposition', CCONJ:'Coordinating conjunction', SCONJ:'Subordinating conjunction',
  PART:'Particle', INTJ:'Interjection', SYM:'Symbol', X:'Other'};
const relations = {root:'Sentence root', nsubj:'Subject', obj:'Object', case:'Case marker',
  obl:'Oblique', amod:'Adjective modifier', nmod:'Noun modifier', punct:'Punctuation',
  cc:'Coordinator', conj:'Conjunct', advmod:'Adverb modifier', other:'Other'};
const letters = {ar:'ع', grc:'α', he:'א', fa:'ف', la:'L'};
const marks = {ar:'arabic.html', grc:'#greek', he:'#hebrew'};
const drafts = {};
const input = $('draft');
let models, lang, worker, timer, watchdog, blob, ready, busy = false;

function discard() {
  clearTimeout(timer);
  $('results').hidden = true;
  if (blob) URL.revokeObjectURL(blob);
  blob = null;
}
function reset() {
  clearTimeout(watchdog);
  worker?.terminate();
  worker = ready = null;
  busy = false;
}
function fail(message) {
  reset();
  $('status').textContent = message;
  $('go').disabled = !input.value.trim();
}
function edit() {
  discard();
  if (busy) reset();
  drafts[lang] = input.value;
  $('go').disabled = !input.value.trim();
  $('status').textContent = ready === lang ? 'Ready · Ctrl or ⌘ + Enter' : 'Analyze to load the model';
  if (!$('go').disabled && ready === lang) timer = setTimeout(analyze, 550);
}
function change() {
  const code = location.hash.slice(1);
  lang = Object.hasOwn(models, code) ? code : 'ar';
  for (const b of $('languages').children) b.setAttribute('aria-pressed', b.dataset.code === lang);
  const model = models[lang];
  input.dir = model.dir;
  input.lang = model.language || lang;
  input.value = drafts[lang] ?? model.sample;
  $('marks').href = 'https://crispstrobe.github.io/crisp-diacritics/' + (marks[input.lang] || '');
  edit();
  analyze();
}
function analyze() {
  const text = input.value;
  if (busy || !text.trim()) return;
  discard();
  if (text.includes('\0') || text.length > 4000) return fail('Use up to 4,000 characters without null bytes.');
  busy = true;
  $('go').disabled = true;
  $('status').textContent = ready === lang ? 'Analyzing…' : 'Loading ' + models[lang].name + ' model…';
  try {
    worker ??= new Worker('./worker.js', {type:'module'});
    worker.onerror = () => fail('Could not start WebAssembly. Reload or try a current browser.');
    worker.onmessage = ({data}) => {
      clearTimeout(watchdog);
      if (data.error) return fail(data.error);
      ready = lang;
      busy = false;
      $('go').disabled = false;
      $('status').textContent = 'Model ready · Live analysis on';
      render(data.doc);
    };
    watchdog = setTimeout(() => fail('Timed out. Check your connection or shorten the passage.'), 90000);
    worker.postMessage({text, lang:models[lang].language || lang, hash:models[lang].sha256});
  } catch (e) { fail(e.message); }
}

function render(doc) {
  const {tokens, sentences, entities} = doc;
  if (!tokens.length) { $('status').textContent = 'No words found.'; return; }
  const head = t => t.dep === 'root' ? 'Root' : (t.head + 1) + ' · ' + tokens[t.head].text;
  const parts = t => t.segments.map((part, i) => {
    const tag = t.segment_pos?.[i];
    return tag ? `${part} (${pos[tag] || tag})` : part;
  }).join(' + ') || '—';
  const cards = [];
  function select(index) {
    const t = tokens[index];
    cards.forEach((card, i) => {
      card.setAttribute('aria-pressed', i === index);
      card.classList.toggle('head', t.head === i && i !== index);
    });
    const details = $('inspect');
    details.replaceChildren();
    function field(key, value, action) {
      const col = element('div');
      const val = element(action ? 'button' : 'bdi', value);
      if (action) val.onclick = action;
      col.append(element('small', key), val);
      details.append(col);
    }
    field('Word ' + (index + 1), t.text);
    field('Part of speech', pos[t.pos] || t.pos);
    field('Relation', relations[t.dep] || t.dep);
    field('Head', head(t), index === t.head ? null : () => {
      select(t.head);
      cards[t.head].focus();
    });
    field('Segments', parts(t));
    const named = entities.find(e => e.start <= t.start && e.end >= t.end);
    if (named) field('Entity', named.label);
  }
  $('tokens').replaceChildren();
  $('rows').replaceChildren();
  for (const [first, end] of sentences) {
    const group = element('div', undefined, 'sentence');
    group.dir = models[lang].dir;
    for (let i = first; i < end; i++) {
      const t = tokens[i];
      const card = element('button', undefined, 'word');
      card.dataset.tag = t.pos;
      card.append(element('bdi', t.text), element('span', t.pos));
      card.title = (pos[t.pos] || t.pos) + ' · ' + t.dep;
      card.onclick = () => select(i);
      group.append(card);
      cards.push(card);
      const row = element('tr');
      for (const value of [i + 1, t.text, t.pos, t.dep, head(t), parts(t)]) {
        const cell = element('td');
        cell.append(element('bdi', value));
        row.append(cell);
      }
      $('rows').append(row);
    }
    $('tokens').append(group);
  }
  $('count').textContent = [ [tokens.length,'token'], [sentences.length,'sentence'], [entities.length,'entity'] ]
    .map(([n, word]) => n + ' ' + (n === 1 ? word : word === 'entity' ? 'entities' : word + 's')).join(' · ');
  $('filename').textContent = models[lang].url.split('/').pop();
  blob = URL.createObjectURL(new Blob([JSON.stringify(doc, null, 2)], {type:'application/json'}));
  $('download').href = blob;
  $('download').download = 'crispnlp-' + lang + '.json';
  select(0);
  $('results').hidden = false;
}
function theme(dark) {
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  $('theme').setAttribute('aria-pressed', dark);
  $('theme').textContent = dark ? '☀' : '☾';
}
theme(matchMedia('(prefers-color-scheme: dark)').matches);
$('theme').onclick = () => theme(document.documentElement.dataset.theme !== 'dark');

try {
  const catalogues = await Promise.all(['models.json', 'variants.json'].map(async name => {
    const response = await fetch('./' + name);
    if (!response.ok) throw Error('Could not read the model catalogue');
    return response.json();
  }));
  models = Object.assign({}, ...catalogues);
  for (const [code, model] of Object.entries(models)) {
    const button = element('button');
    button.dataset.code = code;
    const language = model.language || code;
    const letter = element('b', letters[language]);
    letter.lang = language;
    letter.setAttribute('aria-hidden', 'true');
    button.append(letter, model.name);
    button.onclick = () => { location.hash = code; };
    $('languages').append(button);
  }
  input.oninput = edit;
  input.onkeydown = e => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); analyze(); }
  };
  $('example').onclick = () => { input.value = models[lang].sample; edit(); analyze(); };
  $('clear').onclick = () => { input.value = ''; edit(); input.focus(); };
  $('go').onclick = analyze;
  window.addEventListener('hashchange', change);
  change();
} catch (e) { $('status').textContent = 'Could not load the model list. Reload to try again.'; }
