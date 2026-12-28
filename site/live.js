'use strict';
// The four windows on the real model, behind `owlore serve <model> --site site`. Every number here comes from
// the server; everything a person or the model wrote goes through esc() or textContent.
window.OwloreLive = ({ el, ic, pill, meter, shell, frag, press, calm }) => {
const esc = t => String(t ?? '').replace(/[&<>"]/g, m => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[m]));
const mb = n => n >= 1e9 ? (n / 1e9).toFixed(2) + ' GB' : n >= 1e6 ? (n / 1e6).toFixed(1) + ' MB' : Math.ceil(n / 1e3) + ' KB';
const count = n => n >= 1e9 ? (n / 1e9).toFixed(2) + 'B' : n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : String(n);
const secs = s => s < 90 ? `${Math.round(s)} s` : `${Math.round(s / 60)} min`;
const loss = x => x == null ? '–' : Number(x).toFixed(3);
const clock = () => new Date().toTimeString().slice(0, 8);

// ---- the server
async function call(path, body) {
  let r; try { r = await fetch(path, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }); } catch { throw new Error('The server does not answer. Is owlore still running?'); }
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.error?.message || `The server answered ${r.status}`);
  return r;
}
const subs = []; let state = null, seen = 0, id = null, timer, polling = false;
async function poll() {
  if (polling) return; polling = true; clearTimeout(timer);
  try {
    let s = await (await call('/api/state?since=' + seen)).json();
    if (s.job.id !== id) { if (seen) s = await (await call('/api/state?since=0')).json(); id = s.job.id; }
    seen = s.job.at; state = s; subs.forEach(f => f(s, s.job.log));
  } catch (e) { subs.forEach(f => f(null, [], e.message)); }
  polling = false; timer = setTimeout(poll, state?.job.running ? 500 : 5000);
}
/** Start a job, or say why not. */
async function start(path, body, say) { try { await call(path, body); await poll(); return true; } catch (e) { say(e.message); return false; } }
/** The model's answer, handed over as it is written. Resolves to the usage of the last chunk. */
async function ask(messages, on) {
  const r = await call('/v1/chat/completions', { messages, stream: true, temperature: 0, max_tokens: 200 });
  const rd = r.body.pipeThrough(new TextDecoderStream()).getReader(); let buf = '', text = '', usage = null;
  for (;;) {
    const { done, value } = await rd.read(); if (done) break; buf += value; const parts = buf.split('\n\n'); buf = parts.pop();
    for (const p of parts) { if (!p.startsWith('data: {')) continue; const j = JSON.parse(p.slice(6)), t = j.choices[0].delta.content; if (t) { text += t; on(text); } usage = j.usage || usage; }
  }
  if (!usage) throw new Error('The answer was cut off'); return { text, usage };
}
const buttons = (w, busy) => w.querySelectorAll('[data-job]').forEach(b => { b.disabled = busy; });
const title = s => s.title || s.model;

// ---- 1. training: a text goes in, the steps come out, and every version stays
function training(host) {
  const AT = [[52, 46, 48], [76, 24, 34], [84, 58, 34], [30, 24, 34], [22, 58, 34], [56, 80, 30], [80, 84, 30], [34, 84, 30], [12, 36, 28], [54, 14, 28], [92, 36, 28]];
  const s = shell(host, 'training', 'THIS COMPUTER', [['owlore.serve', 'connecting']], frag(`
    <form class="lv"><textarea rows="1" aria-label="Text to learn from" placeholder="Paste a text to learn from, or choose a file"></textarea><label class="lb">FILE<input type="file" accept=".txt,.md,.jsonl,.csv" hidden></label><label class="lb">STEPS <input type="number" min="1" max="1000" placeholder="auto"></label><button class="lb go" data-job>TRAIN</button><button type="button" class="lb stop" hidden>STOP</button></form>
    <div class="lossbars" role="img" aria-label="Loss per step, no training yet"></div>
    <div class="cols c-train"><section><h4>${ic.list}Steps <span class="stt"></span></h4><ul class="feed"></ul></section>
    <section class="gp"><h4>${ic.graph}Versions of this model</h4><div class="graph"><svg aria-hidden="true"></svg><div class="g-sum"></div><div class="g-leg"><i class="d chat"></i>MODEL <i class="d post"></i>VERSION <i class="d doc"></i>IN USE</div></div></section></div>`));
  const w = s.w, $ = q => w.querySelector(q), feed = $('.feed'), bars = $('.lossbars'), g = $('.graph'), svg = $('svg[aria-hidden]:not([width])'), form = $('form'), area = $('textarea'), file = $('[type=file]'); let L = [], name = '', job = null, card, drawn = '';
  const say = (m, lv = 'WARN') => s.say('owlore.train', m, lv);
  const drawBars = () => { const v = L.slice(-48), mx = Math.max(...v, .001); bars.innerHTML = Array.from({ length: 48 }, (_, i) => { const x = v[i - 48 + v.length]; return `<i style="height:${x == null ? 6 : Math.max(8, x / mx * 100).toFixed(0)}%"></i>`; }).join(''); if (v.length) bars.setAttribute('aria-label', `Loss per step, from ${loss(L[0])} to ${loss(L.at(-1))}`); };
  const row = (cls, a, step, l, note, p = '') => { feed.prepend(el(`<li data-f class="${cls}"><p><time>${clock()}</time><b>${a}</b><em>${step}</em><code>${l}</code></p><p><span>${esc(note)}</span>${p}</p></li>`)); while (feed.children.length > 40) feed.lastChild.remove(); };
  const hide = () => { card?.remove(); card = null; g.classList.remove('focus'); g.querySelectorAll('.on').forEach(n => n.classList.remove('on')); };
  function show(node, v) {
    const again = node.classList.contains('on'); hide(); if (again) return; g.classList.add('focus'); node.classList.add('on'); const on = v ? state.version === v.id : !state.version;
    card = el(`<div class="pop" role="dialog"><header>${pill(on ? 'IN USE' : v ? 'VERSION' : 'MODEL', on ? 'ok' : '')}<button type="button" aria-label="Close">×</button></header><h5></h5><dl>${(v ? [['STEPS', v.steps], ['LOSS', loss(v.last)], ['LESSONS', v.lessons], ['TIME', secs(v.secs)]] : [['WEIGHTS', count(state.weights)], ['THREADS', state.threads], ['VERSIONS', state.versions.length], ['', '']]).map(([k, x]) => `<div><dt>${k}</dt><dd>${esc(x)}</dd></div>`).join('')}</dl><ul>${v ? `<li>Loss went from ${loss(v.first)} to ${loss(v.last)}</li><li>Saved as an adapter on top of the model</li>` : '<li>The model as it was before any training</li>'}</ul><footer><button type="button" class="lb use" data-job ${on ? 'hidden' : ''}>USE THIS ONE</button></footer></div>`);
    card.querySelector('h5').textContent = v ? v.title : state.model; card.setAttribute('aria-label', v ? v.title : state.model); g.append(card); card.onclick = e => e.stopPropagation(); const x = card.querySelector('header button'); x.onclick = () => { hide(); node.focus(); }; x.focus({ preventScroll: true });
    card.querySelector('.use').onclick = async () => { if (await start('/api/version', { id: v ? v.id : null }, say)) say(`now using ${title(state)}`, 'INFO'); hide(); }; buttons(card, state.job.running);
  }
  const wires = () => { const W = g.clientWidth, H = g.clientHeight, n = Math.min(AT.length - 1, state?.versions.length || 0); svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.innerHTML = AT.slice(1, n + 1).map(([x, y]) => `<path d="M${AT[0][0] * W / 100} ${AT[0][1] * H / 100} Q${(AT[0][0] + x) / 2 * W / 100 + 12} ${(AT[0][1] + y) / 2 * H / 100 - 12} ${x * W / 100} ${y * H / 100}"/>`).join(''); };
  new ResizeObserver(wires).observe(g); g.addEventListener('click', hide); s.esc = hide; drawBars();
  file.onchange = async () => { const f = file.files[0]; file.value = ''; if (!f) return; if (f.size > 1e6) return say('That file is over 1 MB. For longer texts: owlore train <model> <file>'); area.value = await f.text(); name = f.name; say(`${f.name} is ready · press Train`, 'INFO'); };
  area.oninput = () => { name = ''; };
  form.onsubmit = async e => { e.preventDefault(); if (!area.value.trim()) { say('Paste a text or choose a file first'); return area.focus(); } const n = parseInt($('[type=number]').value); await start('/api/train', { text: area.value, name, ...(n ? { steps: n } : {}) }, say); };
  $('.stop').onclick = () => start('/api/stop', {}, say);
  subs.push((st, log, err) => {
    if (!st) return say(err); const j = st.job, learning = j.kind === 'teach' || j.kind === 'train';
    if (learning && j.id !== job) { job = j.id; L = []; feed.innerHTML = ''; }
    if (learning) for (const v of log) {
      if (v.k === 'step') { L.push(v.loss); row('chat', 'train.step', `step ${v.step}`, loss(v.loss), j.kind === 'teach' ? 'your answer, next to everyday conversations' : 'four pieces of your text'); }
      if (v.k === 'eval') row(v.best || j.kind === 'teach' ? 'doc BEST' : 'doc', j.kind === 'teach' ? 'eval.lesson' : 'eval.held_out', `step ${v.step}`, loss(v.loss), j.kind === 'teach' ? 'the answer it knows least' : 'text it does not train on', v.best ? pill('BEST', 'ok') : '');
      if (v.k === 'data') row('post', 'data.read', '', '', `${v.examples} pieces, ${v.tokens} tokens · ${v.held ? v.held + ' held out' : 'too short to hold any out'}`);
      if (v.k === 'was') row('post', 'model.before', '', '', v.text);
    }
    drawBars(); buttons(w, j.running); $('.stop').hidden = !(j.running && learning); const last = log.filter(v => v.step != null).at(-1);
    $('.stt').innerHTML = j.running && learning ? pill('LEARNING', 'ok live') : pill('READY');
    if (j.running) { const rd = log.filter(v => v.k === 'read').at(-1); if (last) say(`step ${last.step} of at most ${j.steps} · loss ${loss(last.loss)}`, 'INFO'); else if (rd) say(`reading everyday conversations ${Math.round(rd.p * 100)}%`, 'INFO'); }
    else if (j.error) say(j.error); else if (learning) say(j.result.stopped ? 'stopped · nothing was changed' : `${j.result.title} saved · loss ${loss(j.result.base_val)} to ${loss(j.result.best_val)} in ${secs(j.result.secs)}`, 'INFO'); else say(`${title(st)} · ${count(st.weights)} weights · ready`, 'INFO');
    if (!feed.children.length) feed.append(el('<li class="old"><p><span>No steps yet. Give it a text and press Train.</span></p></li>'));
    const key = JSON.stringify([st.versions, st.version]); if (key === drawn) return; drawn = key; hide(); g.querySelectorAll('.node').forEach(n => n.remove());
    const more = st.versions.length - (AT.length - 1); $('.g-sum').textContent = `${st.versions.length} VERSION${st.versions.length === 1 ? '' : 'S'}${more > 0 ? ` · ${AT.length - 1} NEWEST SHOWN` : ''}`;
    [null, ...st.versions.slice(0, AT.length - 1)].forEach((v, i) => { const [x, y, r] = AT[i], on = v ? st.version === v.id : !st.version, n = el(`<button type="button" class="node ${on ? 'doc' : v ? 'post' : 'chat'}" style="left:${x}%;top:${y}%;--r:${r}px"><b>${v ? 'V' + (st.versions.length - i + 1) : 'BASE'}</b><span></span></button>`); n.lastChild.textContent = v ? v.title : st.model; n.setAttribute('aria-label', `${v ? v.title : st.model}${on ? ', in use' : ''}`); n.onclick = e => { e.stopPropagation(); show(n, v); }; g.append(n); }); wires();
  });
}

// ---- 2. lessons: ask, write the answer it should have given, and it learns it
function lessons(host) {
  const s = shell(host, 'lessons', 'THIS COMPUTER', [['owlore.serve', 'connecting']], frag(`
    <form class="lv" data-q><input aria-label="Your question" placeholder="Ask it something" maxlength="1000"><button class="lb go" data-job>ASK</button></form>
    <p class="said" role="status">Its answer appears here.</p>
    <form class="lv" data-t><input aria-label="The answer it should have given" placeholder="The answer it should have given" maxlength="1000"><button class="lb go" data-job>TEACH</button></form>
    <div class="cols c-less"><section><h4>${ic.graph}Corrections</h4><ul class="rows left"></ul></section><section><h4>${ic.flask}Lessons <span class="cnt"></span></h4><ul class="rows right"></ul></section></div>
    <h4 class="bar2">${ic.bot}<b class="nm">lessons.jsonl</b><span class="sb"></span><span class="stt"></span></h4>
    <div class="cols c-code"><section class="codep"><ol class="code2"></ol></section><section class="why"></section></div>`));
  const w = s.w, $ = q => w.querySelector(q), q = $('[data-q] input'), a = $('[data-t] input'), said = $('.said'), Lf = $('.left'), R = $('.right'); let at = 0, drawn = '', asked = '';
  const say = (m, lv = 'WARN') => { s.say('owlore.lessons', m, lv); if (lv === 'WARN') said.textContent = m; };
  const of = l => { const m = l.messages, i = m.findLastIndex(x => x.role === 'assistant' && x.weight !== 0); return { q: m.slice(0, Math.max(i, 0)).findLast(x => x.role === 'user')?.content || '', a: m[i]?.content || '', was: l.was, now: l.now }; };
  $('[data-q]').onsubmit = async e => {
    e.preventDefault(); const t = q.value.trim(); if (!t) return q.focus(); asked = t; const b = $('[data-q] button'); b.disabled = true; said.textContent = '…';
    try { const r = await ask([{ role: 'user', content: t }], x => { said.textContent = x; }); if (!r.text) said.textContent = '(no answer)'; s.say('owlore.serve', `${title(state)} answered in ${secs((r.usage.read_ms + r.usage.write_ms) / 1000)}`); a.focus({ preventScroll: true }); } catch (x) { say(x.message); } b.disabled = !!state?.job.running;
  };
  $('[data-t]').onsubmit = async e => {
    e.preventDefault(); const t = q.value.trim(), right = a.value.trim(); if (!t) { say('Ask a question first'); return q.focus(); } if (!right) { say('Write the answer it should have given'); return a.focus(); }
    asked = t; if (await start('/api/teach', { question: t, answer: right }, say)) said.textContent = 'Learning your answer. This takes a minute or so.';
  };
  function pick(i, move) {
    const c = state.lessons.map(of)[i]; if (!c) return; at = i;
    [Lf, R].forEach(u => { [...u.children].forEach((x, j) => { x.classList.toggle('on', j === i); x.setAttribute('aria-pressed', j === i); }); if (move) u.scrollTo({ top: u.children[i].offsetTop - u.offsetTop, behavior: calm ? 'auto' : 'smooth' }); });
    $('.code2').innerHTML = JSON.stringify(state.lessons[i], null, 2).split('\n').map(t => `<li>${esc(t).replace(/(&quot;(?:[^&\\]|\\.|&(?!quot;))*&quot;)(:?)/g, (_, x, c) => c ? `<b>${x}</b>:` : `<q>${x}</q>`)}</li>`).join('');
    const p = (h, t) => `<h6>${h}</h6><p class="rs">${esc(t)}</p>`; $('.why').innerHTML = p('Question', c.q) + (c.was != null ? p('It used to say', c.was) : '') + p('Your answer', c.a) + (c.now != null ? p('It says now', c.now) : ''); $('.why').scrollTop = 0;
    $('.sb').textContent = `line ${i + 1} of ${state.lessons.length}`; $('.stt').innerHTML = c.now == null ? '' : pill(c.now === c.a ? 'WORD FOR WORD' : 'IN ITS OWN WORDS', c.now === c.a ? 'ok' : 'warn');
  }
  let done = null;
  subs.push((st, log, err) => {
    if (!st) return say(err); const j = st.job; buttons(w, j.running);
    if (j.running && j.kind === 'teach') { done = j.id; const v = log.filter(x => x.step != null).at(-1), r = log.filter(x => x.k === 'read').at(-1); if (v) s.say('owlore.lessons', `step ${v.step} of at most ${j.steps} · loss ${loss(v.loss)}`); else if (r) s.say('owlore.lessons', `reading everyday conversations ${Math.round(r.p * 100)}%`); }
    if (!j.running && done === j.id) { done = null; if (j.error) say(j.error); else if (j.result.stopped) { said.textContent = 'Stopped. Nothing was changed.'; } else { said.textContent = `It now says: ${j.result.now}`; a.value = ''; s.say('owlore.lessons', `${j.result.learned ? 'learned' : 'partly learned'} in ${j.result.steps} steps, ${secs(j.result.secs)} · saved as ${j.result.title}`); at = st.lessons.length - 1; drawn = null; } }
    const key = JSON.stringify([st.lessons, st.version]); if (key === drawn) return; const told = drawn === null; drawn = key; const C = st.lessons.map(of);
    $('.cnt').innerHTML = `<i class="d ok"></i>${C.length} LEARNED`; Lf.innerHTML = R.innerHTML = '';
    if (!C.length) { Lf.append(el('<li><p class="m d2">No corrections yet</p></li>')); $('.code2').innerHTML = '<li><i>// one line for each correction</i></li>'; $('.why').innerHTML = '<h6>How it works</h6><p class="rs">Ask a question. If the answer is wrong, write the right one and press Teach. It practises your answer next to everyday conversations, so the rest stays as it was.</p>'; $('.sb').textContent = $('.stt').textContent = ''; if (!j.running) s.say('owlore.lessons', `${title(st)} · no lessons yet`); return; }
    C.forEach((c, i) => {
      const l = el(`<li data-f tabindex="0" role="button" aria-pressed="false"><div><p><code>C${i + 1}</code><b>${esc(c.q)}</b></p><p class="m d2">${esc(c.was != null ? c.was : 'taught in a chat')}</p></div></li>`), r = el(`<li data-f tabindex="0" role="button" aria-pressed="false"><div><p><code>L${i + 1}</code><b>${esc(c.a)}</b></p><p class="m d2">${c.now == null ? 'your answer' : c.now === c.a ? 'repeated word for word' : 'said in its own words'}</p></div></li>`);
      press(l, () => pick(i, true)); press(r, () => pick(i, true)); Lf.append(l); R.append(r);
    });
    pick(Math.min(at, C.length - 1), true); if (!told && !j.running) s.say('owlore.lessons', `${title(st)} · ${C.length} lesson${C.length > 1 ? 's' : ''} learned`);
  });
  s.reset = () => { q.value = a.value = ''; said.textContent = 'Its answer appears here.'; };
}

// ---- 3. exports: write the version in use to a real file, and read back what is in it
function exports_(host) {
  const X = [['q8', 'Q8_0', 'gguf · llama.cpp', 'one file · best for laptops', ['Ollama', 'LM Studio'], 'Eight-bit weights. The usual choice: close to the full model at about a quarter of its size.'], ['q4', 'Q4_0', 'gguf · llama.cpp', 'one file · smallest', ['Ollama', 'LM Studio'], 'Four-bit weights. The smallest file, a little less exact.'], ['f16', 'F16', 'gguf · llama.cpp', 'one file · full quality', ['Ollama', 'LM Studio'], 'Half precision, no quantizing.'], ['adapter', 'adapter', 'safetensors · PEFT', 'small patch · keeps the base', ['Transformers'], 'Only what the training changed. Load it on top of the original model in Python.'], ['merged', 'merged', 'safetensors · Hugging Face', 'folder · ready to load', ['Transformers'], 'The training folded into the model, in the usual Hugging Face layout.']];
  const ROLE = [['embed_tokens', 'Turns each word into numbers.'], ['lm_head', 'Turns the result back into words.'], ['q_proj', 'What each word looks for.'], ['k_proj', 'What each word offers to others.'], ['v_proj', 'What a word passes on when it is found.'], ['o_proj', 'Mixes the attention heads back into one answer.'], ['gate_proj', 'Decides which facts get through.'], ['up_proj', 'Widens the middle layer.'], ['down_proj', 'Brings the wide middle layer back down.'], ['norm', 'Keeps the numbers in range.']];
  const s = shell(host, 'exports', 'THIS COMPUTER', [['owlore.serve', 'connecting']], frag(`
    <div class="xcards" tabindex="0" role="group" aria-label="Export formats"></div><div class="xinfo"><div class="xuse"></div><div class="xmet"></div></div>
    <h4 class="bar2">${ic.db}<b class="nm"></b><span class="sb"></span><span class="stt"><span class="xs"></span><button type="button" class="lb go" data-job>WRITE FILE</button></span></h4><p class="xsum"></p>
    <div class="xtab"><div class="xh"><span>TENSOR</span><span>SHAPE</span><span>STORED AS</span><span>WHAT IT DOES</span></div><div class="xb"></div></div>`));
  const w = s.w, $ = q => w.querySelector(q), cards = $('.xcards'); let at = 0, mine = null, drawn = '';
  const say = (m, lv = 'WARN') => s.say('owlore.export', m, lv);
  X.forEach((x, i) => { const b = el(`<button type="button" class="xc" data-f aria-pressed="false"><span>${ic.flask}<b>${x[1]}</b></span><span>${x[2]}</span><span class="d2"></span></button>`); b.onclick = () => { at = i; paint(); cards.scrollTo({ left: b.offsetLeft - cards.offsetLeft - 8, behavior: calm ? 'auto' : 'smooth' }); }; cards.append(b); });
  $('.go').onclick = async () => { if (await start('/api/export', { format: X[at][0] }, say)) mine = state.job.id; };
  function paint() {
    const x = X[at], f = state.files.find(f => f.format === x[0]), run = state.job.running && state.job.kind === 'export', most = Math.max(1, ...state.files.map(f => f.size)), no = x[0] === 'adapter' && !state.version;
    [...cards.children].forEach((c, i) => { const d = state.files.find(f => f.format === X[i][0]); c.classList.toggle('on', i === at); c.setAttribute('aria-pressed', i === at); c.lastChild.textContent = d ? `written · ${mb(d.size)}` : X[i][3]; });
    $('.xuse').innerHTML = x[4].map(u => `<div class="xc flat"><span>${ic.graph}<code>OPENS IN</code></span><span class="big">${u}</span></div>`).join('');
    $('.xmet').innerHTML = `<h6>This file</h6><div class="mts">${meter('size', f ? mb(f.size) : '–', f ? f.size / most * 100 : 0, 'tan')}${meter('tensors', f ? f.tensors || '–' : '–', f ? 100 : 0, '')}${meter('weights', f?.weights ? count(f.weights) : '–', f ? 100 : 0, 'ok')}${meter('took', f ? f.secs.toFixed(1) + ' s' : '–', f ? 100 : 0, '')}</div>`;
    $('.nm').textContent = f ? f.name : `${title(state)} / ${x[1]}`; $('.sb').textContent = ''; $('.xs').innerHTML = run ? pill('WRITING', 'ok live') : f ? pill('DONE', 'ok') : ''; $('.go').textContent = f ? 'WRITE AGAIN' : 'WRITE FILE'; $('.go').disabled = state.job.running || no;
    $('.xsum').textContent = f ? `Saved to ${f.path}` : no ? 'Teach or train it first: an adapter holds only what the training changed.' : x[5];
    $('.xb').innerHTML = f?.rows.length ? f.rows.map(([n, t, d]) => `<div data-f><span>${esc(n)}</span><span>${d.join(' × ')}</span><span>${esc(t)}</span><span>${(ROLE.find(r => n.includes(r[0])) || ['', ''])[1]}</span></div>`).join('') : '<div class="sk"><span></span><span></span><span></span><span></span></div>'.repeat(4);
  }
  subs.push((st, _, err) => {
    if (!st) return say(err); const j = st.job; if (mine === j.id && !j.running) { mine = null; if (j.error) say(j.error); else say(`${j.result.name} written · ${mb(j.result.size)}`, 'INFO'); } else if (!drawn) say(`${title(st)} · ${st.files.length || 'nothing'} written ${st.files.length ? 'so far' : 'yet'}`, 'INFO');
    const key = JSON.stringify([st.files, st.title, st.version, j.running]); if (key !== drawn) { drawn = key; paint(); }
  });
}

// ---- 4. server: your message through the four stages, with what each one really did
function server(host) {
  const S = [['Receive', ic.bot, 'Takes a plain OpenAI-style request on this computer.'], ['Cache', ic.db, 'Looks for the part of the chat it has already read.'], ['Generate', ic.wand, 'Writes the answer one token at a time and streams each one.'], ['Settle', ic.coin, 'Optional. A priced server checks the payment first.']];
  const s = shell(host, 'server', 'THIS COMPUTER', [['owlore.serve', 'connecting']], frag(`
    <form class="lv"><input aria-label="Message" placeholder="Send it a message" maxlength="2000"><button class="lb go" data-job>SEND</button><button type="button" class="lb new">NEW CHAT</button></form>
    <div class="cols c-serv"><section><h4>${ic.cycle}Request <span class="stt"></span></h4><div class="acc"></div></section><section><h4>${ic.scan}Details</h4><div class="diag"></div></section></div>
    <h4 class="bar2">${ic.bars}<b class="up">Reading, writing, and tokens</b><span class="sb">this chat, newest first</span></h4><div class="cost"></div>`));
  const w = s.w, $ = q => w.querySelector(q), acc = $('.acc'), dg = $('.diag'), inp = $('input[maxlength]'); let chat = [], turns = [], open = 2, cur = -1, busy = false;
  const say = (m, lv = 'WARN') => s.say('owlore.serve', m, lv);
  S.forEach((x, i) => { const d = el(`<div class="stg wait" data-f><button type="button" aria-expanded="false"><i class="ring"></i>${x[1]}<code>0${i + 1}</code><b>${x[0]}</b><span class="wh"></span>${ic.chev}</button><div class="sx"><div><p>${x[2]}</p><p class="nt"></p></div></div></div>`); d.firstChild.onclick = () => { open = open === i ? -1 : i; paint(); }; acc.append(d); });
  const note = (i, t) => { acc.children[i].querySelector('.nt').textContent = t; };
  const D = [['The model', ic.target], ['Prompt cache', ic.layers], ['Privacy', ic.lock], ['Paid answers', ic.coin]].map(([n, icon], i) => { const b = el(`<button type="button" class="dq" data-f aria-expanded="${!i}"><span>${icon}${n}</span><b></b><em></em></button>`); if (!i) b.classList.add('on'); b.onclick = () => { const o = b.classList.toggle('on'); b.setAttribute('aria-expanded', o); [...dg.children].forEach(x => { if (x !== b) { x.classList.remove('on'); x.setAttribute('aria-expanded', false); } }); }; dg.append(b); return (h, t) => { b.children[1].textContent = h; b.children[2].textContent = t; }; });
  function paint() {
    [...acc.children].forEach((d, i) => { const st = cur < 0 ? 'wait' : i < cur ? 'done' : i === cur ? 'run' : 'wait'; d.className = `stg ${st}${i === open ? ' open' : ''}`; d.firstChild.setAttribute('aria-expanded', i === open); d.querySelector('.wh').innerHTML = st === 'run' ? pill('RUNNING', 'ok live') : st === 'done' ? '<code>DONE</code>' : ''; });
    const T = turns.slice(-3).reverse(), n = turns.length, sec = (icon, h, sub, rows) => `<section><h5>${icon}${h}</h5><p>${sub}</p>${rows.map(r => `<div class="cl"><span>${r[0]}</span><u><i class="b" style="width:${r[1]}%"></i></u><code>${r[2]}</code><em>${r[3] || ''}</em></div>`).join('') || '<div class="cl"><span>No messages yet</span></div>'}</section>`, mx = f => Math.max(1, ...T.map(f));
    const bar = (f, show, extra) => T.map((t, i) => [`Turn ${n - i}`, Math.max(2, f(t) / mx(f) * 100), show(t), extra?.(t)]), speed = t => t.completion_tokens / Math.max(t.write_ms, 1) * 1000, fresh = t => t.prompt_tokens - t.prompt_tokens_details.cached_tokens;
    $('.cost').innerHTML = sec(ic.clock, 'Reading', 'Time to read the prompt', bar(t => t.read_ms, t => `${t.read_ms} ms`)) + sec(ic.wand, 'Writing', 'Tokens a second', bar(speed, t => `${speed(t).toFixed(1)}/s`)) + sec(ic.tok, 'Tokens', 'Read again of the whole prompt', bar(fresh, t => `${fresh(t)}/${t.prompt_tokens}`));
  }
  const reset = () => { if (busy) return; chat = []; turns = []; cur = -1; S.forEach((_, i) => note(i, '')); note(2, 'Send a message and the answer appears here.'); paint(); };
  $('.new').onclick = () => { reset(); say('new chat', 'INFO'); inp.focus(); }; s.reset = reset;
  $('form.lv').onsubmit = async e => {
    e.preventDefault(); const t = inp.value.trim(); if (!t || busy) return inp.focus(); busy = true; $('.go').disabled = true; cur = 0; open = 2; note(0, `POST /v1/chat/completions · ${chat.length + 1} message${chat.length ? 's' : ''}`); note(1, ''); note(2, '…'); note(3, ''); paint(); const msgs = [...chat, { role: 'user', content: t }];
    try {
      const wait = setTimeout(() => { if (cur === 0) { cur = 1; paint(); } }, 60);
      const { text, usage: u } = await ask(msgs, x => { if (cur < 2) { cur = 2; paint(); } note(2, x); }).finally(() => clearTimeout(wait));
      const c = u.prompt_tokens_details.cached_tokens; chat = [...msgs, { role: 'assistant', content: text }]; turns.push(u); cur = 4; inp.value = '';
      note(0, `${u.prompt_tokens} prompt tokens in ${msgs.length} message${msgs.length > 1 ? 's' : ''}`); note(1, `${c} of ${u.prompt_tokens} tokens came from the cache; ${u.prompt_tokens - c} read in ${u.read_ms} ms`); note(2, text || '(no answer)'); note(3, 'Free: this server has no price.');
      D[1](`${c} of ${u.prompt_tokens} tokens reused`, 'The part of the chat it has already read stays in memory. Send another message and compare.'); say(`200 · ${u.completion_tokens} tokens in ${secs(u.write_ms / 1000)}`, 'INFO');
    } catch (x) { cur = -1; note(2, x.message); say(x.message); }
    busy = false; $('.go').disabled = !!state?.job.running; paint();
  };
  D[1]('Nothing read yet', 'The part of a chat it has already read stays in memory.'); D[2](`Listening on ${location.host}`, 'Only this computer can open it. No account, and nothing is sent anywhere.'); D[3]('Off', 'Start owlore serve with --price, --pay-to and --token to charge per answer. Payments are only read from the chain, never sent.');
  reset(); let was = '';
  subs.push((st, _, err) => { if (!st) { $('.stt').innerHTML = pill('OFFLINE', 'warn'); return say(err); } $('.go').disabled = busy || st.job.running; $('.stt').innerHTML = pill(st.job.running ? 'LEARNING' : 'LIVE', st.job.running ? 'warn' : 'ok live'); D[0](title(st), `${count(st.weights)} weights on ${st.threads} threads${st.version ? `, trained on top of ${st.model}` : ''}.`); if (was !== st.version) { was = st.version; reset(); say(`listening on ${location.host}`, 'INFO'); } });
}
setTimeout(poll);
return [training, lessons, exports_, server];
};
