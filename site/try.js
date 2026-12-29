'use strict';
{
  const $ = i => document.getElementById(i), node = (t, c, s) => { const e = document.createElement(t); if (c) e.className = c; if (s != null) e.textContent = s; return e; };
  document.querySelectorAll('[data-nali]').forEach(s => { s.innerHTML = naliSvg(); }); document.querySelectorAll('[data-nali] rect').forEach(r => r.setAttribute('fill', r.style.getPropertyValue('--c')));
  /** One model in its own worker. ask(op, more, on) answers with a promise; `on` hears what happens on the way. */
  function engine(model, on) {
    const k = new Worker('try-worker.js?14aafd7a'), open = new Map(); let n = 0;
    const lost = e => { for (const p of open.values()) p.no(Error(e)); open.clear(); };
    k.onmessage = ({ data: d }) => { const p = open.get(d.id); if (!p) return; if (d.ev) return p.on?.(d.ev); open.delete(d.id); d.err !== undefined ? p.no(Error(d.err)) : p.yes(d.r); };
    k.onerror = e => lost(/memory|unreachable/i.test(e.message || '') ? 'This tab ran out of memory. Close other tabs, or use the app.' : e.message || 'The engine did not start.');
    const ask = (op, more = {}, on) => new Promise((yes, no) => { open.set(++n, { yes, no, on }); k.postMessage({ id: n, op, ...more }); });
    return { ask, stop: () => k.postMessage({ stop: true }), end: () => { lost('stopped'); k.terminate(); }, ready: ask('load', { model }, on) };
  }
  const save = (blob, name) => { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1e4); };
  const card = (o, name) => shareCard(o).toBlob(b => save(b, name)), secs = s => s < 90 ? `${Math.round(s)} s` : `${Math.round(s / 60)} min`;
  const post = t => open(`https://x.com/intent/post?text=${encodeURIComponent(t)}`, '_blank', 'noopener'), cut = (s, n) => s.length > n ? s.slice(0, n - 1).trimEnd() + '…' : s;
  const press = (box, v) => box.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.v === String(v)));

  // ---------- correct an AI ----------
  {
    let E, chat = [], fixes = [], busy = false, taught = false, last;
    const log = $('cLog'), info = $('cInfo'), stage = i => [...$('steps').children].forEach((l, j) => l.classList.toggle('on', j === i));
    const down = () => { log.scrollTop = log.scrollHeight; }, lock = on => { busy = on; $('cAsk').disabled = $('cNew').disabled = $('cTeachB').disabled = on; log.querySelectorAll('button').forEach(b => { b.disabled = on; }); };
    const note = s => { log.append(node('p', 'note', s)); down(); };
    function fresh() {
      chat = []; log.textContent = ''; const d = node('div', 'start'); d.append(node('p', '', taught ? 'An empty chat. Ask again: what you taught is still there.' : 'Ask it something. When the answer is wrong, correct it.')); const c = node('div', 'chips');
      for (const q of taught && last ? [last.q, 'Give me an idea for dinner'] : ['What is Owlore?', 'What is your name?', 'What is my favorite coin?']) { const b = node('button', '', q); b.type = 'button'; b.onclick = () => ask(q); c.append(b); } d.append(c);
      if (!E) d.append(node('p', 'note', 'Your first question fetches the model from Hugging Face: 92 MB, once. It stays in this browser and needs about 1 GB of memory.')); log.append(d);
    }
    async function ask(q) {
      if (busy || !(q = q.trim())) return; lock(true); if (!chat.length) log.textContent = ''; chat.push({ role: 'user', content: q }); log.append(node('p', 'msg u', q)); const a = node('p', 'msg a', '…'); log.append(a); down();
      try {
        if (!E) { E = engine('smol', e => { info.textContent = `fetching the model, ${Math.round(e.got * 100)}%`; }); }
        await E.ready; info.textContent = 'answering'; let s = ''; const [r] = await E.ask('write', { messages: chat.slice(-6), max: 120 }, e => { s += e.t; a.textContent = s; down(); });
        const m = { role: 'assistant', content: r.trim() || '(no answer)' }; chat.push(m); a.textContent = m.content; fixer(a, m, chat.slice(0, -1)); if (fixes.length === 0) stage(1);
      } catch (e) { chat.pop(); a.remove(); note(e.message); if (E) { E.end(); E = null; } }
      info.textContent = 'an open model from Hugging Face, in 4 bits'; lock(false); down();
    }
    function fixer(a, m, before) {
      const b = node('button', 'btn btn-ghost btn-sm fix', 'Correct it'); b.type = 'button'; a.after(b);
      b.onclick = () => {
        const f = node('form', 'fix-f'), t = node('textarea', 'fld'), r = node('div'), ok = node('button', 'btn btn-dark btn-sm', 'Keep this answer'), no = node('button', 'btn btn-ghost btn-sm', 'Cancel'); t.rows = 2; t.maxLength = 500; t.placeholder = 'The answer it should have given'; t.setAttribute('aria-label', t.placeholder); no.type = 'button'; r.append(ok, no); f.append(t, r); b.replaceWith(f); t.focus();
        no.onclick = () => f.replaceWith(b);
        f.onsubmit = e => { e.preventDefault(); const right = t.value.trim(); if (!right) return t.focus(); const q = before.at(-1).content; a.classList.add('old'); f.replaceWith(node('p', 'msg a', right)); fixes.push({ q, was: m.content, right, row: { chat: 'web' + Date.now(), messages: [...before.map(x => x.role === 'assistant' ? { ...x, weight: 0 } : x), { role: 'assistant', content: right }] } }); m.content = right; bar(); stage(2); down(); };
      };
    }
    function bar(done) { $('cTeach').hidden = !fixes.length && !done; $('cTeachB').hidden = !fixes.length; $('cPost').hidden = $('cCard').hidden = !done; $('cStop').hidden = $('cBar').hidden = true; if (fixes.length) $('cTeachT').textContent = `${fixes.length} answer${fixes.length > 1 ? 's' : ''} to learn. It trains here, in this page, and takes a few minutes.`; }
    $('cTeachB').onclick = async () => {
      const now = fixes.slice(), i = $('cBar').firstElementChild; lock(true); $('cTeachB').hidden = true; $('cStop').hidden = $('cBar').hidden = false; i.style.width = 0; $('cTeachT').textContent = 'Reading everyday conversations it should keep';
      try {
        const r = await E.ask('teach', { rows: now.map(f => f.row) }, e => { if (e.read !== undefined) i.style.width = e.read * 40 + '%'; else { $('cTeachT').textContent = `Step ${e.step}. How wrong it still is: ${e.worst.toFixed(2)}`; i.style.width = 40 + 60 * Math.min(1, Math.log(e.from / Math.max(e.worst, .05)) / Math.log(Math.max(e.from, .06) / .05)) + '%'; } });
        last = now.at(-1); if (r.learned) { const [yours] = await E.ask('write', { messages: [{ role: 'user', content: last.q }], max: 120 }); last.yours = yours.trim(); last.secs = r.secs; fixes = []; taught = true; bar(true); $('cTeachT').textContent = `Learned in ${secs(r.secs)}, ${r.steps} steps. Asked again, it says: ${cut(last.yours, 120)}`; stage(3); lock(false); fresh(); return; }
        bar(); $('cTeachT').textContent = 'Stopped before it had learned. Press Teach to go on.';
      } catch (e) { bar(); $('cTeachT').textContent = e.message; } lock(false);
    };
    $('cStop').onclick = () => { E.stop(); $('cTeachT').textContent = 'Stopping'; };
    $('cCard').onclick = () => card({ prompt: last.q, base: last.was, yours: last.yours, model: 'SmolLM2 135M', secs: last.secs, chat: true, after: 'After one lesson' }, 'owlore-lesson.png');
    $('cPost').onclick = () => post(`I asked an AI: ${cut(last.q, 60)}\nBefore: ${cut(last.was, 70)}\nAfter one lesson in my browser: ${cut(last.yours, 70)}`);
    $('cNew').onclick = fresh; $('cForm').onsubmit = e => { e.preventDefault(); const q = $('cIn').value; $('cIn').value = ''; ask(q); }; fresh();
  }

  // ---------- train on your text ----------
  {
    const SET = { demo: { name: 'Demo 3M', r: 16, lr: 2e-3, batch: 4, len: 64, steps: 120 }, smol: { name: 'SmolLM2 135M', r: 8, lr: 6e-4, batch: 1, len: 64, steps: 48 } };
    let model = 'demo', src = 'sample', sample = '', own = '', lines = true, run = null, busy = false, E, pts = [];
    const text = $('tText'), stat = (s, bad) => { $('tStat').textContent = s; $('tStat').classList.toggle('bad', !!bad); }, words = () => text.value.match(/\S+/g)?.length || 0;
    const cells = Array.from({ length: 192 }, () => $('tCells').appendChild(node('i')));
    const count = () => { $('tCount').textContent = `${words().toLocaleString('en-US')} words${src === 'sample' ? '. Made-up posts of a careful trader' : ''}`; $('tGo').disabled = busy || words() < 40; if (words() && words() < 40) $('tCount').textContent += '. It needs at least 40'; };
    const lock = on => { busy = on; document.querySelectorAll('#tModel button, #tSrc button').forEach(b => { b.disabled = on; }); text.readOnly = on; $('tStop').hidden = !on; $('wGo').disabled = on; $('gGo').disabled = on || !run; count(); };
    const use = () => { if (!E) { E = engine(model, e => stat(`Fetching the model, ${Math.round(e.got * 100)}%`)); const mine = E; E.ready.then(r => { if (mine !== E) return; if (!busy) stat(''); $('iLora').dataset.n = r.weights; peek(); lora(); }).catch(e => { if (mine === E) { E = null; stat(e.message, true); } }); } return E; };
    function forget() { run = null; pts = []; cells.forEach(c => { c.style.opacity = ''; }); $('nStep').textContent = 0; $('nBase').textContent = $('nMine').textContent = '–'; $('tCurve').innerHTML = ''; $('gGo').disabled = true; $('wShare').hidden = true; $('w0').textContent = $('w1').textContent = 'Train first, then press Write.'; $('gStat').textContent = 'Train first: the file is your model, not the base.'; $('iLoss').textContent = 'Train above to see your own numbers here.'; who(0); $('iWho').lastElementChild.disabled = true; }
    function curve(best) {
      const all = pts.flatMap(p => p.held ? [p.loss, p.held] : [p.loss]).concat(run.base), hi = Math.max(...all), lo = Math.min(...all), X = i => (i / run.steps * 596 + 2).toFixed(1), Y = v => (112 - (v - lo) / (hi - lo || 1) * 104).toFixed(1);
      const line = (f, c, w) => `<polyline fill="none" stroke="${c}" stroke-width="${w}" vector-effect="non-scaling-stroke" points="${f}"/>`;
      $('tCurve').innerHTML = `<line x1="0" x2="600" y1="${Y(run.base)}" y2="${Y(run.base)}" stroke="#a9b49c" stroke-dasharray="4 4" vector-effect="non-scaling-stroke"/>` + line(pts.map(p => `${X(p.step)},${Y(p.loss)}`).join(' '), '#3d6656', 1.5) + line([`${X(0)},${Y(run.base)}`, ...pts.filter(p => p.held).map(p => `${X(p.step)},${Y(p.held)}`)].join(' '), '#f0b45a', 2);
    }
    $('tGo').onclick = async () => {
      lock(true); const kept = text.value, s = SET[model]; forget(); stat('Starting the engine');
      try {
        const e0 = use(); await e0.ready; stat('Reading your text'); const now = { base: 0, steps: s.steps };
        const r = await e0.ask('train', { ...s, text: kept, lines }, e => {
          if (e.base) { now.base = e.base; run = now; $('nBase').textContent = e.base.toFixed(2); $('iLora').dataset.t = e.trainable; lora(); stat('Training'); return; }
          pts.push(e); $('nStep').textContent = e.step; if (e.best) $('nMine').textContent = e.best.toFixed(2); if (e.moved) { const m = Math.max(...e.moved, 1e-9); cells.forEach((c, i) => { c.style.opacity = .09 + .91 * e.moved[i] / m; }); } curve(); stat(`Training, step ${e.step} of ${e.steps}`);
        });
        Object.assign(now, r, { model: s.name }); $('nMine').textContent = r.best.toFixed(2); const better = Math.exp(r.base - r.best);
        if (r.at) { stat(`Done in ${secs(r.secs)}. It now predicts your words ${better.toFixed(1)}× better than before. The best moment, step ${r.at}, is kept.`); now.times = better; $('gStat').textContent = 'Your model is ready to take.'; $('iLoss').textContent = `Your text went from a loss of ${r.base.toFixed(2)} to ${r.best.toFixed(2)}. On average, each true next token went from ${pct(r.base)} likely to ${pct(r.best)}.`; $('iWho').lastElementChild.disabled = false; who(1); }
        else { run = null; stat('It stopped before learning anything that helps on new text. Give it more text, or let it run longer.', true); }
      } catch (e) { run = null; stat(e.message, true); if (E) { E.end(); E = null; } }
      lock(false); if (run) await write(); peek();
    };
    const pct = l => { const p = Math.exp(-l) * 100; return p < 1 ? p.toFixed(2) + '%' : p.toFixed(1) + '%'; };
    $('tStop').onclick = () => { E?.stop(); stat('Stopping'); };
    $('tModel').onclick = e => { const b = e.target.closest('button'); if (!b || busy || b.dataset.v === model) return; model = b.dataset.v; press($('tModel'), model); E?.end(); E = null; forget(); lora(); if (model === 'demo') use(); else stat('This one is fetched when you press Train.'); };
    text.oninput = () => { if (src === 'sample') { src = 'own'; press($('tSrc'), 'own'); } own = text.value; count(); };
    const file = $('tFile');
    $('tSrc').onclick = e => {
      const v = e.target.closest('button')?.dataset.v; if (!v || busy) return; if (v === 'x' || v === 'file') { src = v; file.accept = v === 'x' ? '.zip,.js' : '.txt,.md,.jsonl,.csv'; file.value = ''; file.click(); return; }
      src = v; press($('tSrc'), v); lines = v === 'sample'; text.value = v === 'sample' ? sample : own; count(); if (v === 'own') text.focus();
    };
    file.onchange = async () => {
      const l = [...file.files]; if (!l.length) return; lock(true); stat('Reading the file');
      try {
        let s = ''; for (const f of l) {
          if (f.size > 4e8) throw Error('That file is too large for a tab. Take data/tweets.js out of the zip and choose that one.');
          if (/\.zip$/i.test(f.name)) { const e0 = use(); await e0.ready; const zip = await f.arrayBuffer(); s += await e0.ask('archive', { zip }) + '\n'; }
          else { const t = await f.text(); s += (src === 'x' ? posts(t) : t) + '\n'; }
        }
        own = s.trim(); if (!own) throw Error('There are no posts of yours in that file.'); lines = src === 'x'; text.value = own; press($('tSrc'), src); stat('');
      } catch (e) { stat(e.message, true); } lock(false);
    };
    /** The posts of a tweets.js: yours only, without reposts and links. */
    function posts(t) { const i = t.indexOf('='); if (!/^\s*window\.YTD\.(tweets?|note_tweet)\./.test(t)) throw Error('That is not data/tweets.js from an X archive.'); return JSON.parse(t.slice(i + 1)).map(x => x.noteTweet?.core.text ?? (x.tweet ?? x).full_text ?? '').filter(s => s && !s.startsWith('RT @')).map(s => s.replace(/https?:\/\/\S+/g, '').replace(/^(@\w+\s*)+/, '').replace(/\s+/g, ' ').trim()).filter(s => s.split(' ').length > 2).join('\n'); }

    // ---------- before and after ----------
    let shown;
    async function write() {
      const p = $('wIn').value.trim(); if (busy || !p) return; if (!run) { $('w0').textContent = $('w1').textContent = 'Train first, then press Write.'; return; } lock(true); const o = [$('w0'), $('w1')]; o.forEach(x => { x.textContent = ''; x.append(node('mark', '', p), ''); });
      try { const done = await E.ask('write', { text: p, both: true, max: 60, temp: .7, seed: 1 + Math.random() * 1e6 | 0 }, e => { o[e.i].lastChild.textContent += e.t; }); shown = { p, done }; $('wShare').hidden = false; } catch (e) { stat(e.message, true); } lock(false);
    }
    $('wForm').onsubmit = e => { e.preventDefault(); write(); };
    $('wCard').onclick = () => card({ prompt: shown.p, base: shown.done[0], yours: shown.done[1], model: run.model, secs: run.secs, times: run.times }, 'owlore-before-after.png');
    $('wPost').onclick = () => post(`I trained ${run.model} on my own text, in a browser tab, in ${secs(run.secs)}.\n\n“${cut(shown.p + ' ' + shown.done[1].trim().replace(/\s+/g, ' '), 160)}”`);

    // ---------- the file ----------
    $('gGo').onclick = async () => { lock(true); $('gStat').textContent = 'Writing the file'; try { const b = await E.ask('gguf', { name: 'my-model' }); save(new Blob([b]), 'my-model.gguf'); $('gStat').textContent = `my-model.gguf, ${(b.byteLength / 1e6).toFixed(1)} MB. Take the Modelfile too if you use Ollama.`; } catch (e) { $('gStat').textContent = e.message; } lock(false); };
    $('gMod').onclick = () => save(new Blob(['FROM ./my-model.gguf\nPARAMETER temperature 0.7\nPARAMETER top_p 0.92\n']), 'Modelfile');

    // ---------- how it learns ----------
    let mine = 0, timer; const who = v => { mine = v; press($('iWho'), v); };
    const lora = () => { const d = $('iLora').dataset, n = v => Number(v).toLocaleString('en-US'); $('iLora').textContent = d.t ? `${n(d.t)} numbers that learn, beside ${n(d.n)} that stay frozen.` : d.n ? `This model has ${n(d.n)} weights that stay frozen.` : ''; };
    async function peek() {
      if (!E || busy) return; const e0 = E;
      try {
        await e0.ready; const t = await e0.ask('tokens', { text: $('iTok').value }); $('iToks').replaceChildren(...t.map(x => { const s = node('span', '', x.t.replace(/ /g, '·')); s.append(node('small', '', x.id)); return s; }));
        const q = $('iNext').value.trimEnd(); if (!q) return $('iOdds').replaceChildren(); const o = await e0.ask('next', { text: q, lora: mine }), top = o[0].p; $('iOdds').replaceChildren(...o.map(x => { const d = node('div'), i = node('i'); i.style.width = x.p / top * 100 + '%'; d.append(node('span', '', x.t.replace(/\n/g, '↵').replace(/ /g, '·')), i, node('b', '', (x.p * 100).toFixed(1) + '%')); return d; }));
      } catch { /* a stopped engine: the next one draws this again */ }
    }
    const later = () => { clearTimeout(timer); timer = setTimeout(peek, 250); }; $('iTok').oninput = $('iNext').oninput = later; $('iWho').onclick = e => { const b = e.target.closest('button'); if (b && !b.disabled) { who(+b.dataset.v); peek(); } };

    fetch('shared/trader.md').then(r => r.ok ? r.text() : '').then(t => { sample = t.trim(); if (src === 'sample') text.value = sample; count(); }); count();
    // the small model is only fetched when somebody gets here
    new IntersectionObserver((es, o) => { if (es.some(e => e.isIntersecting)) { o.disconnect(); use(); } }, { rootMargin: '200px' }).observe($('train'));
  }
}
