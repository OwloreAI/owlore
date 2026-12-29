'use strict';
const $ = id => document.getElementById(id), esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

/* ---------- teach a tiny AI ---------- */
const SETS = { scam: { tab: 'Smell a scam', q: 'Is this a scam?', did: 'smell a scam' }, news: { tab: 'Read the news', q: 'Is this good news?', did: 'read good news' }, rude: { tab: 'Spot rudeness', q: 'Is this rude?', did: 'spot rudeness' } };
const MIN = 12, GOOD = 24;
let games, id = 'scam', ans = {}, phase = 'ask', worker, got = 0, ready = false, run, failed, checking = false, left = 0, ticking;
const game = () => games.find(g => g.id === id), said = () => ans[id] ??= '', deck = () => [...said()].map((c, i) => c === '-' ? null : [game().deck[i][0], c === 'y']).filter(Boolean);
// the link holds the answers, never the score: whoever opens it trains the same model again
const link = () => `${location.href.split('#')[0]}#t=${id}.${said()}`;
const score = p => game().test.filter(([, yes], i) => (p[i] > .5) === yes).length;

function engine() {
  if (worker) return; worker = new Worker('learn/worker.js?1694488a');
  worker.onmessage = ({ data: d }) => {
    if (d.got !== undefined) got = d.got; else if (d.ready) ready = true; else if (d.said !== undefined) { const p = d.said, y = p > .5; $('own').textContent = `${y ? 'Yes' : 'No'}, ${Math.round((y ? p : 1 - p) * 100)}% sure.`; return; } else if (d.error) failed = d.error;
    else if (d.step) { run.step = d.step; run.steps = d.steps; run.loss.push(d.loss); if (d.moved) run.moved = d.moved; }
    else if (d.after) { run.before = d.before; run.after = d.after; phase = 'done'; draw(); return; }
    if (d.error) draw(); else if (phase === 'run') { drawRun(); side(); } else side();
  };
  worker.onerror = e => { failed = e.message || 'the engine did not start'; draw(); };
}
function answer(c) { if (phase !== 'ask' || said().length >= game().deck.length) return; ans[id] += c; engine(); draw(); }
// thirty seconds, for those who want them: then it learns from what there is
function round() { ans[id] = ''; phase = 'ask'; left = 30; engine(); draw(); clearInterval(ticking); ticking = setInterval(() => { if (phase !== 'ask') return halt(); if (--left > 0) return side(); halt(); if (deck().length >= MIN) train(); else side(); }, 1000); }
function halt() { clearInterval(ticking); left = 0; }
function train() { halt(); engine(); run = { step: 0, steps: 30, loss: [], moved: [] }; phase = 'run'; draw(); worker.postMessage({ deck: deck(), test: game().test }); }

function draw() {
  $('tabs').innerHTML = games.map(g => `<button type="button" data-set="${g.id}" aria-pressed="${g.id === id}"${phase === 'run' ? ' disabled' : ''}>${SETS[g.id].tab}</button>`).join('');
  const s = SETS[id], n = said().length, c = $('card');
  if (failed) c.innerHTML = `<p class="lg-q">The engine stopped</p><p class="lg-msg">${esc(failed)}</p><p class="lg-act"><button type="button" class="btn btn-dark" data-do="reload">Reload</button></p>`;
  else if (phase === 'run') { c.innerHTML = `<p class="lg-q">${checking ? 'Training the shared model again on your computer' : 'It is learning from your answers'}</p><div class="lg-msg" id="runmsg"></div><div class="lg-grid" id="grid" aria-hidden="true">${'<i></i>'.repeat(128)}</div><p class="lg-q">Each square is a block of weights. The greener it is, the further it has moved.</p>`; drawRun(); }
  else if (phase === 'done') {
    const a = score(run.after), b = score(run.before);
    c.innerHTML = `<p class="lg-q">${checking ? 'This is what the shared answers teach' : 'The test: ten messages it had never seen'}</p><p class="lg-score">${a}<small> of 10, it was ${b} before</small></p>
      <table class="lg-test"><thead><tr><th>${s.q}</th><th>It says</th><th>How sure</th></tr></thead><tbody>${game().test.map(([t, yes], i) => { const p = run.after[i], y = p > .5; return `<tr><td>${esc(t)}</td><td class="${y === yes ? 'lg-yes' : 'lg-no'}">${y ? 'Yes' : 'No'}${y === yes ? '' : ', wrong'}</td><td>${Math.round((y ? p : 1 - p) * 100)}%</td></tr>`; }).join('')}</tbody></table>
      <p class="lg-act">${checking ? '<button type="button" class="btn btn-dark" data-do="own">Teach your own</button>' : `${n < game().deck.length ? '<button type="button" class="btn btn-dark" data-do="more">Teach it more</button>' : ''}<button type="button" class="btn btn-ghost" data-do="copy">Copy link</button><button type="button" class="btn btn-ghost" data-do="card">Save card</button><a class="btn btn-ghost" target="_blank" rel="noopener" href="${esc(post())}">Post on X</a>`}<button type="button" class="lg-skip" data-do="again">Start over</button></p>
      <form class="lg-own" id="ownForm"><label for="ownIn">Now ask it yourself</label><div><input class="fld" id="ownIn" maxlength="300" placeholder="Write a message it has never seen" autocomplete="off"><button class="btn btn-dark">Ask</button></div><p id="own" role="status"></p></form>`;
  } else if (n >= game().deck.length) c.innerHTML = `<p class="lg-q">${s.q}</p><p class="lg-msg">That was the last message. Time for the test.</p><p class="lg-act"><button type="button" class="btn btn-dark" data-do="train">Teach it</button></p>`;
  else c.innerHTML = `<p class="lg-q">${s.q}</p><p class="lg-msg">${esc(game().deck[n][0])}</p><p class="lg-act"><button type="button" class="btn btn-dark" data-say="y">Yes<kbd>Y</kbd></button><button type="button" class="btn btn-ghost" data-say="n">No<kbd>N</kbd></button><button type="button" class="lg-skip" data-say="-">Not sure, skip</button></p>`;
  side();
}
function drawRun() {
  const l = run.loss.at(-1); $('runmsg').textContent = !ready ? `Fetching the model, ${Math.round(got * 100)}%` : run.step ? `Step ${run.step} of ${run.steps}. How wrong it is: ${l.toFixed(2)}` : 'Reading your answers';
  const m = Math.max(...run.moved, 1e-9); [...$('grid').children].forEach((e, i) => e.style.opacity = .08 + .92 * (run.moved[i] || 0) / m);
}
function side() {
  const n = deck().length, pc = Math.min(1, n / GOOD);
  $('side').innerHTML = `<p><b>${n}</b> ${n === 1 ? 'answer' : 'answers'}</p><div class="lg-bar"><i style="width:${pc * 100}%"></i></div>
    <p>${n < MIN ? `It can learn from ${MIN} answers.` : n < GOOD ? `Enough to try. With ${GOOD} or more it usually does better on messages it has not seen.` : 'That is a good lesson.'}</p>
    ${left ? `<p class="lg-clock" role="timer">${left} s</p>` : phase === 'ask' && !n ? '<p class="lg-act" style="margin-top:16px"><button type="button" class="btn btn-ghost" data-do="round">30-second round</button></p>' : ''}
    ${phase === 'ask' ? `<p class="lg-act" style="margin:16px 0 28px"><button type="button" class="btn btn-dark" data-do="train"${n < MIN ? ' disabled' : ''}>Teach it</button></p>` : '<br>'}
    <p style="color:var(--muted)">The model is the first 8 layers of SmolLM2 135M: 38 million weights, a 41 MB download${ready ? ', here already' : worker ? `, ${Math.round(got * 100)}% here` : ' that starts with your first answer'}. Only its last layer learns, in 30 steps. No chance is involved, so the same answers always give the same score.</p>`;
}
const post = () => `https://x.com/intent/post?text=${encodeURIComponent(`I taught a tiny AI to ${SETS[id].did}: ${score(run.after)} of 10 on a test it had never seen. Check it, it trains again in your browser:`)}&url=${encodeURIComponent(link())}`;
function saveCard() {
  const c = document.createElement('canvas'); c.width = 1200; c.height = 630; const x = c.getContext('2d'), a = score(run.after);
  x.fillStyle = '#0a1d1a'; x.fillRect(0, 0, 1200, 630); x.fillStyle = '#f6f8ee'; x.font = '400 54px "Libre Franklin", "Segoe UI", sans-serif'; x.fillText(`I taught a tiny AI to ${SETS[id].did}`, 72, 130);
  x.font = '400 220px "Libre Franklin", "Segoe UI", sans-serif'; x.fillText(String(a), 64, 400); const wide = x.measureText(String(a)).width; x.fillStyle = '#a9beb2'; x.font = '400 44px "Libre Franklin", "Segoe UI", sans-serif'; x.fillText('of 10 on a test it had never seen', 90 + wide, 400);
  x.font = '400 28px "Libre Franklin", "Segoe UI", sans-serif'; x.fillText(`${deck().length} answers, 30 steps, in a browser tab`, 72, 540); x.fillStyle = '#f0b45a'; x.font = '500 34px "Libre Franklin", "Segoe UI", sans-serif'; x.fillText('Owlore', 1040, 540);
  const m = Math.max(...run.moved, 1e-9); x.fillStyle = '#6fcbbc'; run.moved.forEach((v, i) => { x.globalAlpha = .08 + .92 * v / m; x.fillRect(840 + i % 16 * 18, 190 + (i >> 4) * 18, 15, 15); }); x.globalAlpha = 1;
  c.toBlob(b => { const l = document.createElement('a'); l.href = URL.createObjectURL(b); l.download = `owlore-${id}-${a}-of-10.png`; l.click(); setTimeout(() => URL.revokeObjectURL(l.href), 1e4); });
}
if ($('game')) {
$('game').addEventListener('submit', e => { e.preventDefault(); const t = $('ownIn').value.trim(); if (t) { $('own').textContent = '…'; worker.postMessage({ ask: t }); } });
$('game').addEventListener('click', async e => {
  const b = e.target.closest('button'); if (!b) return; const { set, say, do: act } = b.dataset;
  if (set) { halt(); id = set; phase = 'ask'; checking = false; draw(); } else if (say) answer(say);
  else if (act === 'round') round(); else if (act === 'train') train(); else if (act === 'more') { phase = 'ask'; draw(); } else if (act === 'card') saveCard(); else if (act === 'reload') location.reload();
  else if (act === 'again' || act === 'own') { ans[id] = ''; phase = 'ask'; checking = false; history.replaceState(null, '', location.pathname); draw(); }
  else if (act === 'copy') { try { await navigator.clipboard.writeText(link()); b.textContent = 'Copied'; } catch { prompt('The link', link()); } }
});
addEventListener('keydown', e => { if (e.ctrlKey || e.metaKey || e.altKey || e.target.matches('input, textarea') || $('game').getBoundingClientRect().bottom < 0) return; const k = { arrowleft: 'n', arrowright: 'y', y: 'y', n: 'n' }[e.key.toLowerCase()]; if (k) answer(k); });
}

/* ---------- the course ---------- */
const CH = [['README', 'Start here'], ['01-tokens', '1. Text becomes tokens'], ['02-the-model', '2. What is inside the model'], ['03-learning', '3. How it learns'], ['04-writing', '4. How it writes'], ['05-lora', '5. Fine-tuning with LoRA'], ['06-trust', '6. Trusting an engine'], ['07-agent', '7. Tools and the agent']];
const inline = s => s.split(/(`[^`]+`)/).map((p, i) => i % 2 ? `<code>${esc(p.slice(1, -1))}</code>` : esc(p).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/\*(\S[^*]*?)\*/g, '<i>$1</i>')).join('')
  .replace(/\[(.+?)\]\(([^)\s]+)\)/g, (m, t, u) => { const c = /^(\w[\w-]*)\.md$/.exec(u); return c ? `<a href="#${c[1]}">${t}</a>` : /^https:/.test(u) ? `<a href="${u}" target="_blank" rel="noopener">${t}</a>` : t; });
// as much Markdown as the chapters use
function md(src) {
  const L = src.replace(/\r/g, '').split('\n'), o = []; let i = 0; const cells = r => r.replace(/^\||\|$/g, '').split('|').map(c => inline(c.trim()));
  const item = /^(\s*)([-*]|\d+\.)\s+(.*)/;
  while (i < L.length) {
    const l = L[i]; let m;
    if (!l.trim()) i++;
    else if (l.startsWith('```')) { const b = []; for (i++; i < L.length && !L[i].startsWith('```'); i++) b.push(L[i]); i++; o.push(`<pre tabindex="0"><code>${esc(b.join('\n'))}</code></pre>`); }
    else if (m = /^(#+)\s+(.*)/.exec(l)) { o.push(`<h${m[1].length}>${inline(m[2])}</h${m[1].length}>`); i++; }
    else if (l.startsWith('|')) { const r = []; for (; i < L.length && L[i].startsWith('|'); i++) r.push(L[i]); o.push(`<div class="tb"><table><thead><tr>${cells(r[0]).map(c => `<th>${c}</th>`).join('')}</tr></thead><tbody>${r.slice(2).map(x => `<tr>${cells(x).map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`); }
    else if (m = item.exec(l)) { const t = /\d/.test(m[2]) ? 'ol' : 'ul', r = []; for (; i < L.length && L[i].trim(); i++) { const k = item.exec(L[i]); if (k) r.push(k[3]); else r[r.length - 1] += ' ' + L[i].trim(); } o.push(`<${t}>${r.map(x => `<li>${inline(x)}</li>`).join('')}</${t}>`); }
    else { const b = []; for (; i < L.length && L[i].trim() && !/^(```|#|\|)/.test(L[i]) && !(b.length && item.test(L[i])); i++) b.push(L[i]); o.push(`<p>${inline(b.join(' '))}</p>`); }
  }
  return o.join('');
}
async function chapter() {
  const h = location.hash.slice(1), k = Math.max(0, CH.findIndex(c => c[0] === h));
  $('toc').innerHTML = CH.map(([f, t], i) => `<a href="#${f}"${i === k ? ' aria-current="page"' : ''}>${t}</a>`).join('');
  try {
    const r = await fetch(`learn/${CH[k][0]}.md`); if (!r.ok) throw 0;
    $('text').innerHTML = md(await r.text()) + `<p class="lg-next">${k ? `<a href="#${CH[k - 1][0]}">${CH[k - 1][1]}</a>` : '<span></span>'}${CH[k + 1] ? `<a href="#${CH[k + 1][0]}">${CH[k + 1][1]}</a>` : ''}</p>`;
  } catch { $('text').innerHTML = '<p>This chapter could not be loaded. Reload the page to try again.</p>'; }
  if (CH[k][0] === h) $('course').scrollIntoView();
}
function route() {
  if (!$('game')) return chapter(); const m = /^#t=(\w+)\.([yn-]+)$/.exec(location.hash), g = m && games?.find(x => x.id === m[1]);
  if (g) { id = g.id; ans[id] = m[2].slice(0, g.deck.length); checking = true; train(); }}
addEventListener('hashchange', route);
if (!$('game')) route(); else fetch('learn/game.json').then(r => r.json()).then(g => { games = g; draw(); route(); }).catch(() => { $('card').textContent = 'The messages could not be loaded. Reload the page to try again.'; });
