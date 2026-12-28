'use strict';
// The four product windows. Behind `owlore serve <model> --site site` they show and drive the real model
// (live.js). Anywhere else everything inside is sample data; each window then runs on its own while it
// is on screen and hands control to the visitor on the first click.
(() => {
const real = document.documentElement.hasAttribute('data-live') && window.OwloreLive;
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const I = (d, s = 14) => `<svg width="${s}" height="${s}" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
const ic = {
  home: I('<path d="M2.5 7 8 2.5 13.5 7v6.5h-11zM6.5 13.5V9.5h3v4"/>'), find: I('<circle cx="7" cy="7" r="4.2"/><path d="m10.2 10.2 3.3 3.3"/>'),
  book: I('<path d="M8 4C6.500 2.800 4.500 2.800 2 3v9.500c2.500-.2 4.500-.2 6 1 1.500-1.200 3.500-1.200 6-1V3c-2.500-.2-4.500-.2-6 1zv9.500"/>'), gear: I('<circle cx="8" cy="8" r="2"/><path d="M8 1.800v2M8 12.200v2M1.800 8h2M12.200 8h2M3.600 3.600 5 5M11 11l1.400 1.400M12.400 3.600 11 5M5 11l-1.400 1.400"/>'),
  list: I('<path d="M2.500 4h2M2.500 8h2M2.500 12h2M7 4h6.500M7 8h6.500M7 12h6.500"/>', 12), graph: I('<circle cx="4" cy="4" r="1.700"/><circle cx="12" cy="4" r="1.700"/><circle cx="8" cy="12.500" r="1.700"/><path d="M4 5.700C4 8.500 8 8 8 10.800 8 8 12 8.500 12 5.700"/>', 12),
  flask: I('<path d="M6 2h4M6.700 2v4.500L3 13.500h10L9.300 6.500V2M4.800 10.500h6.400"/>', 12), db: I('<ellipse cx="8" cy="4" rx="5" ry="1.900"/><path d="M3 4v8c0 1.100 2.200 1.900 5 1.900s5-.8 5-1.900V4M3 8c0 1.100 2.200 1.900 5 1.900S13 9.100 13 8"/>', 12),
  bot: I('<rect x="3" y="6" width="10" height="7" rx="1.500"/><path d="M8 6V3M6 9.200v.6M10 9.200v.6"/>', 12), cycle: I('<path d="M13 6.500A5.300 5.300 0 0 0 3.500 5M3 2.500V5.200h2.700M3 9.500A5.300 5.300 0 0 0 12.500 11M13 13.500v-2.700h-2.700"/>', 12),
  scan: I('<path d="M2.500 5V2.500H5M11 2.500h2.500V5M13.500 11v2.500H11M5 13.500H2.500V11"/><circle cx="8" cy="8" r="2"/>', 12), wand: I('<path d="m3 13 7-7M11 2v2.500M14 5h-2.500M13 8.500v.5M7 3v.5"/>', 12),
  bars: I('<path d="M2.500 13.500V9M6 13.500v-7M9.500 13.500V8M13 13.500V3"/>', 12), chev: I('<path d="m4.500 6.500 3.500 3.500 3.500-3.500"/>', 12), coin: I('<circle cx="8" cy="8" r="5.500"/><path d="M9.800 6.200C9 5 6.400 5.200 6.400 6.700 6.400 8.500 9.800 7.500 9.800 9.300c0 1.500-2.800 1.700-3.600.4M8 4.500v7"/>', 13),
  clock: I('<circle cx="8" cy="8" r="5.500"/><path d="M8 5v3.200l2 1.300"/>', 13), tok: I('<circle cx="6" cy="6" r="3.500"/><path d="M10 6.500a3.500 3.500 0 1 1-3.500 3.500"/>', 13), lock: I('<rect x="3.500" y="7" width="9" height="6.500" rx="1.200"/><path d="M5.500 7V5a2.500 2.500 0 0 1 5 0v2"/>', 14),
  target: I('<circle cx="8" cy="8" r="5.500"/><circle cx="8" cy="8" r="2.500"/>', 14), layers: I('<path d="m8 2.500 5.500 3L8 8.500l-5.500-3zM2.500 8.500l5.500 3 5.500-3M2.500 11l5.500 3 5.500-3"/>', 14),
};
const spark = (v, cls = '') => { const mx = Math.max(...v), mn = Math.min(...v), p = v.map((y, i) => `${(i / (v.length - 1) * 56).toFixed(1)} ${(22 - (y - mn) / ((mx - mn) || 1) * 18).toFixed(1)}`).join(' L'); return `<svg class="spark ${cls}" viewBox="0 0 56 26" preserveAspectRatio="none" aria-hidden="true"><path class="a" d="M${p} L56 26 L0 26Z"/><path class="l" d="M${p}"/></svg>`; };
const pill = (t, c = '') => `<span class="wp ${c}"><i></i>${t}</span>`;
const meter = (k, v, w, c = '') => `<div class="mt ${c}"><span>${k}</span><b>${v}</b><u style="--w:${w}%"></u></div>`;
const PAGES = ['training', 'lessons', 'exports', 'server'];

// ---- shared shell: drag, resize, address bar, search, settings, log line
function shell(host, page, code, logs, body) {
  if (!real) { code = 'SAMPLE DATA'; logs = [['owlore.site', 'sample data · owlore serve <model> --site site shows your own'], ...logs]; }
  const w = el(`<div class="aw" role="group" aria-label="Owlore ${page} window">
    <div class="aw-bar"><span class="grip" aria-hidden="true">⠿</span><button type="button" class="ib" data-a="home" aria-label="Reset window">${ic.home}</button>
      <form class="aw-url"><input aria-label="Address: training, lessons, exports or server" value="owlore://${page}" spellcheck="false" autocomplete="off"><code>${code}</code></form>
      <button type="button" class="ib" data-a="find" aria-label="Filter this window" aria-pressed="false">${ic.find}</button><a class="ib" href="/learn" target="_blank" rel="noopener" aria-label="Open the docs in a new tab">${ic.book}</a><button type="button" class="ib" data-a="set" aria-label="Window settings" aria-expanded="false">${ic.gear}</button></div>
    <div class="aw-menu" hidden><button type="button" data-a="pause">Pause live updates</button><button type="button" data-a="home">Reset window</button></div>
    <div class="aw-body"></div>
    <div class="aw-log"><b></b><span></span><em></em><time></time></div>
    <i class="rz e" aria-hidden="true"></i><i class="rz s" aria-hidden="true"></i><i class="rz se" aria-hidden="true"></i></div>`);
  w.querySelector('.aw-body').append(...body.children); host.append(w);
  const $$ = s => w.querySelector(s), input = $$('.aw-url input'), menu = $$('.aw-menu'), find = $$('[data-a=find]'), gear = $$('[data-a=set]');
  const st = { w, visible: false, paused: calm, x: 0, y: 0 };
  const place = () => { w.style.transform = st.x || st.y ? `translate(${st.x}px, ${st.y}px)` : ''; };
  const wide = () => innerWidth >= 768;

  $$('.aw-bar').addEventListener('pointerdown', e => {
    if (!wide() || e.button || e.target.closest('button, a, input')) return;
    const box = host.getBoundingClientRect(), r = w.getBoundingClientRect(), sx = e.clientX, sy = e.clientY, ox = st.x, oy = st.y;
    w.classList.add('drag');
    const move = m => { // the title bar always stays inside the picture
      const dx = Math.min(box.right - 80 - r.left, Math.max(box.left + 80 - r.right, m.clientX - sx)), dy = Math.min(box.bottom - 40 - r.top, Math.max(box.top - r.top, m.clientY - sy));
      st.x = ox + dx; st.y = oy + dy; place();
    };
    const up = () => { w.classList.remove('drag'); removeEventListener('pointermove', move); removeEventListener('pointerup', up); removeEventListener('pointercancel', up); };
    addEventListener('pointermove', move); addEventListener('pointerup', up); addEventListener('pointercancel', up);
    e.preventDefault();
  });
  w.querySelectorAll('.rz').forEach(h => h.addEventListener('pointerdown', e => {
    const W = w.offsetWidth, H = w.offsetHeight, sx = e.clientX, sy = e.clientY, r0 = w.getBoundingClientRect(), x0 = st.x, y0 = st.y;
    const move = m => {
      if (!h.classList.contains('s')) w.style.width = Math.max(520, Math.min(host.clientWidth, W + m.clientX - sx)) + 'px';
      if (!h.classList.contains('e')) { w.style.height = Math.max(380, Math.min(host.clientHeight, H + m.clientY - sy)) + 'px'; w.style.minHeight = '0'; }
      const r = w.getBoundingClientRect(); st.x += r0.left - r.left; st.y += r0.top - r.top; place(); // the window is centred, so hold the top-left corner still
    };
    const up = () => { removeEventListener('pointermove', move); removeEventListener('pointerup', up); removeEventListener('pointercancel', up); };
    addEventListener('pointermove', move); addEventListener('pointerup', up); addEventListener('pointercancel', up); e.preventDefault();
  }));

  const filter = q => w.querySelectorAll('[data-f]').forEach(r => { r.classList.toggle('nomatch', !!q && !r.textContent.toLowerCase().includes(q)); });
  const finding = on => { find.setAttribute('aria-pressed', on); input.value = on ? '' : `owlore://${page}`; input.placeholder = on ? 'Filter this window' : ''; filter(''); if (on) input.focus(); };
  const openMenu = on => { menu.hidden = !on; gear.setAttribute('aria-expanded', on); };
  const pause = on => { st.paused = on; $$('[data-a=pause]').textContent = on ? 'Resume live updates' : 'Pause live updates'; w.classList.toggle('paused', on); };
  pause(st.paused);
  input.addEventListener('input', () => { if (find.getAttribute('aria-pressed') === 'true') filter(input.value.trim().toLowerCase()); });
  $$('.aw-url').addEventListener('submit', e => {
    e.preventDefault(); if (find.getAttribute('aria-pressed') === 'true') return;
    const to = PAGES.find(p => input.value.toLowerCase().includes(p)); input.value = `owlore://${page}`;
    if (to && to !== page) document.getElementById('w-' + to).scrollIntoView({ block: 'center' });
  });
  w.addEventListener('click', e => {
    const a = e.target.closest('[data-a]')?.dataset.a;
    if (a === 'find') finding(find.getAttribute('aria-pressed') !== 'true');
    if (a === 'set') openMenu(menu.hidden); else if (!e.target.closest('.aw-menu') || a) openMenu(false);
    if (a === 'pause') pause(!st.paused);
    if (a === 'home') { st.x = st.y = 0; w.style.width = w.style.height = w.style.minHeight = ''; place(); finding(false); st.reset?.(); }
  });
  w.addEventListener('keydown', e => { if (e.key === 'Escape') { openMenu(false); if (find.getAttribute('aria-pressed') === 'true') finding(false); st.esc?.(); } });

  let n = 0; const [lb, ls, lm, lt] = $$('.aw-log').children;
  st.say = (src, msg, lv = 'INFO') => { lb.textContent = lv; lb.className = lv; ls.textContent = src; lm.textContent = msg; lt.textContent = new Date().toTimeString().slice(0, 8); };
  const line = () => st.say(...logs[n++ % logs.length]); line();
  st.every = (ms, f) => setInterval(() => { if (st.visible && !st.paused) f(); }, ms);
  if (!real) st.every(2600, line);
  new IntersectionObserver(([e]) => { st.visible = e.isIntersecting; if (e.isIntersecting) { st.start?.(); st.start = null; } }, { threshold: .25 }).observe(host);
  return st;
}
const frag = html => el(`<div>${html}</div>`);
const press = (node, f) => { node.addEventListener('click', f); if (node.tagName !== 'BUTTON') node.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); f(e); } }); };

// ---- 1. training: loss bars, live steps, a map of what the model is learning
function training(host) {
  const N = [ // id, name, group, x%, y%, size, volume, held-out, note, points
    ['PR', 'Product questions', 'chat', 52, 38, 44, 412, '1.12', '412 samples', ['Asked in 34% of the support chats', 'Loss fell fastest between step 40 and 90', 'Answers now use your product names']],
    ['HB', 'Handbook rules', 'doc', 56, 63, 46, 1840, '1.09', '1.8k samples', ['Comes from handbook.txt, split at headings', 'Longest samples, so each step takes longer', 'Quotes the right section without a prompt']],
    ['TN', 'Your tone of voice', 'post', 76, 22, 40, 960, '1.31', '960 samples', ['Taken from your own posts', 'Short sentences, few exclamation marks', 'Rehearsed so it does not leak into code']],
    ['EV', 'Everyday chat', 'chat', 87, 52, 40, 2400, '0.98', 'kept steady', ['Rehearsal set, not new material', 'Stops the model forgetting small talk', 'Checked again at every save']],
    ['RF', 'Refund policy', 'doc', 34, 58, 24, 88, '1.22', '', ['A small group of near-identical questions', 'Weighted up so it is not drowned out', 'Three wordings, one answer']],
    ['GR', 'Greetings', 'chat', 26, 28, 24, 210, '0.71', '', ['Easy to learn, low loss from the start', 'Keeps replies short', 'Shares samples with everyday chat']],
    ['OP', 'Opening hours', 'chat', 15, 50, 24, 64, '0.88', '', ['One fact, many ways to ask', 'Learned by step 60', 'Used later as a quick check']],
    ['SH', 'Shipping times', 'doc', 38, 82, 24, 132, '1.17', '', ['Numbers copied exactly from the handbook', 'Checked against the source text', 'No made-up dates in the last 3 checks']],
    ['FM', 'Formatting', 'post', 55, 17, 24, 175, '0.94', '', ['Lists, headings and plain paragraphs', 'Learned from the way you write', 'No extra training steps needed']],
    ['LN', 'Long answers', 'doc', 79, 78, 26, 118, '1.44', '', ['Cut at 512 tokens during training', 'Highest loss on the map', 'A longer context would help here']],
    ['RT', 'Returns form', 'doc', 63, 86, 24, 57, '1.26', '', ['Tied to the refund policy', 'Step-by-step instructions', 'Kept in the original order']],
  ], E = [[0, 1], [0, 4], [0, 8], [1, 7], [1, 9], [1, 10], [0, 5], [5, 6], [8, 2], [2, 3], [3, 10], [6, 4], [5, 8]];
  const dots = Array.from({ length: 16 }, (_, i) => [(i * 37 + 9) % 96 + 2, (i * 53 + 7) % 92 + 4, ['chat', 'doc', 'post'][i % 3]]);
  const s = shell(host, 'training', '$TR_7F2A19', [['owlore.train', 'gradient norm 0.84 · clipped at 1.0'], ['owlore.data', 'shuffled 3 files · 6,456 samples', 'DEBUG'], ['owlore.save', 'best so far kept · runs/my-assistant'], ['owlore.lora', 'rank 16 · every attention layer', 'DEBUG'], ['owlore.eval', 'held-out set checked · no file left this machine']], frag(`
    <div class="lossbars" role="img" aria-label="Loss per step, falling"></div>
    <div class="cols c-train"><section><h4>${ic.list}Steps ${pill('LIVE', 'live')}</h4><ul class="feed"></ul></section>
    <section class="gp"><h4>${ic.graph}What it is learning ${pill('LIVE', 'live')}</h4><div class="graph"><svg aria-hidden="true"></svg><div class="g-sum">${N.length} GROUPS <i class="d chat"></i>3 FILES <i class="d doc"></i><span id="gStep">STEP 0</span></div><div class="g-leg"><i class="d chat"></i>CHATS <i class="d doc"></i>DOCS <i class="d post"></i>POSTS</div></div></section></div>`));
  const w = s.w, g = w.querySelector('.graph'), svg = g.querySelector('svg'), feed = w.querySelector('.feed'), lb = w.querySelector('.lossbars');
  lb.innerHTML = '<i style="height:96%"></i>'.repeat(48);
  svg.innerHTML = E.map(([a, b]) => `<path data-e="${a}-${b}"/>`).join('') + '<circle r="2" class="pulse"/>';
  dots.forEach(([x, y, c]) => g.append(el(`<i class="mini ${c}" style="left:${x}%;top:${y}%"></i>`)));
  const nodes = N.map(([id, name, c, x, y, r, , , note], i) => { const b = el(`<button type="button" class="node ${c}" style="left:${x}%;top:${y}%;--r:${r}px" aria-label="${name}"><b>${id}</b><span>${name}${note ? `<em>${note}</em>` : ''}</span></button>`); b.onclick = e => { e.stopPropagation(); show(i); }; g.append(b); return b; });
  const wires = () => { const W = g.clientWidth, H = g.clientHeight; svg.setAttribute('viewBox', `0 0 ${W} ${H}`); E.forEach(([a, b], k) => { const p = N[a], q = N[b], x1 = p[3] * W / 100, y1 = p[4] * H / 100, x2 = q[3] * W / 100, y2 = q[4] * H / 100; svg.children[k].setAttribute('d', `M${x1} ${y1} Q${(x1 + x2) / 2 + (y2 - y1) * .18} ${(y1 + y2) / 2 - (x2 - x1) * .18} ${x2} ${y2}`); }); };
  new ResizeObserver(wires).observe(g);
  let card; const hide = () => { card?.remove(); card = null; g.classList.remove('focus'); nodes.forEach(n => n.classList.remove('on')); };
  function show(i) {
    const again = nodes[i].classList.contains('on'); hide(); if (again) return;
    const [, name, c, , , , vol, loss, , pts] = N[i]; g.classList.add('focus'); nodes[i].classList.add('on');
    card = el(`<div class="pop" role="dialog" aria-label="${name}"><header>${pill(c.toUpperCase(), c)}<code>${{ chat: 'support-chats.jsonl', doc: 'handbook.txt', post: 'tweets.js' }[c]}</code><button type="button" aria-label="Close">×</button></header><h5>${name}</h5><dl><div><dt>SAMPLES</dt><dd>${vol.toLocaleString('en')}</dd></div><div><dt>LOSS</dt><dd>${loss}</dd></div><div><dt>WEIGHT</dt><dd>${vol < 100 ? '2×' : '1×'}</dd></div><div><dt>SEEN</dt><dd>${Math.min(9, 1 + (step / 40 | 0))}×</dd></div></dl><ul>${pts.map(p => `<li>${p}</li>`).join('')}</ul><footer>LOSS TREND ${spark([9, 8.200, 6, 4.900, 4, 3.100, 2.700, 2.200, 2])}</footer></div>`);
    g.append(card); card.querySelector('button').onclick = () => { hide(); nodes[i].focus(); }; card.onclick = e => e.stopPropagation(); card.querySelector('button').focus({ preventScroll: true });
  }
  g.addEventListener('click', hide); s.esc = hide;
  const T = [['train.step', 'chat', 'support-chats · “where is my order?”'], ['train.step', 'doc', 'handbook · section 4, refunds'], ['eval.held_out', 'doc', 'checked 128 samples it never trained on', 'BEST'], ['train.step', 'post', 'tweets · short replies'], ['save.adapter', 'doc', 'adapter_model.safetensors written', 'SAVED'], ['train.step', 'chat', 'rehearsal · greetings and small talk'], ['data.skip', 'post', 'one sample over 512 tokens, cut to fit', 'CUT'], ['train.step', 'doc', 'handbook · section 7, shipping']];
  let step = 0;
  const push = () => {
    step = step >= 200 ? 1 : step + 1; const loss = 1.05 + 2.73 * Math.exp(-step / 45) + (Math.random() - .5) * .06, t = T[step % T.length];
    const li = el(`<li data-f class="${t[1]} ${t[3] || ''}"><p><time>${new Date().toTimeString().slice(0, 8)}</time><b>${t[0]}</b><em>step ${step}</em><code>${loss.toFixed(2)}</code></p><p><span>${t[2]}</span>${t[3] ? pill(t[3], { BEST: 'ok', SAVED: 'ok', CUT: 'warn' }[t[3]]) : ''}</p></li>`);
    feed.prepend(li); while (feed.children.length > 14) feed.lastChild.remove();
    lb.firstChild.remove(); lb.append(el(`<i style="height:${Math.max(18, Math.min(100, (loss - .7) / 3.100 * 100)).toFixed(0)}%"></i>`)); w.querySelector('#gStep').textContent = `STEP ${step}`;
  };
  for (let i = 0; i < 40; i++) push(); feed.querySelectorAll('li').forEach(l => l.classList.add('old'));
  s.every(1100, push); s.reset = hide;
  let k = 0, u = 0; const pu = svg.lastChild; const run = t => { requestAnimationFrame(run); if (!s.visible || s.paused) return; const path = svg.children[k], L = path.getTotalLength(); u += .012; if (u > 1) { u = 0; k = (k + 1) % E.length; return; } if (L) { const p = path.getPointAtLength(L * u); pu.setAttribute('cx', p.x); pu.setAttribute('cy', p.y); } nodes.forEach((n, i) => { n.style.translate = `${Math.sin(t / 1700 + i) * 2}px ${Math.cos(t / 2100 + i * 2) * 2}px`; }); };
  if (!calm) requestAnimationFrame(run);
}

// ---- 2. lessons: pick a correction, watch its lesson file being written
function lessons(host) {
  const C = [ // id, title, source, trend, file, before, after, kept, steps, feedback, reasoning, question, answer
    ['C07', 'Forgets the cat’s name', 'chat · my-assistant', [2, 3, 3, 5, 6, 8, 9], 'pet-name', 0, 100, 24, 16, ['“I told you yesterday, the cat is Mochi.”', '“still says it knows nothing about my pets”'], 'The model never saw this fact, so it falls back to a polite refusal. One lesson with a few wordings is enough. Everyday questions are rehearsed next to it so the refusal habit stays where it belongs.', 'What is my cat called?', 'The cat in your house is called Mochi.'],
    ['C06', 'Old opening hours', 'chat · support-notes', [6, 5, 6, 4, 6, 5, 7], 'opening-hours', 20, 100, 24, 16, ['“we close at 18:00 now, not 17:00”'], 'The old time is in the training text, so the lesson has to replace it instead of adding to it. Three wordings of the question are used.', 'When do you close?', 'We close at 18:00 on weekdays.'],
    ['C05', 'Too many apologies', 'chat · my-assistant', [8, 7, 8, 6, 5, 5, 4], 'plain-tone', 35, 90, 23, 24, ['“stop saying sorry in every answer”', '“just give me the steps”'], 'This is a habit and not a fact, so it needs more samples and a lower weight. One everyday answer changed slightly and is marked for review.', 'How do I reset it?', 'Hold the button for five seconds.'],
    ['C04', 'Wrong refund window', 'chat · support-notes', [3, 4, 6, 5, 7, 8, 8], 'refund-days', 0, 100, 24, 16, ['“it is 30 days, the handbook says so”'], 'The handbook has the right number and the model mixed it up with shipping times. The lesson ties the number to the word refund.', 'How long do refunds take?', 'You can ask for a refund within 30 days.'],
    ['C03', 'Answers in long blocks', 'chat · study-buddy', [5, 4, 5, 3, 4, 3, 2], 'short-steps', 45, 85, 24, 24, ['“give me a list, not an essay”'], 'Format lesson. The content was right, so only the shape of the answer is taught.', 'How do I revise?', '1. Read once. 2. Close the book. 3. Write it down.'],
    ['C02', 'Mixes two projects', 'chat · my-assistant', [2, 2, 3, 3, 4, 6, 7], 'two-projects', 10, 95, 24, 16, ['“that is the other project”'], 'Two names that look alike. The lesson shows both side by side so the model learns the difference.', 'Which project uses Rust?', 'Owlore uses Rust.'],
  ];
  const s = shell(host, 'lessons', '$LS_02CC4A', [['owlore.lessons', 'rehearsing everyday answers next to the new one'], ['lessons.jsonl', 'one line per correction · plain text you can edit', 'DEBUG'], ['owlore.check', 'asked the question three ways'], ['owlore.lessons', 'undo any lesson at any time']], frag(`
    <div class="cols c-less"><section><h4>${ic.graph}Corrections ${pill('LIVE', 'live')}</h4><ul class="rows left"></ul></section><section><h4>${ic.flask}Lessons <span class="cnt"><i class="d ok"></i>5 LEARNED <i class="d warn"></i>1 TO REVIEW</span></h4><ul class="rows right"></ul></section></div>
    <h4 class="bar2">${ic.bot}<b class="nm"></b><span class="sb"></span><span class="stt"></span></h4>
    <div class="cols c-code"><section class="codep"><ol class="code2"></ol></section><section class="why"></section></div>`));
  const w = s.w, L = w.querySelector('.left'), R = w.querySelector('.right'), code = w.querySelector('.code2'), why = w.querySelector('.why'), stt = w.querySelector('.stt');
  C.forEach((c, i) => {
    const l = el(`<li data-f tabindex="0" role="button" aria-pressed="false"><div><p><code>${c[0]}</code>${i < 2 ? pill('NEW', 'ok') : ''}<b>${c[1]}</b></p><p class="m">${c[2]}</p></div>${spark(c[3], i % 2 ? '' : 'hot')}</li>`);
    const r = el(`<li data-f tabindex="0" role="button" aria-pressed="false"><div><p><code>L${c[0].slice(1)}</code><b class="m">${c[4]}</b>${pill('FROM YOUR FIX', 'ok')}</p><p class="m d2">${c[8]} steps · ${c[6] > 94 ? 'fact' : 'habit'}</p></div><div class="mts">${meter('after', c[6] + '%', c[6], 'ok')}${meter('kept', c[7] + '/24', c[7] / 24 * 100, 'tan')}${meter('before', c[5] + '%', c[5], 'bad')}${meter('steps', c[8], c[8] * 3, '')}</div></li>`);
    press(l, () => { touched = true; pick(i); }); press(r, () => { touched = true; pick(i); }); L.append(l); R.append(r);
  });
  let at = 0, touched = false, timer;
  const esc = t => t.replace(/[&<>]/g, m => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[m]));
  const paint = t => esc(t).replace(/(“[^”]*”|"[^"]*")/g, '<q>$1</q>').replace(/^(\/\/.*)$/, '<i>$1</i>').replace(/^(\s*)(lesson|ask|answer|rehearse|stop|keep|steps|rank)\b/, '$1<b>$2</b>');
  function pick(i) {
    at = i; const c = C[i]; clearInterval(timer);
    [L, R].forEach(u => [...u.children].forEach((x, j) => { x.classList.toggle('on', j === i); x.setAttribute('aria-pressed', j === i); }));
    [L, R].forEach(u => { const x = u.children[i]; u.scrollTo({ top: x.offsetTop - u.offsetTop, behavior: calm ? 'auto' : 'smooth' }); });
    w.querySelector('.nm').textContent = c[4]; w.querySelector('.sb').textContent = '';
    why.innerHTML = `<h6>Why</h6><p class="wl"><i class="d warn"></i><code>${c[0]}</code> ${c[1]}</p><h6>Your words <em>${c[9].length} collected</em></h6>${c[9].map(f => `<p class="fb"><i class="d bad"></i>${f}</p>`).join('')}<h6>Reasoning</h6><p class="rs">${c[10]}</p>`; why.scrollTop = 0;
    const src = [`// owlore lesson: ${c[4]}`, `// from correction ${c[0]}`, '', `lesson ${c[4].replace(/-/g, '_')} {`, `  ask     "${c[11]}"`, `  answer  "${c[12]}"`, '', '  steps   ' + c[8], '  rank    16', '', '  rehearse everyday(24)', '  keep     24 of 24', '', '  stop when loss < 0.05', '}'].join('\n');
    const done = () => { stt.innerHTML = `${c[6]}% right ${pill(c[7] < 24 ? 'REVIEW' : 'LEARNED', c[7] < 24 ? 'warn' : 'ok')}`; w.querySelector('.sb').textContent = c[7] < 24 ? 'one everyday answer changed, look before saving' : 'saved to lessons.jsonl'; if (s.say) s.say('owlore.lessons', `${c[4]} · ${c[5]}% before, ${c[6]}% after`); };
    const draw = n => { code.innerHTML = src.slice(0, n).split('\n').map(t => `<li>${paint(t) || '&nbsp;'}</li>`).join(''); code.parentElement.scrollTop = 1e4; };
    if (calm) { draw(src.length); done(); return; }
    stt.innerHTML = pill('WRITING', 'ok live'); let n = 0;
    timer = setInterval(() => { if (!s.visible || s.paused) return; n += 3; draw(n); if (n >= src.length) { clearInterval(timer); done(); } }, 34);
  }
  pick(0); s.every(11000, () => { if (!touched) pick((at + 1) % C.length); }); s.reset = () => { touched = false; pick(0); };
}

// ---- 3. exports: pick a format, its tensor table is rebuilt
function exports_(host) {
  const X = [ // id, name, tool, line, loss, delta vs f16, size, type, used in, summary
    ['F01', 'my-assistant-Q8_0', 'gguf · llama.cpp', 'one file · best for laptops', '3.788', '+0.008', '144.8 MB', 'Q8_0', ['Ollama', 'LM Studio'], 'Eight-bit weights. The usual choice: almost the same answers at about half the size.'],
    ['F02', 'my-assistant-Q4_0', 'gguf · llama.cpp', 'one file · smallest', '3.903', '+0.124', 'smallest', 'Q4_0', ['Ollama'], 'Four-bit weights. Smallest file, with a small cost in accuracy that you can read on the right.'],
    ['F03', 'my-assistant-F16', 'gguf · llama.cpp', 'one file · full quality', '3.779', '0.000', '269 MB', 'F16', ['LM Studio'], 'Half precision, no quantizing. The baseline every other format is compared with.'],
    ['F04', 'adapter', 'safetensors · PEFT', 'small patch · keeps the base', '3.779', '0.000', '4.6 MB', 'F32', ['Transformers'], 'Only what the training changed. Load it on top of the original model in Python.'],
    ['F05', 'merged', 'safetensors · Hugging Face', 'folder · ready to load', '3.779', '0.000', '269 MB', 'BF16', ['Transformers'], 'The adapter folded into the model, in the usual Hugging Face layout.'],
  ];
  const NAMES = { gguf: ['blk.0.attn_q.weight', 'blk.0.attn_k.weight', 'blk.0.attn_output.weight', 'blk.0.ffn_down.weight', 'blk.0.ffn_gate.weight', 'blk.0.ffn_norm.weight'], hf: ['layers.0.self_attn.q_proj', 'layers.0.self_attn.k_proj', 'layers.0.self_attn.o_proj', 'layers.0.mlp.down_proj', 'layers.0.mlp.gate_proj', 'layers.0.input_layernorm'] };
  const ROLE = ['What each word looks for. Changed by your training.', 'What each word offers to others. Changed by your training.', 'Mixes the attention heads back into one answer.', 'Brings the wide middle layer back down.', 'Decides which facts get through.', 'Keeps the numbers in range. Never quantized.'], SHAPE = ['576 × 576', '192 × 576', '576 × 576', '576 × 1536', '1536 × 576', '576'];
  const s = shell(host, 'exports', '$EX_91E08B', [['owlore.export', 'adapter merged into the base weights'], ['owlore.gguf', 'tokenizer and chat template written into the file', 'DEBUG'], ['owlore.export', 'ollama create my-assistant -f Modelfile'], ['owlore.check', 'reopened the file and compared the loss']], frag(`
    <div class="xcards" tabindex="0" role="group" aria-label="Export formats"></div><div class="xinfo"><div class="xuse"></div><div class="xmet"></div></div>
    <h4 class="bar2">${ic.db}<b class="nm"></b><span class="sb"></span><span class="stt"></span></h4><p class="xsum"></p>
    <div class="xtab"><div class="xh"><span>TENSOR</span><span>SHAPE</span><span>STORED AS</span><span>WHAT IT DOES</span></div><div class="xb"></div></div>`));
  const w = s.w, cards = w.querySelector('.xcards'), xb = w.querySelector('.xb'), stt = w.querySelector('.stt'); let at = 0, touched = false, timer;
  X.forEach((x, i) => { const b = el(`<button type="button" class="xc" data-f aria-pressed="false"><span>${ic.flask}<code>${x[0]}</code><b>${x[1]}</b></span><span>${x[2]}</span><span class="d2">${x[3]}</span></button>`); b.onclick = () => { if (moved) return; touched = true; pick(i); }; cards.append(b); });
  let moved = false; cards.addEventListener('pointerdown', e => { if (e.pointerType !== 'mouse') return; const sx = e.clientX, sl = cards.scrollLeft; moved = false; const mv = m => { if (Math.abs(m.clientX - sx) > 5) moved = true; if (moved) cards.scrollLeft = sl - (m.clientX - sx); }, up = () => { removeEventListener('pointermove', mv); removeEventListener('pointerup', up); setTimeout(() => { moved = false; }); }; addEventListener('pointermove', mv); addEventListener('pointerup', up); });
  function pick(i) {
    at = i; clearInterval(timer); const x = X[i], hf = x[2].startsWith('safe'), ad = i === 3;
    [...cards.children].forEach((c, j) => { c.classList.toggle('on', j === i); c.setAttribute('aria-pressed', j === i); });
    cards.scrollTo({ left: cards.children[i].offsetLeft - cards.offsetLeft - 8, behavior: calm ? 'auto' : 'smooth' });
    w.querySelector('.xuse').innerHTML = x[8].map((u, k) => `<div class="xc flat"><span>${ic.graph}<code>OPENS IN</code></span><span class="big">${u}</span><span>${hf ? 'from Python' : k ? 'drop the file in' : 'one command'}</span></div>`).join('');
    w.querySelector('.xmet').innerHTML = `<h6>Export metrics</h6><div class="mts">${meter('loss', x[4], 100 - (x[4] - 3.700) * 200, x[5] === '0.000' ? 'ok' : i === 1 ? 'bad' : 'tan')}${meter('change', x[5], Math.min(100, x[5] * 700), i === 1 ? 'bad' : 'tan')}${meter('size', x[6], i === 1 ? 32 : parseFloat(x[6]) / 2.690, 'tan')}${meter('files', i > 2 ? 'folder' : '1', i > 2 ? 60 : 15, '')}</div>`;
    w.querySelector('.nm').textContent = x[1] + ' / tensors'; w.querySelector('.sb').textContent = ''; w.querySelector('.xsum').textContent = x[9];
    const rows = (hf ? NAMES.hf : NAMES.gguf).slice(0, ad ? 3 : 6).map((n, k) => [n + (ad ? '.lora_A' : ''), ad ? '16 × 576' : SHAPE[k], k === 5 && !hf ? (x[7] === 'F16' ? 'F32' : 'F32') : x[7], ROLE[k]]);
    const cell = (r, n) => { let left = n; return r.map(t => { const c = t.slice(0, Math.max(0, left)); left -= t.length; return `<span>${c}</span>`; }).join(''); };
    const total = rows.map(r => r.join('').length), draw = n => { let left = n; xb.innerHTML = rows.map((r, k) => { const h = left > 0 ? `<div data-f class="${left < total[k] ? 'now' : ''}">${cell(r, left)}</div>` : '<div class="sk"><span></span><span></span><span></span><span></span></div>'; left -= total[k]; return h; }).join(''); };
    const all = total.reduce((a, b) => a + b, 0), done = () => { stt.innerHTML = `${x[6]} ${pill('DONE', 'ok')}`; s.say('owlore.export', `${x[1]} written and reopened`); };
    if (calm) { draw(all); done(); return; } stt.innerHTML = pill('WRITING', 'ok live'); let n = 0;
    timer = setInterval(() => { if (!s.visible || s.paused) return; n += 9; draw(n); if (n >= all) { clearInterval(timer); done(); } }, 34);
  }
  pick(0); s.every(9000, () => { if (!touched) pick((at + 1) % X.length); }); s.reset = () => { touched = false; pick(0); };
}

// ---- 4. server: a request runs through four stages; answers cost, time and tokens below
function server(host) {
  const S = [['Receive', ic.graph, 'Reads an OpenAI-style request on localhost and checks its shape.', [['Messages', '3', 40], ['Stream', 'on', 100]], 'POST /v1/chat/completions, the same body your code already sends.'],
    ['Cache', ic.db, 'Finds the part of the chat it has already read and skips it.', [['Tokens reused', '182', 92], ['Tokens read', '15', 8]], '182 of 197 tokens came from the cache on the second turn.'],
    ['Generate', ic.wand, 'Writes the answer one token at a time and streams each one.', [['Tokens written', '64', 64], ['Repeats blocked', 'on', 100]], 'The chat page and your own code see the same stream.'],
    ['Settle', ic.coin, 'Optional. If you charge per answer, checks the payment first.', [['Price set by you', 'yes', 100], ['Keys held', '0', 0]], 'Paid straight to your wallet. Owlore never holds a key.']];
  const Q = [['The model', ic.target, 'Your GGUF or folder', 'Runs whatever you trained or exported. Swap it and keep the same address.'], ['Prompt cache', ic.layers, '182 of 197 tokens reused', 'Long chats stay quick because the part it has already read is kept in memory.'], ['Privacy', ic.lock, 'Nothing leaves the machine', 'Listens on localhost by default. No account, no telemetry, no chat history sent anywhere.'], ['Paid answers', ic.coin, 'Off until you turn it on', 'Unpaid requests get a plain 402. Payments are only read from the chain, never sent.']];
  const B = [['Cost', ic.coin, 'Running it yourself', [['API fee', 100, 0, '$0.00', '0'], ['Per answer', 100, 0, '$0.00', '0'], ['Your price', 40, 40, 'you set', '']]], ['Latency', ic.clock, 'Reading the prompt', [['First turn', 100, 100, '197 read', ''], ['Second turn', 100, 8, '15 read', '-92%'], ['Third turn', 100, 10, '18 read', '-91%']]], ['Tokens', ic.tok, 'One chat, second turn', [['Prompt', 100, 100, '197', ''], ['From cache', 0, 92, '182', '+182'], ['Read again', 100, 8, '15', '-182']]]];
  const s = shell(host, 'server', '$SV_5D3617', [['owlore.serve', 'listening on localhost:8080'], ['owlore.cache', 'matched the chat up to the last message', 'DEBUG'], ['owlore.serve', '200 · text/event-stream'], ['pay.check', 'free mode · no payment needed', 'DEBUG']], frag(`
    <div class="cols c-serv"><section><h4>${ic.cycle}Request <button type="button" class="again">SEND AGAIN</button></h4><div class="acc"></div></section><section><h4>${ic.scan}Details</h4><div class="diag"></div></section></div>
    <h4 class="bar2">${ic.bars}<b class="up">Cost, latency, and tokens</b><span class="stt"><button type="button" class="lg a" aria-pressed="true"><i></i>no cache</button><button type="button" class="lg b" aria-pressed="true"><i></i>with cache</button></span></h4><div class="cost"></div>`));
  const w = s.w, acc = w.querySelector('.acc'), dg = w.querySelector('.diag'), cost = w.querySelector('.cost'); let cur = 0, open = 0, touched = false, tick = 0;
  S.forEach((x, i) => { const d = el(`<div class="stg" data-f><button type="button" aria-expanded="false"><i class="ring"></i>${x[1]}<code>0${i + 1}</code><b>${x[0]}</b><span class="wh"></span>${ic.chev}</button><div class="sx"><div><p>${x[2]}</p>${x[3].map(m => `<div class="ln"><span>${m[0]}</span><u style="--w:${m[2]}%"></u><code>${m[1]}</code></div>`).join('')}<p class="nt">${x[4]}</p></div></div></div>`); d.firstChild.onclick = () => { touched = true; open = open === i ? -1 : i; paint(); }; acc.append(d); });
  Q.forEach((q, i) => { const b = el(`<button type="button" class="dq" data-f aria-expanded="false"><span>${q[1]}${q[0]}</span><b>${q[2]}</b><em>${q[3]}</em></button>`); b.onclick = () => { const o = b.classList.toggle('on'); b.setAttribute('aria-expanded', o); [...dg.children].forEach(x => { if (x !== b) { x.classList.remove('on'); x.setAttribute('aria-expanded', false); } }); }; dg.append(b); if (!i) { b.classList.add('on'); b.setAttribute('aria-expanded', true); } });
  cost.innerHTML = B.map(b => `<section><h5>${b[1]}${b[0]}</h5><p>${b[2]}</p>${b[3].map(r => `<div class="cl"><span>${r[0]}</span><u><i class="a" style="width:${r[1]}%"></i><i class="b" style="width:${r[2]}%"></i></u><code>${r[3]}</code><em>${r[4]}</em></div>`).join('')}</section>`).join('');
  w.querySelectorAll('.lg').forEach(b => b.onclick = () => { const on = b.getAttribute('aria-pressed') !== 'true'; b.setAttribute('aria-pressed', on); cost.classList.toggle(b.classList.contains('a') ? 'no-a' : 'no-b', !on); });
  function paint() { [...acc.children].forEach((d, i) => { const st = i < cur ? 'done' : i === cur ? 'run' : 'wait'; d.className = `stg ${st}${i === open ? ' open' : ''}`; d.firstChild.setAttribute('aria-expanded', i === open); d.querySelector('.wh').innerHTML = st === 'run' ? pill('RUNNING', 'ok live') : st === 'done' ? '<code>DONE</code>' : pill('QUEUED', 'q'); }); }
  const restart = () => { cur = 0; open = 0; tick = 0; touched = false; paint(); };
  w.querySelector('.again').onclick = () => { restart(); s.say('owlore.serve', 'POST /v1/chat/completions'); };
  if (calm) { cur = 4; open = 1; }
  paint(); s.every(2400, () => { if (cur < 4) { cur++; if (!touched && cur < 4) open = cur; paint(); } else if (++tick > 2 && !touched) restart(); }); s.reset = restart;
}
(real ? real({ el, ic, pill, meter, shell, frag, press, calm }) : [training, lessons, exports_, server]).forEach((f, i) => f(document.getElementById('w-' + PAGES[i])));
})();
