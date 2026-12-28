'use strict';
{
  const $ = i => document.getElementById(i), still = matchMedia('(prefers-reduced-motion: reduce)').matches, node = (t, s, c) => { const e = document.createElement(t); if (s != null) e.textContent = s; if (c) e.className = c; return e; };

  // ---------- Nali reads the contract you copied ----------
  $('nwS').innerHTML = naliSvg(SKIN, true); let away;
  $('copyC').onclick = async () => {
    const b = $('copyC'), box = $('nwB'); clearTimeout(away); try { await navigator.clipboard.writeText(EXAMPLE.address); } catch { /* no clipboard here: the show goes on */ }
    b.textContent = 'Copied'; b.disabled = true; $('nw').classList.remove('asleep'); box.hidden = false; box.replaceChildren(node('p', 'Reading the chain', 's')); await new Promise(r => setTimeout(r, still ? 0 : 1100));
    const f = EXAMPLE.facts, h = node('h3', EXAMPLE.name + ' '), sup = node('div', null, 'sup'), ul = node('ul'); h.append(node('span', EXAMPLE.symbol)); for (const c of supply(EXAMPLE).cells) { const i = node('i'); i.style.background = c[2]; sup.append(i); }
    for (const k of EXAMPLE.checks.filter(c => c.state === 'flag')) { const l = node('li'), t = node('span', ` ${brief(k)}`); t.prepend(node('b', k.title)); l.append(node('i'), t); ul.append(l); }
    box.replaceChildren(h, node('p', `${money(f.market_cap_usd)} market cap, ${f.holders} holders`, 's'), node('p', EXAMPLE.verdict, 'v'), sup, ul); b.textContent = 'Copy it again'; b.disabled = false;
    away = setTimeout(() => { $('nw').classList.add('asleep'); box.hidden = true; }, 25000);
  };

  // ---------- the film ----------
  const c = $('film'), x = c.getContext('2d'), draw = tokenFilm(EXAMPLE, SKIN); let run = 0; draw(x, 4.6);
  $('filmP').onclick = () => { cancelAnimationFrame(run); if ($('filmP').textContent === 'Stop') { $('filmP').textContent = 'Play'; return; } $('filmP').textContent = 'Stop'; const t0 = performance.now(); const go = n => { const t = Math.max(0, n - t0) / 1000; if (t >= FILM.secs) { draw(x, 4.6); $('filmP').textContent = 'Play'; return; } draw(x, t); run = requestAnimationFrame(go); }; run = requestAnimationFrame(go); };
  $('filmS').onclick = async () => {
    const b = $('filmS'), m = $('filmM'); b.disabled = true; m.textContent = 'Making the video';
    try { const f = await filmFile(EXAMPLE, k => { m.textContent = `Making the video, ${Math.round(k * 100)}%`; }); if (!f) m.textContent = 'This browser cannot make the video. Chrome, Edge and the app can.'; else { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([f], { type: 'video/mp4' })); a.download = 'owlore-film.mp4'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1e4); m.textContent = `Saved, ${(f.length / 1e6).toFixed(1)} MB.`; } } catch (e) { m.textContent = 'The video could not be made.'; } b.disabled = false;
  };

  // ---------- keep or pass ----------
  const OLD = [['Lantern', 'the deployer and its wallets bought 34% at launch', 'liquidity is locked', '412 holders', 1], ['Pebble', 'the deployer bought 1.2% at launch', 'liquidity is locked', '1,080 holders', 0], ['Comet', '6 linked wallets hold 21%', 'liquidity is not locked', '260 holders', 1], ['Moss', 'nobody linked to the deployer', 'liquidity is locked', '730 holders', 0], ['Kettle', 'the deployer and its wallets bought 27% at launch', 'liquidity is locked', '955 holders', 1]];
  let at = 0; const said = [];
  function swipe() {
    const box = $('swipe'); if (at === OLD.length) { const by = said.filter((k, i) => k === !OLD[i][4]).length, how = by >= 4 ? 'insiders at launch' : by <= 1 ? 'the opposite of insiders' : ''; box.replaceChildren(node('p', how ? `He noticed: you decide by ${how}, ${Math.max(by, 5 - by)} times out of 5.` : 'Five is not enough to see how you judge. The app goes on for 24.')); const b = node('button', 'Again', 'btn btn-ghost btn-sm'), d = node('div', null, 'cta'); d.style.marginTop = '14px'; b.type = 'button'; b.onclick = () => { at = said.length = 0; swipe(); }; d.append(b); box.append(d); return; }
    const o = OLD[at], ul = node('ul'), d = node('div', null, 'cta'); o.slice(1, 4).forEach(t => ul.append(node('li', t)));
    for (const [t, k] of [['Pass', false], ['Keep', true]]) { const b = node('button', t, `btn btn-sm ${k ? 'btn-dark' : 'btn-ghost'}`); b.type = 'button'; b.onclick = () => { said.push(k); at++; swipe(); box.querySelector('button')?.focus({ preventScroll: true }); }; d.append(b); }
    box.replaceChildren(node('b', `${o[0]} · ${at + 1} of ${OLD.length}`), ul, d);
  } swipe();

  // ---------- the watch ----------
  const L = [['Biscuit', 'insiders'], ['Harbor', ''], ['Zigzag', 'liquidity'], ['Plum', 'linked wallets'], ['Orbit', 'one wallet, 19%']], W = $('watch'); for (const [n, why] of L) { const l = node('li', null, why ? '' : 'hit'); l.append(node('span', n), why ? node('span', why) : node('b', 'within your rules')); W.append(l); }
  if (!still) { let n = 0; setInterval(() => { const r = W.getBoundingClientRect(); if (r.top < innerHeight && r.bottom > 0 && !document.hidden) { W.prepend(W.lastElementChild); n++; } }, 2400); }

  // ---------- the nine checks ----------
  const NINE = [['Largest wallet', 'How much the biggest holder has. The pool and burned tokens do not count.'], ['Top 10 wallets', 'What ten people could sell together.'], ['Linked wallets', 'Wallets that were paid by the same source, counted as one.'], ['The launch', 'Who bought in the first seconds, and how much of it is gone.'], ['The deployer now', 'What the wallet that made the token still holds.'], ['Liquidity', 'How much money is really in the pool.'], ['Liquidity lock', 'Whether somebody can take that money out.'], ['Earlier tokens', 'What else this wallet launched, and how it ended.'], ['Contract', 'The standard one, or something with extra powers.']];
  for (const [t, p] of NINE) { const d = node('div'); d.append(node('h3', t), node('p', p)); $('nine').append(d); }

  // ---------- pictures of the app ----------
  $('shotT').onclick = e => { const b = e.target.closest('button'); if (!b) return; $('shotT').querySelectorAll('button').forEach(o => o.setAttribute('aria-pressed', o === b)); $('shot').src = `img/app-${b.dataset.v}.webp`; $('shot').alt = b.textContent; };
}
