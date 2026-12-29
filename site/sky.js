'use strict';
// The night of the banner, in squares: skies, hills and the owls on their branch. Needs shared/skins.js.
// <div data-sky="dusk"> gets a sky behind it, #branch the four owls awake, #asleep the four owls asleep.
{
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches, BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5], CROWD = ['barn', 'snowy', 'nali', 'plum'];
  // colours from top to bottom, where each one starts, the two hills, and what else is up there
  const SKIES = {
    hero: { c: ['#0a1d1a', '#0f2b26', '#153b33', '#2c5140', '#6f6a3e', '#c98a3a', '#f0b45a'], at: [0, .34, .56, .7, .8, .88, 1], hills: ['#1c4034', '#0d2620'], stars: 1 },
    barn: { c: ['#153b33', '#2c5140', '#6f6a3e', '#c98a3a', '#f0b45a', '#fbd08a'], at: [0, .25, .45, .62, .8, 1], hills: ['#5a4128', '#2b2016'], stars: 0 },
    nali: { c: ['#071614', '#0b2723', '#114039', '#1a5d52', '#3b8a78'], at: [0, .3, .55, .78, 1], hills: ['#146558', '#0a201b'], stars: 1, moon: 1 },
    snowy: { c: ['#17233a', '#27395a', '#476087', '#8099b8', '#c9d3df'], at: [0, .28, .52, .74, 1], hills: ['#c9d3df', '#f1f4f8'], stars: 1, snow: 1 },
    plum: { c: ['#1c1230', '#36214d', '#5c3a70', '#8d5a88', '#d98f7a', '#ffc27a'], at: [0, .28, .5, .68, .85, 1], hills: ['#663d7e', '#2a1a3c'], stars: 1 },
    night: { c: ['#0d2620', '#0a1d1a', '#0f2b26', '#1a4a40', '#2c6a5a'], at: [0, .2, .5, .8, 1], hills: ['#153b33', '#071614'], stars: 1, moon: 1 },
    page: { c: ['#071614', '#0a1d1a', '#0d2620'], at: [0, .45, 1], stars: 1 },
  };
  const at = (x, n = 1) => { const v = Math.sin(x * 127.1 + n * 311.7) * 43758.5453; return v - Math.floor(v); };
  const size = (c, px) => { const b = c.parentElement, w = Math.ceil(b.clientWidth / px), h = Math.ceil(b.clientHeight / px); c.width = w; c.height = h; c.style.width = w * px + 'px'; c.style.height = h * px + 'px'; return [w, h]; };
  /** Stars in the upper half, none behind the words. */
  const starsOf = (w, h, px, box) => {
    const o = box.getBoundingClientRect(), words = [...box.querySelectorAll('.hero-copy > *, .final-copy > *, .wrap > *')].map(e => e.getBoundingClientRect()).map(b => [(b.left - o.left) / px - 2, (b.top - o.top) / px - 2, (b.right - o.left) / px + 1, (b.bottom - o.top) / px + 1]);
    return Array.from({ length: Math.round(w * h / 700) }, (_, i) => [Math.floor(at(i, 2) * w), Math.floor(at(i, 3) * h * .5) + 10, at(i, 4)]).filter(([x, y]) => !words.some(b => x > b[0] && x < b[2] && y > b[1] && y < b[3]));
  };

  function paint(c, s, px) {
    const [w, h] = size(c, px), g = c.getContext('2d'), rect = (k, x, y, a = 1, b = 1) => { g.fillStyle = k; g.fillRect(x, y, a, b); };
    for (let y = 0; y < h; y++) {
      const v = y / (h - 1 || 1); let i = 0; while (i < s.c.length - 2 && v > s.at[i + 1]) i++; const f = (v - s.at[i]) / (s.at[i + 1] - s.at[i]);
      for (let x = 0; x < w; x++) rect(s.c[f > (BAYER[y % 4 * 4 + x % 4] + .5) / 16 ? i + 1 : i], x, y);
    }
    if (s.stars) for (const [x, y] of starsOf(w, h, px, c.parentElement)) rect('#8fcabf', x, y);
    if (s.moon) { const r = Math.max(5, Math.round(Math.min(w, h) * .075)), X = Math.round(w * .84), Y = s === SKIES.night ? r + 7 : Math.round(h * .2); for (let y = -r; y <= r; y++) for (let x = -r; x <= r; x++) if (x * x + y * y <= r * r + 1) rect((x + r * .4) ** 2 + (y + r * .2) ** 2 < r * r * .09 || (x - r * .4) ** 2 + (y - r * .45) ** 2 < r * r * .05 ? '#dcd3b4' : '#f3ecd2', X + x, Y + y); }
    if (s.snow) for (let i = 0; i < w * h / 160; i++) rect('#f1f4f8', Math.floor(at(i, 7) * w), Math.floor(at(i, 8) * h));
    if (s.hills) {
      const k = Math.max(1, h / 110), hill = (col, f) => { for (let x = 0; x < w; x++) { const y = Math.round(h - f(x) * k); rect(col, x, y, 1, h - y); } };
      hill(s.hills[0], x => 7 + 3 * Math.sin(x / 17 + 1) + 1.6 * Math.sin(x / 7)); hill(s.hills[1], x => 3.4 + 1.8 * Math.sin(x / 23 + 4) + (x * 7919 % 5 < 2 ? 1 : 0));
    }
  }

  /** One owl with his top left corner on x, y. look: where his pupils go, in squares, or null when his eyes are shut. */
  function owl(g, id, x, y, look) {
    const s = skinOf(id), dark = k => { g.fillStyle = '#101417'; g.fillRect(...k); };
    NALI.forEach((r, j) => [...r].forEach((k, i) => { if (k === ' ') return; g.fillStyle = k === 'o' ? '#ffffff' : s.at(j, i); g.fillRect(x + i, y + j, 1, 1); }));
    for (const e of [3, 11]) if (look) dark([x + e + look[0], y + 5 + look[1], 2, 2]); else dark([x + e - 1, y + 6, 4, 1]);
  }

  // ---------- skies ----------
  for (const e of document.querySelectorAll('[data-sky]')) {
    const c = document.createElement('canvas'); c.className = 'sky-c'; c.setAttribute('aria-hidden', 'true'); e.prepend(c);
    const go = () => { const hero = e.dataset.sky === 'hero'; paint(c, SKIES[e.dataset.sky], hero ? unit(e.clientWidth) : e.clientWidth < 700 ? 4 : 6); }; new ResizeObserver(go).observe(e); go();
  }
  /** The side of one square of the hero, in CSS pixels. */
  function unit(w) { return w >= 1100 ? Math.min(12, Math.max(6, Math.round(w / 175))) : Math.min(8, Math.max(4, Math.floor(w / 80))); }

  // ---------- the four on the branch: they follow the pointer, blink, and hop when touched ----------
  const box = document.getElementById('branch');
  if (box) {
    const c = box.querySelector('.owls'), g = c.getContext('2d'), them = CROWD.map((id, i) => ({ id, x: 0, look: [[1, 0], [0, 0], [0, 0], [-1, 0]][i], shut: 0, hop: 0 })); let w, h, y, px, last = '', stars = [], on = true;
    const HOP = [0, 2, 3, 3, 2, 1, 0], place = () => {
      const W = box.clientWidth; px = unit(W); box.style.setProperty('--px', px + 'px'); [w, h] = size(c, px); const wide = W >= 1100, x0 = wide ? w - 70 - Math.max(4, Math.round((W - 1376) / 2 / px)) : Math.round((w - 70) / 2);
      y = wide ? Math.round(h * .66) : h - 15; them.forEach((o, i) => { o.x = x0 + i * 18; }); stars = starsOf(w, h, px, box).filter(s => s[2] > .55); last = ''; draw(0);
    };
    function draw(t) {
      const lit = stars.map(s => Math.sin(t / 700 + s[2] * 40) > .6), key = JSON.stringify([them.map(o => [o.look, o.shut > t, o.hop]), lit]); if (key === last) return; last = key; g.clearRect(0, 0, w, h);
      g.fillStyle = '#f4fbf6'; stars.forEach((s, i) => { if (lit[i]) g.fillRect(s[0], s[1], 1, 1); });
      const x = them[0].x - 7, r = (k, ...a) => { g.fillStyle = k; g.fillRect(...a); };
      r('#3a2a1c', x + 2, y, w, 2); r('#3a2a1c', x + 8, y + 2, w, 1); r('#3a2a1c', x - 1, y - 1, 4, 1); r('#3a2a1c', x - 3, y - 2, 3, 1); r('#5a4128', x + 2, y, w, 1);
      for (const [a, b] of [[-5, -3], [-4, -4], [-3, -3], [-4, -3], [5, 3], [6, 4], [5, 4]]) r('#1f8f80', x + a, y + b, 1, 1);
      for (const o of them) owl(g, o.id, o.x, y - 18 - HOP[o.hop], o.shut > t ? null : o.look);
    }
    new ResizeObserver(place).observe(box); place();
    if (!still) {
      const spot = e => { const b = c.getBoundingClientRect(); return [(e.clientX - b.left) / px, (e.clientY - b.top) / px]; }, hit = ([X, Y]) => them.find(o => X >= o.x && X < o.x + 16 && Y >= y - 18 && Y < y);
      addEventListener('pointermove', e => { if (!on) return; const p = spot(e); for (const o of them) { const a = p[0] - o.x - 8, b = p[1] - y + 12; o.look = [Math.abs(a) < 5 ? 0 : Math.sign(a), Math.abs(b) < 7 ? 0 : Math.sign(b)]; } box.style.cursor = hit(p) && !e.target.closest('a, button, code') ? 'pointer' : ''; }, { passive: true });
      box.addEventListener('click', e => { const o = !e.target.closest('a, button, code') && hit(spot(e)); if (!o || o.hop) return; o.hop = 1; for (const n of them) if (n !== o) n.look = [Math.sign(o.x - n.x), 0]; });
      new IntersectionObserver(([e]) => { on = e.isIntersecting; }).observe(box); let before = 0;
      const tick = t => { if (on && t - before > 70) { before = t; for (const o of them) { if (o.hop) o.hop = (o.hop + 1) % HOP.length; if (t > (o.next || 0)) { if (o.next) o.shut = t + 160; o.next = t + 2400 + Math.random() * 4200; } } draw(t); } requestAnimationFrame(tick); }; requestAnimationFrame(tick);
    }
  }

  // ---------- the four asleep on the window at the end: the one you point at opens his eyes ----------
  const bed = document.getElementById('asleep');
  if (bed) {
    const c = bed.querySelector('canvas'), g = c.getContext('2d'); c.width = 70; c.height = 18; let up = -1;
    const draw = () => { g.clearRect(0, 0, 70, 18); CROWD.forEach((id, i) => owl(g, id, i * 18, 0, i === up ? [0, 0] : null)); }; draw();
    c.onpointermove = e => { const b = c.getBoundingClientRect(), n = Math.floor((e.clientX - b.left) / b.width * 70 / 18); if (n !== up) { up = n; draw(); } }; c.onpointerleave = () => { up = -1; draw(); };
  }

  // <i data-owl="plum">: one owl as a small mark
  for (const e of document.querySelectorAll('[data-owl]')) { const c = document.createElement('canvas'); c.width = 16; c.height = 18; owl(c.getContext('2d'), e.dataset.owl, 0, 0, [0, 0]); e.setAttribute('aria-hidden', 'true'); e.append(c); }
}
