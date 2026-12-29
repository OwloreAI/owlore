'use strict';
// The night of the banner, in squares: skies, hills and the owls on their branch. Needs shared/skins.js.
// <div data-sky="plum"> gets a sky behind it (data-sky="hero": one that moves), #branch the four owls awake, #asleep the four
// owls asleep, <i data-owl="plum"> one owl. The site and the desktop app both use it.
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
    app: { c: ['#071614', '#0a1d1a', '#0f2b26', '#1d4a3e', '#6f6a3e', '#c98a3a'], at: [0, .22, .5, .74, .9, 1], hills: ['#1c4034', '#0d2620'], stars: 1 },
    page: { c: ['#071614', '#0a1d1a', '#0d2620'], at: [0, .45, 1], stars: 1 },
  };
  const at = (x, n = 1) => { const v = Math.sin(x * 127.1 + n * 311.7) * 43758.5453; return v - Math.floor(v); };
  const size = (c, px) => { const b = c.parentElement, w = Math.ceil(b.clientWidth / px), h = Math.ceil(b.clientHeight / px); c.width = w; c.height = h; c.style.width = w * px + 'px'; c.style.height = h * px + 'px'; return [w, h]; };
  /** Stars in the upper half, none behind the words. */
  const wordsIn = (box, px) => { const o = box.getBoundingClientRect(); return [...box.querySelectorAll('.hero-copy > *, .final-copy > *, .wrap > *, .head > div > *')].map(e => e.getBoundingClientRect()).map(b => [(b.left - o.left) / px - 2, (b.top - o.top) / px - 2, (b.right - o.left) / px + 1, (b.bottom - o.top) / px + 1]); };
  const starsOf = (w, h, px, box) => { const words = wordsIn(box, px); return Array.from({ length: Math.round(w * h / 700) }, (_, i) => [Math.floor(at(i, 2) * w), Math.floor(at(i, 3) * h * .5) + 10, at(i, 4)]).filter(([x, y]) => !words.some(b => x > b[0] && x < b[2] && y > b[1] && y < b[3])); };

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
    if (e.dataset.sky === 'hero') { alive(c, e); continue; }
    const go = () => paint(c, SKIES[e.dataset.sky], e.dataset.sky === 'app' ? 4 : e.clientWidth < 700 ? 4 : 6); new ResizeObserver(go).observe(e); go();
  }
  /** The side of one square of the hero, in CSS pixels. */
  function unit(w) { return w >= 1100 ? Math.min(12, Math.max(6, Math.round(w / 175))) : Math.min(8, Math.max(4, Math.floor(w / 80))); }

  /** The sky of the hero: the light on the horizon breathes, northern lights drift and gather over the pointer, clouds and birds pass, the wind is in the pines, and a train crosses the valley. */
  function alive(c, box) {
    const s = SKIES.hero, n32 = k => (255 << 24 | parseInt(k.slice(5, 7), 16) << 16 | parseInt(k.slice(3, 5), 16) << 8 | parseInt(k.slice(1, 3), 16)) >>> 0, col = s.c.map(n32), glow = ['#1a4f45', '#1f6b5d', '#2f8f7d'].map(n32);
    let w, h, g, img, px32, back, front, pines, rail, under, words, stars, clouds, home, flies, on = true, lamp = null, warm = 0, spot = [0, 0];
    const top = x => Math.round(h - (7 + 3 * Math.sin(x / 17 + 1) + 1.6 * Math.sin(x / 7)) * Math.max(1, h / 110)), low = x => Math.round(h - (3.4 + 1.8 * Math.sin(x / 23 + 4) + (x * 7919 % 5 < 2 ? 1 : 0)) * Math.max(1, h / 110));
    function place() {
      const px = unit(box.clientWidth); [w, h] = size(c, px); g = c.getContext('2d'); img = g.createImageData(w, h); px32 = new Uint32Array(img.data.buffer); stars = starsOf(w, h, px, box); words = wordsIn(box, px);
      clouds = Array.from({ length: Math.max(4, Math.round(w / 32)) }, (_, i) => ({ x: at(i, 11) * (w + 50), y: Math.round(h * (.5 + .27 * at(i, 12))), v: .5 + 1.1 * at(i, 13), rows: [.35, .6, 1, .85].map((k, r) => [Math.round((1 - k) * 9 + at(i * 7 + r, 14) * 4), Math.round((14 + 12 * at(i, 15)) * k)]) }));
      flies = Array.from({ length: Math.round(w / 11) }, (_, i) => [at(i, 21) * w, h - 3 - at(i, 22) * 15, at(i, 23) * 9]);
      // what stands still: the far hills with a viaduct, and the near hills with one small house
      const track = r => { r('#5a4128', 0, rail, w, 1); r('#2b2016', 0, rail + 1, w, 1); for (let x = 5; x < w; x += 14) { r('#2b2016', x, rail + 2, 2, h); r('#2b2016', x - 1, rail + 2, 4, 1); } };
      const layer = f => { const c = document.createElement('canvas'); c.width = w; c.height = h; const l = c.getContext('2d'); f((k, ...a) => { l.fillStyle = k; l.fillRect(...a); }); return c; };
      const hx = Math.round(w * (w * px >= 1100 ? .4 : .8)), hy = Math.min(...[0, 3, 6, 9].map(i => Math.min(top(hx + i), low(hx + i)))) + 1; home = [hx, hy]; under = w * px < 1100; rail = under ? h - 5 : Math.round(h - 10 * Math.max(1, h / 110)); // on small screens the owls sit low: the train runs under their branch
      pines = [[], []]; for (let i = 0; i < w / 6; i++) { const x = Math.floor(at(i, 31) * w); if (Math.abs(x - hx - 5) > 9) pines[0].push([x, top(x) + 1, 5 + Math.floor(at(i, 32) * 6), at(i, 33) > .5 ? '#1c4034' : '#17372d']); }
      for (let i = 0; i < w / 9; i++) { const x = Math.floor(at(i, 41) * w); pines[1].push([x, low(x) + 1, 3 + Math.floor(at(i, 42) * 5), s.hills[1]]); }
      back = layer(r => { for (let x = 0; x < w; x++) r(s.hills[0], x, top(x), 1, h); if (!under) track(r); });
      front = layer(r => { for (let x = 0; x < w; x++) r(s.hills[1], x, low(x), 1, h); r('#241a12', hx, hy - 5, 10, 6); for (let j = 0; j < 4; j++) r('#120d09', hx - 1 + j, hy - 6 - j, 12 - j * 2, 1); r('#120d09', hx + 7, hy - 10, 1, 3); if (under) track(r); });
      draw(6);
    }
    /** A pine: the wind comes in gusts from the left and bends the top the most. */
    const pine = (r, t, [x, y, n, k]) => { const wind = 1.1 + 1.5 * Math.sin(t * 1.5 - x / 15) + .5 * Math.sin(t * 4 + x); for (let j = 0; j < n; j++) { const b = j % 3 + Math.floor(j / 3); r(k, x - b + Math.round(wind * (1 - j / n) * Math.min(1, n / 8)), y - n + j, b * 2 + 1, 1); } r(k, x, y, 1, 2); };
    /** The night train, its nose at X: an engine, three cars in the colours of the owls, steam and a lamp. */
    function train(r, t, X) {
      const Y = rail, wheels = (x, n) => { for (let i = 0; i < n; i++) { r('#120d09', x + i * 4, Y - 2, 2, 2); r('#c9893e', x + i * 4 + (Math.floor(t * 8) % 2), Y - 2 + (Math.floor(t * 8) >> 1) % 2, 1, 1); } };
      for (let i = 8; i >= 0; i--) { const q = (t * 2 % 1 + i) / 9, z = 1 + Math.round(q * 3); r(q < .3 ? '#f1f4f8' : q < .65 ? '#cfd8cf' : '#a3ad94', Math.round(X - 3 - q * 36), Math.round(Y - 11 - q * 10 + Math.sin(i + t)), z + 1, z); }
      for (let i = 1; i < 14; i++) for (let j = 0; j <= i >> 2; j++) if ((X + i + j) % 2) r('#ffdc8f', X + i, Y - 4 + j, 1, 1);
      r('#b5432f', X - 10, Y - 7, 10, 5); r('#d9634a', X - 10, Y - 7, 10, 1); r('#8f3324', X - 15, Y - 9, 6, 7); r('#120d09', X - 16, Y - 10, 8, 1); r('#120d09', X - 4, Y - 10, 2, 3); r('#120d09', X - 5, Y - 10, 4, 1); r('#ffdc8f', X - 13, Y - 8, 3, 2); r('#fff4cf', X - 1, Y - 5, 1, 2); wheels(X - 14, 4);
      ['#1f8f80', '#8a56a6', '#d8a25c'].forEach((k, i) => { const x = X - 30 - i * 15; r('#120d09', x + 13, Y - 3, 2, 1); r(k, x, Y - 8, 13, 6); r('#120d09', x - 1, Y - 9, 15, 1); for (const a of [1, 5, 9]) r('#ffdc8f', x + a, Y - 7, 3, 2); wheels(x + 1, 3); });
    }
    function draw(t) {
      warm += ((lamp ? 1 : 0) - warm) * .12; if (lamp) spot = spot.map((v, i) => v + (lamp[i] - v) * (warm < .1 ? 1 : .25));
      for (let x = 0; x < w; x++) {
        const wave = .02 * Math.sin(x / 24 + t * .5) + .012 * Math.sin(x / 9 - t * .8), curtain = [0, 1].map(k => [h * (.3 + .16 * k) + h * .07 * Math.sin(x / (30 - 8 * k) + t * (.4 + .18 * k) + k * 2) + h * .02 * Math.sin(x / 8 - t * .5), h * (.2 + .05 * Math.sin(x / 13 + t * .3)), Math.max(0, .55 + .45 * Math.sin(x / 19 - t * .6 + k * 3)) * (.72 + .28 * Math.sin(x / 2.7 + t * 1.6))]);
        const near = words.filter(b => x > b[0] && x < b[2]);
        for (let y = 0; y < h; y++) {
          const d = (BAYER[y % 4 * 4 + x % 4] + .5) / 16, v = Math.min(1, Math.max(0, y / (h - 1) + (y > h * .5 ? wave : 0))); let i = 0; while (i < 5 && v > s.at[i + 1]) i++;
          let k = col[(v - s.at[i]) / (s.at[i + 1] - s.at[i]) > d ? i + 1 : i], a = 0;
          for (const [edge, tall, power] of curtain) { const up = edge - y; if (up > 0 && up < tall) a += power * (1 - up / tall) * Math.min(1, up / 3); }
          if (warm > .02 && y < h * .7) { const q = 1 - ((x - spot[0]) ** 2 + (y - spot[1]) ** 2) / 320; if (q > 0) a += q * .5 * warm; }
          if (a > .06 && near.some(b => y > b[1] && y < b[3])) a = Math.min(a * .4, .38);
          if (a > .06) { const z = a * 2.4 - d; if (z > 1.15) k = glow[2]; else if (z > .55) k = glow[1]; else if (z > 0) k = glow[0]; }
          px32[y * w + x] = k;
        }
      }
      g.putImageData(img, 0, 0); const r = (k, ...a) => { g.fillStyle = k; g.fillRect(...a); }, sky = (k, x, y, a, b) => { if (!words.some(o => x + a > o[0] && x < o[2] && y + b > o[1] && y < o[3])) r(k, x, y, a, b); }; // sky: never behind the words
      for (const [x, y, k] of stars) r(Math.sin(t * 2.4 + k * 40) > .5 ? '#f4fbf6' : '#8fcabf', x, y, 1, 1);
      const f = t % 3.6, n = Math.floor(t / 3.6); if (f < 1) { const X = (.2 + .7 * at(n, 51)) * w - f * 46, Y = 6 + at(n, 52) * h * .16 + f * 20; for (let i = 0; i < 9; i++) sky(i < 2 ? '#ffffff' : i < 5 ? '#bfe6db' : '#4f8f82', Math.round(X + i * 1.6), Math.round(Y - i * .7), i < 2 ? 2 : 1, 1); }
      for (const o of clouds) { const X = Math.round((o.x + t * o.v * 4) % (w + 50) - 34), warm = o.y > h * .68; o.rows.forEach(([a, b], j) => r(j === 3 ? (warm ? '#e0a04c' : '#4d6a4c') : j === 0 ? (warm ? '#a98a4c' : '#416b5b') : warm ? '#8a7844' : '#3d6656', X + a, o.y + j, b, 1)); }
      // five birds in a wedge, over the headline
      const fly = Math.min(h * .13, Math.max(12, Math.min(...words.map(o => o[1])) - 9)), B = w + 40 - (t * 11 + w * .5) % (w + 90); for (let i = 0; i < 5; i++) { const a = Math.ceil(i / 2), x = Math.round(B + a * 10), y = Math.round(fly + (i % 2 ? a : -a) * 3.4 + Math.sin(t * 1.2 + i)), up = [2, 1, 0, -1, 0, 1][Math.floor(t * 9 + i * 1.7) % 6]; sky('#dcebe2', x - 1, y, 3, 1); for (const m of [-1, 1]) { sky('#dcebe2', x + m * 2, y - Math.sign(up), 1, 1); sky('#a9cfc2', x + m * 3, y - up, 1, 1); } }
      for (const o of pines[0]) pine(r, t, o); g.drawImage(back, 0, 0); const X0 = Math.round(((t - 6) * 15 + w * .4 + 14) % (w + 130)) - 14; if (!under) train(r, t, X0);
      for (const o of pines[1]) pine(r, t, o); g.drawImage(front, 0, 0); if (under) train(r, t, X0); const [X, Y] = home; r(Math.sin(t * 5) + Math.sin(t * 3.1) > 1.2 ? '#f0b45a' : '#ffdc8f', X + 2, Y - 3, 2, 2); r('#ffdc8f', X + 6, Y - 3, 2, 2);
      for (let i = 0; i < 5; i++) { const q = (t * .45 + i / 5) % 1; r(q < .5 ? '#a9beb2' : '#6f8f80', X + 7 + Math.round(q * 7 + Math.sin(q * 9 + i)), Y - 11 - Math.round(q * 13), q < .3 ? 1 : 2, q < .3 ? 1 : 2); }
      for (const [x, y, k] of flies) if (Math.sin(t * 1.3 + k * 5) > .1) r(Math.sin(t * 1.3 + k * 5) > .6 ? '#ffe9ae' : '#d9b45c', Math.round(x + 5 * Math.sin(t * .35 + k)), Math.round(y + 2.5 * Math.sin(t * .6 + k * 2)), 1, 1);
    }
    new ResizeObserver(place).observe(box); place(); if (still) return;
    box.addEventListener('pointermove', e => { const b = c.getBoundingClientRect(), k = b.width / w; lamp = [(e.clientX - b.left) / k, (e.clientY - b.top) / k]; }, { passive: true }); box.addEventListener('pointerleave', () => { lamp = null; });
    new IntersectionObserver(([e]) => { on = e.isIntersecting; }).observe(box); let before = 0; const tick = t => { if (on && t - before > 48) { before = t; draw(6 + t / 1000); } requestAnimationFrame(tick); }; requestAnimationFrame(tick);
  }

  // ---------- the four on the branch: they follow the pointer, blink, and hop when touched ----------
  const box = document.getElementById('branch');
  if (box) {
    const c = box.querySelector('.owls'), g = c.getContext('2d'), them = CROWD.map((id, i) => ({ id, x: 0, look: [[1, 0], [0, 0], [0, 0], [-1, 0]][i], shut: 0, hop: 0 })); let w, h, y, px, last = '', on = true;
    const HOP = [0, 2, 3, 3, 2, 1, 0], place = () => {
      const W = box.clientWidth; px = unit(W); box.style.setProperty('--px', px + 'px'); [w, h] = size(c, px); const wide = W >= 1100, x0 = wide ? w - 70 - Math.max(4, Math.round((W - 1376) / 2 / px)) : Math.round((w - 70) / 2);
      y = wide ? Math.round(h * .66) : h - 15; them.forEach((o, i) => { o.x = x0 + i * 18; }); last = ''; draw(0);
    };
    function draw(t) {
      const key = JSON.stringify(them.map(o => [o.look, o.shut > t, o.hop])); if (key === last) return; last = key; g.clearRect(0, 0, w, h);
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
  for (const e of document.querySelectorAll('[data-owl]')) { 
    const c = document.createElement('canvas'), g = c.getContext('2d'); c.width = 16; c.height = 18; const draw = l => { g.clearRect(0, 0, 16, 18); owl(g, e.dataset.owl, 0, 0, l); }; draw([0, 0]); e.setAttribute('aria-hidden', 'true'); e.append(c);
    if (!still) { const blink = () => { draw(null); setTimeout(() => draw([Math.floor(Math.random() * 3) - 1, 0]), 160); setTimeout(blink, 2600 + Math.random() * 4600); }; setTimeout(blink, 1500 + Math.random() * 3000); }
  }
}
